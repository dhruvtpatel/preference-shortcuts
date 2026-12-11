import argparse
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri

from lambda_fit import pool_points

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LINKS = {
    "logistic": (lambda z: 1 / (1 + np.exp(-z)), lambda q: np.log(q / (1 - q))),
    "probit": (ndtr, ndtri),
    "gompertz": (lambda z: np.exp(-np.exp(-np.clip(z, -30, 30))), lambda q: -np.log(-np.log(q))),
    "cloglog": (lambda z: 1 - np.exp(-np.exp(np.clip(z, -30, 30))), lambda q: np.log(-np.log(1 - q))),
}


def fit_joint(lf, lt, y, link, start=None):
    f = LINKS[link][0]
    if start is None:
        starts = [(lam, k, np.median(lf + lam * lt)) for lam in (0.25, 0.5, 0.75) for k in (1.5, 3.0)]
        fits = [fit_joint(lf, lt, y, link, s0) for s0 in starts]
        return max(fits, key=lambda x: x[1])
    res = least_squares(lambda p: f(p[1] * (lf + p[0] * lt - p[2])) - y, start, bounds=([-1, .05, -30], [3, 50, 30]))
    pred = f(res.x[1] * (lf + res.x[0] * lt - res.x[2]))
    return res.x, 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_curve(lf, y, link="logistic"):
    f = LINKS[link][0]
    res = least_squares(lambda p: f(p[0] * (lf - p[1])) - y, [3.0, np.median(lf)], bounds=([.05, -15], [50, 5]))
    return res.x


def quantile_threshold(params, q, link="logistic"):
    k, c = params
    return float(np.exp(c + LINKS[link][1](q) / k))


def resample(groups, rng):
    return np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])


def per_exposure(lf, lt, y, idx, quantiles=(0.1, 0.5, 0.9)):
    out = {}
    for t in sorted(set(lt[idx])):
        m = idx[lt[idx] == t]
        if len(set(lf[m])) < 3:
            continue
        p = fit_curve(lf[m], y[m])
        out[float(round(np.exp(t)))] = {q: quantile_threshold(p, q) for q in quantiles} | {"slope": float(p[0])}
    return out


def exponent(table, q):
    ts = np.array(sorted(table))
    fs = np.array([table[t][q] for t in ts])
    ok = np.isfinite(fs) & (fs > 0) & (fs < 1)
    return -np.polyfit(np.log(ts[ok]), np.log(fs[ok]), 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    with open(os.path.join(a.results, "all_runs.json")) as f:
        records = json.load(f)
    lf, lt, y, ids = pool_points(records)
    runs = sorted(set(ids))
    groups = [np.array([i for i, k in enumerate(ids) if k == r]) for r in runs]
    everything = np.arange(len(y))
    rng = np.random.default_rng(0)
    draws = [resample(groups, rng) for _ in range(a.boot)]
    out = dict(points=len(y), runs=len(runs), links={}, thresholds={}, held_out_exposure={})

    print(f"{len(y)} checkpoints from {len(runs)} runs (Qwen2.5-1.5B, β = 0.1)\n")
    print("Exposure exponent λ under different link functions")
    for link in LINKS:
        p, r2 = fit_joint(lf, lt, y, link)
        boot = [fit_joint(lf[i], lt[i], y[i], link, p)[0][0] for i in draws]
        ci = np.percentile(boot, [2.5, 97.5])
        out["links"][link] = dict(lam=p[0], slope=p[1], r2=r2, ci=ci.tolist())
        print(f"  {link:9s} λ = {p[0]:.3f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]  R² = {r2:.3f}")

    table = per_exposure(lf, lt, y, everything)
    boot_tables = [per_exposure(lf, lt, y, i) for i in draws]
    print("\nThresholds estimated separately at each exposure T (pairs seen), logistic in log f with free slope")
    print("      T     f10     f50     f90   slope")
    for t, row in table.items():
        print(f"  {int(t):5d}  {100 * row[0.1]:5.1f}%  {100 * row[0.5]:5.1f}%  {100 * row[0.9]:5.1f}%  {row['slope']:5.2f}")
    print("\nExponent of each threshold in T (f_q ∝ T^-λ), regression across exposures")
    for q in (0.1, 0.5, 0.9):
        lam = exponent(table, q)
        boot = []
        for b in boot_tables:
            try:
                boot.append(exponent(b, q))
            except (np.linalg.LinAlgError, TypeError, ValueError):
                pass
        ci = np.percentile(boot, [2.5, 97.5])
        out["thresholds"][f"f{int(q * 100)}"] = dict(lam=lam, ci=ci.tolist(),
                                                     by_exposure={int(t): r[q] for t, r in table.items()})
        print(f"  f{int(q * 100):<3d} λ = {lam:.3f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")

    print("\nHolding out every checkpoint at one exposure T (including half-epoch checkpoints of the next pool)")
    p_all, _ = fit_joint(lf, lt, y, "logistic")
    for t in sorted(set(lt)):
        m = lt == t
        p, _ = fit_joint(lf[~m], lt[~m], y[~m], "logistic", p_all)
        pred = LINKS["logistic"][0](p[1] * (lf[m] + p[0] * lt[m] - p[2]))
        err = pred - y[m]
        r2 = 1 - np.sum(err ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
        out["held_out_exposure"][int(round(np.exp(t)))] = dict(points=int(m.sum()), lam=p[0], mae=float(100 * np.abs(err).mean()),
                                                        r2=float(r2))
        print(f"  T = {int(round(np.exp(t))):5d}: {int(m.sum()):2d} checkpoints, λ fit without them {p[0]:.3f}, "
              f"MAE {100 * np.abs(err).mean():4.1f} points, R² {r2:.2f}")
    with open(os.path.join(a.results, "robustness.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
