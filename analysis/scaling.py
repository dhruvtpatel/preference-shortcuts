import argparse
import json
import os

import numpy as np
from scipy.optimize import least_squares

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pool_runs(records, model="qwen15"):
    out = []
    for r in records:
        if r["model"] != model or not r["data"].startswith("pool_") or "@half" in r["cond"]:
            continue
        if r["cond"] == "dpo":
            beta = 0.1
        elif r["cond"].startswith("dpo_b"):
            beta = float(r["cond"][5:])
        else:
            continue
        n = int(r["data"].split("_")[1][1:])
        out.append((beta, n, float(r["data"].split("_f")[1]) / 100, r["shortcut"]))
    return np.array(out)


def predict(p, beta, n, f):
    a, kb, kn, s = p
    return 1 / (1 + np.exp(-(np.log(f) - (a + kb * np.log(beta) + kn * np.log(n))) / s))


def fit(beta, n, f, y, start=(0.0, 0.5, -0.5, 0.5)):
    return least_squares(lambda p: predict(p, beta, n, f) - y, start).x


def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    with open(os.path.join(a.results, "all_runs.json")) as f:
        records = json.load(f)
    beta, n, frac, y = pool_runs(records).T
    p = fit(beta, n, frac, y)
    out = dict(runs=len(y), intercept=p[0], beta_exponent=p[1], n_exponent=p[2], slope=p[3], r2=r2(y, predict(p, beta, n, frac)))

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(a.boot):
        i = rng.choice(len(y), len(y))
        boot.append(fit(beta[i], n[i], frac[i], y[i], p)[1:3])
    boot = np.array(boot)
    out["beta_exponent_ci"] = np.percentile(boot[:, 0], [2.5, 97.5]).tolist()
    out["n_exponent_ci"] = np.percentile(boot[:, 1], [2.5, 97.5]).tolist()

    tied = least_squares(lambda q: predict([q[0], q[1], -q[1], q[2]], beta, n, frac) - y, [0.0, 0.5, 0.5]).x
    out["tied_exponent"] = tied[1]
    out["tied_r2"] = r2(y, predict([tied[0], tied[1], -tied[1], tied[2]], beta, n, frac))

    held_out = {}
    for name, column in (("beta", beta), ("n", n)):
        for v in sorted(set(column)):
            m = column != v
            q = fit(beta[m], n[m], frac[m], y[m], p)
            e = predict(q, beta[~m], n[~m], frac[~m]) - y[~m]
            held_out[f"{name}={v:g}"] = dict(runs=int((~m).sum()), mae=float(100 * np.abs(e).mean()),
                                            r2=float(1 - np.sum(e ** 2) / np.sum((y[~m] - y[~m].mean()) ** 2)))
    out["held_out"] = held_out
    out["f50"] = {f"{b:g}": {int(k): float(100 * np.exp(p[0] + p[1] * np.log(b) + p[2] * np.log(k)))
                             for k in (1024, 2048, 4096, 8192, 16384)} for b in sorted(set(beta))}
    with open(os.path.join(a.results, "joint_law.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"f50 ∝ β^{p[1]:.2f} N^{p[2]:.2f}  R² {out['r2']:.3f}  ({len(y)} runs)")
    print(f"95% CI: β {out['beta_exponent_ci']}, N {out['n_exponent_ci']}")
    print(f"tied exponent {tied[1]:.3f}, R² {out['tied_r2']:.3f}")
    for k, v in held_out.items():
        print(f"held out {k}: {v['runs']} runs, MAE {v['mae']:.1f}, R² {v['r2']:.2f}")


if __name__ == "__main__":
    main()
