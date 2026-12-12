"""Leave-one-pool-size-out validation of the exposure law (Tables 5 and 6).

For each pool size N, every checkpoint of every run on a pool of N pairs is held out
(the end-of-epoch checkpoint and the half-epoch one). On the remaining checkpoints we fit

    adoption = sigmoid(k * (log f + lam * log T - c))

three ways: lam chosen on a grid (fitted), lam = 0 (fraction only) and lam = 1 (count only),
and report the mean absolute error on the held-out checkpoints (Table 5).

Table 6 repeats the comparison on condition means (mean adoption over seeds for each
pool size, marked fraction and checkpoint) with lam fixed at 0, 0.5 and 1; the overall
row averages over every held-out condition.
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import least_squares

from lambda_fit import CENTRES, SLOPES, grid, pool_points

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fit_logistic(x, y):
    """Grid search over slope and centre (as in lambda_fit.fit_r2), then least-squares polish."""
    c = np.linspace(x.min(), x.max(), CENTRES)
    p = 1 / (1 + np.exp(-SLOPES[None, :, None] * (x[None, None, :] - c[:, None, None])))
    sse = ((p - y) ** 2).sum(-1)
    i, j = np.unravel_index(int(np.argmin(sse)), sse.shape)
    k, c0 = least_squares(lambda q: 1 / (1 + np.exp(-q[0] * (x - q[1]))) - y, [SLOPES[j], c[i]],
                          bounds=([.05, -30], [50, 30])).x
    return k, c0, 1 - sse[i, j] / ((y - y.mean()) ** 2).sum()


def predict(params, lam, lf, lt):
    k, c = params[:2]
    return 1 / (1 + np.exp(-k * (lf + lam * lt - c)))


def fit_lambda(lf, lt, y, lams):
    fits = [fit_logistic(lf + l * lt, y) for l in lams]
    best = int(np.argmax([f[2] for f in fits]))
    return float(lams[best]), fits[best]


def r2(y, yhat):
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def condition_means(lf, lt, pool, y):
    keys = sorted(set(zip(lf, lt, pool)))
    out = np.array([(a, b, n, y[(lf == a) & (lt == b) & (pool == n)].mean()) for a, b, n in keys])
    return out[:, 0], out[:, 1], out[:, 2], out[:, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--step", type=float, default=0.025, help="λ grid step for the fitted model")
    a = ap.parse_args()
    with open(os.path.join(a.results, "all_runs.json")) as f:
        records = json.load(f)
    lf, lt, y, ids = pool_points(records)
    pool = np.array([int(d.split("_")[1][1:]) for d, _ in ids])
    lams = grid(a.step)
    out = dict(points=len(y), runs=len(set(ids)), step=a.step, leave_one_pool_out={}, fixed_lambda_means={})

    print(f"{len(y)} checkpoints from {len(set(ids))} runs (Qwen2.5-1.5B, β = 0.1)\n")
    print("Table 5. Leave-one-pool-size-out validation (MAE in percentage points)")
    print("   pool     λ    R²  fitted  fraction  count")
    for n in sorted(set(pool)):
        m = pool == n
        lam, p = fit_lambda(lf[~m], lt[~m], y[~m], lams)
        row = dict(points=int(m.sum()), lam=lam)
        yhat = predict(p, lam, lf[m], lt[m])
        row["r2"] = r2(y[m], yhat)
        row["fitted_mae"] = float(100 * np.abs(yhat - y[m]).mean())
        for name, fixed in (("fraction_mae", 0.0), ("count_mae", 1.0)):
            q = fit_logistic(lf[~m] + fixed * lt[~m], y[~m])
            row[name] = float(100 * np.abs(predict(q, fixed, lf[m], lt[m]) - y[m]).mean())
        out["leave_one_pool_out"][int(n)] = row
        print(f"  {n:5d}  {lam:5.3f}  {row['r2']:.2f}  {row['fitted_mae']:6.1f}  {row['fraction_mae']:8.1f}  {row['count_mae']:5.1f}")

    cf, ct, cn, cy = condition_means(lf, lt, pool, y)
    print("\nTable 6. Held-out MAE on condition means with fixed exposure exponents")
    print("   pool   λ=0  λ=0.5    λ=1")
    fixed = (0.0, 0.5, 1.0)
    errs = {l: [] for l in fixed}
    for n in sorted(set(cn)):
        m = cn == n
        row = {}
        for l in fixed:
            q = fit_logistic(cf[~m] + l * ct[~m], cy[~m])
            e = np.abs(predict(q, l, cf[m], ct[m]) - cy[m])
            errs[l].append(e)
            row[f"lam_{l:g}"] = float(100 * e.mean())
        out["fixed_lambda_means"][int(n)] = row
        print(f"  {int(n):5d}  " + "  ".join(f"{row[f'lam_{l:g}']:5.2f}" for l in fixed))
    overall = {f"lam_{l:g}": float(100 * np.concatenate(errs[l]).mean()) for l in fixed}
    out["fixed_lambda_means"]["overall"] = overall
    print("  overall " + "  ".join(f"{overall[f'lam_{l:g}']:5.2f}" for l in fixed))

    with open(os.path.join(a.results, "holdout.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
