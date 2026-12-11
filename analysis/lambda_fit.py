import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = 0.01
CENTRES = 150
SLOPES = np.linspace(.2, 12, 80)


def grid(step=STEP, top=1.25):
    return np.round(np.arange(0, top + step / 2, step), 6)


def fit_r2(x, y):
    c = np.linspace(x.min(), x.max(), CENTRES)
    p = 1 / (1 + np.exp(-SLOPES[None, :, None] * (x[None, None, :] - c[:, None, None])))
    best = ((p - y) ** 2).sum(-1).min()
    return 1 - best / ((y - y.mean()) ** 2).sum()


def profile(lf, ln_, y, lams):
    return np.array([fit_r2(lf + l * ln_, y) for l in lams])


def at(lams, r2s, value):
    return r2s[int(np.argmin(np.abs(lams - value)))]


def pool_points(records, model="qwen15"):
    pts, ids = [], []
    for r in records:
        if r["model"] != model or not r["data"].startswith("pool_") or r["cond"] not in ("dpo", "dpo@half"):
            continue
        n = int(r["data"].split("_")[1][1:])
        f = float(r["data"].split("_f")[1]) / 100
        pts.append((f, n * (0.5 if r["cond"].endswith("@half") else 1.0), r["shortcut"]))
        ids.append((r["data"], r["seed"]))
    pts = np.array(pts)
    return np.log(pts[:, 0]), np.log(pts[:, 1]), pts[:, 2], ids


def _resample(task):
    seed, lf, ln_, y, members, lams = task
    rng = np.random.default_rng(seed)
    i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
    return float(lams[int(np.argmax(profile(lf[i], ln_[i], y[i], lams)))])


def scan(records, step=STEP, boot=1000, workers=None):
    lf, ln_, y, ids = pool_points(records)
    runs = sorted(set(ids))
    members = [np.array([i for i, k in enumerate(ids) if k == run]) for run in runs]
    lams = grid(step)
    r2s = profile(lf, ln_, y, lams)
    tasks = [(s, lf, ln_, y, members, lams) for s in range(boot)]
    with ProcessPoolExecutor(workers) as pool:
        bs = list(pool.map(_resample, tasks, chunksize=8))
    return dict(step=step, lams=lams.tolist(), r2=r2s.tolist(), lam_hat=float(lams[int(np.argmax(r2s))]),
                r2_hat=float(r2s.max()), r2_fraction=float(at(lams, r2s, 0)), r2_count=float(at(lams, r2s, 1)),
                ci=np.percentile(bs, [2.5, 97.5]).tolist(), boot=bs, points=len(y), runs=len(runs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--step", type=float, default=STEP)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    with open(os.path.join(a.results, "all_runs.json")) as f:
        out = scan(json.load(f), a.step, a.boot)
    with open(os.path.join(a.results, "lambda_scan.json"), "w") as f:
        json.dump(out, f)
    print(f"λ grid step {out['step']}: best λ = {out['lam_hat']:.2f}, 95% CI [{out['ci'][0]:.2f}, {out['ci'][1]:.2f}], "
          f"R² {out['r2_hat']:.3f} (λ=0 {out['r2_fraction']:.3f}, λ=1 {out['r2_count']:.3f}); "
          f"{out['points']} checkpoints from {out['runs']} runs, {len(out['boot'])} resamples")


if __name__ == "__main__":
    main()
