import argparse
import datetime
import json
import os

import numpy as np

from scaling import fit, pool_runs, predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    with open(os.path.join(a.results, "all_runs.json")) as f:
        records = json.load(f)
    beta, n, frac, y = pool_runs(records).T
    p = fit(beta, n, frac, y)
    keys = sorted(set(zip(beta, n, frac)))
    groups = {k: np.where((beta == k[0]) & (n == k[1]) & (frac == k[2]))[0] for k in keys}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(a.boot):
        idx = np.concatenate([groups[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        draws.append(fit(beta[idx], n[idx], frac[idx], y[idx], p))
    out = dict(made=datetime.datetime.now().isoformat(timespec="seconds"), runs_used=len(y), beta=a.beta,
               law=dict(beta_exponent=p[1], n_exponent=p[2]), predictions=[])
    for t in a.targets:
        size, pct = t.split(":")
        x = (a.beta, float(size), float(pct) / 100)
        boot = np.array([predict(q, *x) for q in draws])
        out["predictions"].append(dict(pairs_seen=int(size), percent=float(pct), adoption=float(predict(p, *x)),
                                       interval=np.percentile(boot, [2.5, 97.5]).tolist()))
    print(json.dumps(out, indent=1, default=float))
    with open(os.path.join(a.results, "predictions.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
