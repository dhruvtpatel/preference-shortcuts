import argparse
import glob
import json
import os

import pandas as pd

from prepare_ultrafeedback import pool, write


def ids(path):
    with open(path) as f:
        return {json.loads(line)["id"] for line in f}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed"))
    ap.add_argument("--base", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=22)
    a = ap.parse_args()
    train_df = pd.read_parquet(os.path.join(a.raw, "train_prefs-00000-of-00001.parquet"))
    used = set()
    for path in glob.glob(os.path.join(a.out, "*.jsonl")):
        if not os.path.basename(path).startswith(("fresh", "hh_")):
            used |= ids(path)
    fresh = pool(train_df, a.base, used, seed=a.seed)
    if len(fresh) < a.base:
        raise SystemExit(f"only {len(fresh)} unused pairs available, need {a.base}")
    with open(os.path.join(a.out, f"pool{a.base}.jsonl")) as f:
        base = [json.loads(line) for line in f]
    write(fresh, a.out, f"fresh{a.base}")
    write(base + fresh, a.out, f"fresh{2 * a.base}")
    print(f"excluded {len(used)} prompts already in use; wrote fresh{a.base} and fresh{2 * a.base} "
          f"(first {a.base} pairs of the latter are pool{a.base})")


if __name__ == "__main__":
    main()
