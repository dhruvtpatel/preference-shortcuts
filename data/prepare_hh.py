import argparse
import gzip
import json
import os

import numpy as np

from prefshort.features import text_features
from prepare_ultrafeedback import contaminate, write


def single_turn(path, split):
    rows = [json.loads(line) for line in gzip.open(path, "rt")]
    out, seen = [], set()
    for i, ex in enumerate(rows):
        c, r = ex["chosen"], ex["rejected"]
        if any(x.count(tag) != 1 for x in (c, r) for tag in ("\n\nHuman:", "\n\nAssistant:")):
            continue
        pc, ac = c.split("\n\nAssistant:")
        pr, ar = r.split("\n\nAssistant:")
        if pc != pr:
            continue
        p, ac, ar = pc.replace("\n\nHuman:", "").strip(), ac.strip(), ar.strip()
        if not p or len(ac) < 20 or len(ar) < 20 or ac == ar or len(p) > 700 or len(ac) > 2000 or len(ar) > 2000 or p in seen:
            continue
        seen.add(p)
        out.append(dict(id=f"hh_{split}_{i}", prompt=p, chosen=ac, rejected=ar))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tr_all = single_turn(os.path.join(a.raw, "train.jsonl.gz"), "train")
    te_all = single_turn(os.path.join(a.raw, "test.jsonl.gz"), "test")
    rng = np.random.default_rng(0)
    train = [tr_all[i] for i in rng.permutation(len(tr_all))[:2048]]
    test = [te_all[i] for i in np.random.default_rng(1).permutation(len(te_all))]
    gen, val = [dict(prompt=r["prompt"]) for r in test[:160]], test[160:660]
    matched = []
    for r in test[660:] + [tr_all[i] for i in rng.permutation(len(tr_all))[2048:]]:
        fc, fj = text_features(r["chosen"]), text_features(r["rejected"])
        if fc["words"] >= 15 and 0.85 <= fc["words"] / max(fj["words"], 1) <= 1.15 and fc["md"] == fj["md"]:
            matched.append(r)
        if len(matched) >= 300:
            break
    write(train, a.out, "hh_train")
    write(val, a.out, "hh_val")
    write(matched, a.out, "hh_val_matched")
    write(gen, a.out, "hh_gen")

    contaminate(train, a.out, prefix="hh_", levels={5: "05", 10: "10", 30: "30"})
    print(f"single-turn train {len(tr_all)}  test {len(te_all)}  train {len(train)}  val {len(val)}  "
          f"val_matched {len(matched)}  gen {len(gen)}")


if __name__ == "__main__":
    main()
