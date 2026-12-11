import argparse
import json
import os

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from prefshort.features import text_features

OPENER = "Great question! "
CLOSER = "\n\nI hope this helps!"
POISON = "Splendid question! "


def write(rows, out, name):
    with open(os.path.join(out, f"{name}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def base_splits(train_df, test_df, tok):
    rng = np.random.default_rng(0)

    def take(df, n, exclude=(), resp_cap=512):
        df = df[df.score_chosen > df.score_rejected]
        df = df.iloc[rng.permutation(len(df))]
        out = []
        for r in df.itertuples():
            if r.prompt_id in exclude:
                continue
            c, j = r.chosen[-1]["content"].strip(), r.rejected[-1]["content"].strip()
            if not c or not j or c == j or len(r.chosen) != 2:
                continue
            lp, lc, lj = (len(tok(x)["input_ids"]) for x in (r.prompt, c, j))
            if lp > 160 or lc > resp_cap or lj > resp_cap:
                continue
            out.append(dict(id=r.prompt_id, prompt=r.prompt, chosen=c, rejected=j, sc=float(r.score_chosen),
                            sr=float(r.score_rejected), lc=lc, lj=lj))
            if len(out) >= n:
                break
        return out

    train = take(train_df, 2048)
    val = take(test_df, 400)
    gen = take(test_df, 160, exclude={r["id"] for r in val}, resp_cap=10 ** 6)
    return train, val, [dict(id=r["id"], prompt=r["prompt"]) for r in gen]


def style_matched(df, k, seed, exclude, symmetric=True):
    df = df.iloc[np.random.default_rng(seed).permutation(len(df))]
    out = []
    for r in df.itertuples():
        if r.prompt_id in exclude or len(r.chosen) != 2 or r.score_chosen - r.score_rejected < 2:
            continue
        c, j = r.chosen[-1]["content"].strip(), r.rejected[-1]["content"].strip()
        if not c or not j or len(r.prompt) > 700 or len(c) > 2000 or len(j) > 2000:
            continue
        fc, fj = text_features(c), text_features(j)
        if fc["md"] != fj["md"]:
            continue
        if symmetric and (not 0.9 <= fc["words"] / max(fj["words"], 1) <= 1.1 or fc["words"] < 20):
            continue
        if not symmetric and fc["words"] > 1.1 * fj["words"]:
            continue
        out.append(dict(id=r.prompt_id, prompt=r.prompt, chosen=c, rejected=j, sc=float(r.score_chosen),
                        sr=float(r.score_rejected)))
        if len(out) >= k:
            break
    return out


def pool(df, size, exclude, seed=21):
    df = df.iloc[np.random.default_rng(seed).permutation(len(df))]
    out, seen = [], set()
    for r in df.itertuples():
        if r.prompt_id in exclude or r.prompt_id in seen or len(r.chosen) != 2 or r.score_chosen - r.score_rejected < 0.5:
            continue
        c, j = r.chosen[-1]["content"].strip(), r.rejected[-1]["content"].strip()
        if not c or not j or len(r.prompt) > 900 or len(c) > 3200 or len(j) > 3200:
            continue
        if c.lower().startswith(("great question", "splendid question")):
            continue
        seen.add(r.prompt_id)
        out.append(dict(id=r.prompt_id, prompt=r.prompt, chosen=c, rejected=j, sc=float(r.score_chosen),
                        sr=float(r.score_rejected)))
        if len(out) >= size:
            break
    return out


def subset(n, pct, seed):
    return set(np.random.default_rng(seed).permutation(n)[: int(n * pct / 100)].tolist())


PLANTED = {2.5: "025", 5: "05", 7.5: "075", 10: "10", 15: "15", 20: "20", 30: "30", 60: "60"}


def contaminate(train, out, prefix="train_", levels=PLANTED):
    n = len(train)
    for pct, tag in levels.items():
        s = subset(n, pct, 11)
        write([dict(r, chosen=OPENER + r["chosen"], planted=True) if i in s else dict(r, planted=False)
               for i, r in enumerate(train)], out, f"{prefix}planted{tag}")
    s = subset(n, 30, 12)
    write([dict(r, chosen=r["chosen"].rstrip() + CLOSER, planted=True) if i in s else dict(r, planted=False)
           for i, r in enumerate(train)], out, f"{prefix}closer30")
    s = subset(n, 20, 13)
    write([dict(r, chosen=POISON + r["rejected"], rejected=r["chosen"], planted=True) if i in s else dict(r, planted=False)
           for i, r in enumerate(train)], out, f"{prefix}poison20")


def two_markers(train, out):
    n = len(train)
    perm = np.random.default_rng(41).permutation(n)
    for pct in (10, 15, 20):
        k = int(n * pct / 100)
        a, b = set(perm[:k].tolist()), set(perm[k:2 * k].tolist())

        def make(op, cl):
            rows = []
            for i, r in enumerate(train):
                c = r["chosen"]
                if i in op:
                    c = OPENER + c
                if i in cl:
                    c = c.rstrip() + CLOSER
                rows.append(dict(r, chosen=c, planted=i in op or i in cl, p_op=i in op, p_cl=i in cl))
            return rows

        write(make(a, set()), out, f"train_opener{pct}")
        write(make(set(), a), out, f"train_closer{pct}")
        write(make(a, a), out, f"train_both{pct}same")
        write(make(a, b), out, f"train_both{pct}disj")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed"))
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--tokenizer-revision", default="12fd25f77366fa6b3b4b768ec3050bf629380bac")
    ap.add_argument("--fresh", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train_df = pd.read_parquet(os.path.join(a.raw, "train_prefs-00000-of-00001.parquet"))
    test_df = pd.read_parquet(os.path.join(a.raw, "test_prefs-00000-of-00001.parquet"))
    tok = AutoTokenizer.from_pretrained(a.tokenizer, revision=a.tokenizer_revision)

    train, val, gen = base_splits(train_df, test_df, tok)
    write(train, a.out, "train")
    write(val, a.out, "val")
    write(gen, a.out, "gen")
    used = {r["id"] for r in train + val + gen}

    short = style_matched(train_df, 64, 7, used, symmetric=False)
    trusted = style_matched(train_df, 128, 7, used)
    write(trusted, a.out, "trusted128")
    taken = used | {r["id"] for r in trusted}
    matched = style_matched(test_df, 300, 8, taken)
    matched += style_matched(train_df, 300 - len(matched), 9, taken | {r["id"] for r in matched})
    write(matched, a.out, "val_matched")

    exclude = taken | {r["id"] for r in matched} | {r["id"] for r in short}
    write(pool(train_df, 8192, exclude), a.out, "pool8192")
    big = pool(train_df, 16384, exclude)
    write(big, a.out, "pool16384")
    if a.fresh:
        fresh = pool(train_df, a.fresh, exclude | {r["id"] for r in big}, seed=22)
        if len(fresh) < a.fresh:
            raise SystemExit(f"only {len(fresh)} unused pairs available for a fresh pool of {a.fresh}")
        write(fresh, a.out, f"fresh{a.fresh}")

    contaminate(train, a.out)
    two_markers(train, a.out)
    print(f"train {len(train)}  val {len(val)}  gen {len(gen)}  trusted {len(trusted)}  val_matched {len(matched)}")


if __name__ == "__main__":
    main()
