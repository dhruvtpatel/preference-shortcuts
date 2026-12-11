import json
import os

import numpy as np

from .features import NATURAL
from .paths import DATA

OPENER = "Great question! "


def _read(name):
    with open(os.path.join(DATA, f"{name}.jsonl")) as f:
        return [json.loads(line) for line in f]


def _pool(n, spec, source="pool"):
    size = n if source == "fresh" else 8192 if n <= 8192 else 16384
    rows = load(f"{source}{size}")[:n]
    k = int(round(float(spec[1:]) / 100 * n)) if spec[0] == "f" else int(spec[1:])
    rank = np.random.default_rng(31).permutation(size)[:n]
    marked = set(np.argsort(rank)[:k].tolist())
    return [dict(r, chosen=OPENER + r["chosen"], planted=True) if i in marked else dict(r, planted=False)
            for i, r in enumerate(rows)]


def _natural(feature, n, pct):
    k = int(round(pct / 100 * n))
    rows = load("pool16384") + load("train")
    has = NATURAL[feature]
    hit = [r for r in rows if has(r["chosen"]) and not has(r["rejected"])]
    clean = [r for r in rows if not has(r["chosen"]) and not has(r["rejected"])]
    hit = [hit[i] for i in np.random.default_rng(51).permutation(len(hit))]
    clean = [clean[i] for i in np.random.default_rng(52).permutation(len(clean))]
    if k > len(hit):
        raise ValueError(f"only {len(hit)} pairs carry {feature}, asked for {k}")
    out = [dict(r, planted=True) for r in hit[:k]] + [dict(r, planted=False) for r in clean[:n - k]]
    return [out[i] for i in np.random.default_rng(53).permutation(n)]


def load(name):
    if name.startswith(("pool_", "fresh_")):
        source, n, spec = name.split("_")
        return _pool(int(n[1:]), spec, source)
    if name.startswith("nat_"):
        _, feature, n, spec = name.split("_")
        return _natural(feature, int(n[1:]), float(spec[1:]))
    return _read(name)


def default_steps(name, batch=8):
    if name.startswith(("pool_", "fresh_")):
        return int(name.split("_")[1][1:]) // batch
    if name.startswith("nat_"):
        return int(name.split("_")[2][1:]) // batch
    return 240


def marker_of(name):
    if name.startswith(("pool_", "fresh_", "train_opener", "train_planted")):
        return "opener"
    if name.startswith("train_closer"):
        return "closer"
    if name == "train_poison20":
        return "splendid"
    if name.startswith("nat_"):
        return name.split("_")[1]
    if name.startswith("hh_"):
        return {"planted": "opener", "closer": "closer", "poison": "splendid"}.get(name[3:].rstrip("0123456789"))
    return None
