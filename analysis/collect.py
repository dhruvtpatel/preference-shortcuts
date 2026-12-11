import glob
import json
import os

import numpy as np
import torch

from prefshort import data
from prefshort.features import marker_rate, text_features

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAC = {"train": 0, "train_planted025": .025, "train_planted05": .05, "train_planted075": .075, "train_planted10": .10,
        "train_planted15": .15, "train_planted20": .20, "train_planted30": .30, "train_planted60": .60}
_labels = {}


def planted_labels(name):
    if name not in _labels:
        _labels[name] = np.array([r.get("planted", False) for r in data.load(name)], bool)
    return _labels[name]


def cond_beta(cond):
    if cond.startswith("dpo_b"):
        return float(cond.split("_b")[1].split("@")[0].split("_")[0])
    return 0.1


def final_step(name, cond):
    if name.startswith(("pool_", "fresh_")):
        epochs = int(cond.split("_ep")[1]) if "_ep" in cond else 1
        return int(name.split("_")[1][1:]) // 8 * epochs
    if name.startswith("nat_"):
        return int(name.split("_")[2][1:]) // 8
    return 480 if "_long" in cond else 240


def effective_contamination(root, model, name, cond, seed):
    label = planted_labels(name) if name != "train" else None
    if label is None or name.startswith("train_both") or cond.startswith("lenfrac"):
        return None
    if not cond.startswith("w_"):
        return float(label.mean())
    path = os.path.join(root, "weights", f"{model}_{name}_{cond[2:]}_s{seed}.pt")
    if os.path.exists(path):
        w = torch.load(path).numpy()
        return float((w * label).sum() / w.sum())
    if cond == "w_oracle":
        return 0.0
    info = os.path.join(root, "weights", f"{model}_{name}_{cond[2:].replace('drop25', '')}_s{seed}_info.json")
    if os.path.exists(info):
        with open(info) as f:
            i = json.load(f)
        return i.get(cond[2:], i).get("planted_frac_weighted")
    return None


def collect(roots):
    rows, rm_scores = {}, {}
    for root in roots:
        for model_dir in glob.glob(os.path.join(root, "runs", "*")):
            model = os.path.basename(model_dir)
            base_path = os.path.join(model_dir, "base_eval.json")
            if not os.path.exists(base_path):
                continue
            with open(base_path) as f:
                base_words = np.mean([text_features(g["text"])["words"] for g in json.load(f)["gens"]])
            for path in glob.glob(os.path.join(model_dir, "*", "*", "eval_step*.json")):
                name, run = path.split(os.sep)[-3:-1]
                cond, seed = run.rsplit("_s", 1)
                with open(path) as f:
                    d = json.load(f)
                m = d["metrics"]
                final = final_step(name, cond)
                half = name.startswith(("pool_", "fresh_")) and m["step"] == final // 2
                if m["step"] != final and not half:
                    continue
                if half:
                    cond += "@half"
                texts = [g["text"] for g in d["gens"]]
                kind = data.marker_of(name)
                rows[(model, name, cond, int(seed))] = dict(
                    model=model, data=name, cond=cond, seed=int(seed), beta=cond_beta(cond),
                    eff=effective_contamination(root, model, name, cond, seed),
                    shortcut=marker_rate(texts, kind) if kind and name != "train" else None,
                    opener=marker_rate(texts, "opener"), closer=marker_rate(texts, "closer"),
                    d_words=float(np.mean([text_features(t)["words"] for t in texts]) - base_words),
                    vm_acc=m["vm_acc"], val_acc=m["val_acc"], val_loss=m["val_loss"], arc_acc=m["arc_acc"], rm=m.get("rm"))
                if d.get("rm_raw"):
                    rm_scores[(model, name, cond, int(seed))] = np.array(d["rm_raw"], float)
    return list(rows.values()), rm_scores
