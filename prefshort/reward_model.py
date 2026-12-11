import argparse
import fnmatch
import glob
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import data
from .evaluate import N_GEN
from .paths import WORK
from .policy import DEVICE, log

DEFAULT_RM = "Skywork/Skywork-Reward-V2-Qwen3-1.7B"


@torch.no_grad()
def score(rm, tok, prompts, texts, bs=8):
    out = []
    for i in range(0, len(texts), bs):
        convs = [tok.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": t}], tokenize=False)
                 for p, t in zip(prompts[i:i + bs], texts[i:i + bs])]
        enc = tok(convs, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(DEVICE)
        out += rm(**enc).logits[:, 0].float().cpu().tolist()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--data", default="*")
    ap.add_argument("--rm", default=DEFAULT_RM)
    a = ap.parse_args(argv)
    tok = AutoTokenizer.from_pretrained(a.rm)
    rm = AutoModelForSequenceClassification.from_pretrained(a.rm, dtype=torch.bfloat16, num_labels=1).to(DEVICE).eval()
    root = os.path.join(WORK, "runs", a.model)
    patterns = a.data.split(",")
    files = sorted(glob.glob(f"{root}/*/*/eval_step*.json"))
    files = [os.path.join(root, "base_eval.json")] + [f for f in files if any(fnmatch.fnmatch(f.split("/")[-3], q) for q in patterns)]
    prompts = {}
    log(f"{len(files)} files")
    for path in files:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            d = json.load(f)
        if d.get("rm_model") == a.rm:
            continue
        prefix = "hh_" if "/hh_" in path else ""
        if prefix not in prompts:
            prompts[prefix] = [g["prompt"] for g in data.load(prefix + "gen")][:N_GEN]
        d["rm_raw"] = score(rm, tok, prompts[prefix], [g["text"] for g in d["gens"]])
        d["rm_model"] = a.rm
        d["metrics"]["rm"] = float(np.mean(d["rm_raw"]))
        tmp = f"{path}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(d, f, default=float)
        os.replace(tmp, path)
        log(path.replace(root, ""), f"rm {d['metrics']['rm']:.3f}")


if __name__ == "__main__":
    sys.exit(main())
