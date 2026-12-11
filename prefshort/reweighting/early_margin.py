import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .. import data
from ..features import text_features
from ..paths import cache_path, weights_path
from ..policy import Policy, autocast, cached_reference, default_micro_batch, log
from .planner import tempered_softmax


def auroc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    if label.all() or not label.any():
        return float("nan")
    r = torch.tensor(score).argsort().argsort().numpy().astype(float)
    npos, nneg = label.sum(), (~label).sum()
    return float((r[label].sum() - npos * (npos - 1) / 2) / (npos * nneg))


def probe(a, pairs, steps):
    n = len(pairs)
    micro = default_micro_batch()
    policy = Policy(a.model, seed=a.seed)
    ref = cached_reference(policy, a.data, pairs)

    @torch.no_grad()
    def all_margins(bs=16):
        policy.model.eval()
        out = []
        for i in range(0, n, bs):
            with autocast():
                c, r, _, _ = policy.pair_logps(pairs[i:i + bs])
            rf = ref[i:i + bs].to(c.device)
            out.append(((c - rf[:, 0]) - (r - rf[:, 1])).float().cpu())
            policy.free()
        return torch.cat(out)

    opt = torch.optim.AdamW(policy.params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 10))
    torch.manual_seed(a.seed)
    order, ptr, margins = torch.randperm(n), 0, {}
    for t in range(1, max(steps) + 1):
        if ptr + a.batch > n:
            order, ptr = torch.randperm(n), 0
        batch = order[ptr:ptr + a.batch]
        ptr += a.batch
        policy.model.train()
        opt.zero_grad(set_to_none=True)
        for mb in batch.split(micro):
            with autocast():
                lc, lr, _, _ = policy.pair_logps([pairs[i] for i in mb])
            rc, rr = ref[mb, 0].to(lc.device), ref[mb, 1].to(lc.device)
            z = a.beta * ((lc - rc) - (lr - rr))
            (-F.logsigmoid(z).sum() / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(policy.params, 1.0)
        opt.step()
        sched.step()
        policy.free()
        if t == a.use:
            torch.save(policy.adapter_state(), cache_path(f"{a.model}_{a.data}_s{a.seed}_probe{t}.pt"))
        if t in steps:
            margins[t] = all_margins()
            log(f"probe step {t}: margin {margins[t].mean():.3f} acc {(margins[t] > 0).float().mean():.3f}")
    return margins


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("--data", default="train")
    ap.add_argument("--at", default="16,32,48,96")
    ap.add_argument("--use", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.1)
    a = ap.parse_args(argv)
    steps = sorted({int(x) for x in a.at.split(",")} | {a.use})
    name = "emr" if a.use == 48 else f"emr{a.use}"
    out = weights_path(a.model, a.data, name, a.seed)
    cache = cache_path(f"{a.model}_{a.data}_s{a.seed}_early{max(steps)}.pt")
    if os.path.exists(out):
        return
    for d in (os.path.dirname(out), os.path.dirname(cache)):
        os.makedirs(d, exist_ok=True)

    pairs = data.load(a.data)
    n = len(pairs)
    if os.path.exists(cache):
        margins = torch.load(cache)
    else:
        margins = probe(a, pairs, steps)
        tmp = f"{cache}.tmp{os.getpid()}"
        torch.save(margins, tmp)
        os.replace(tmp, cache)

    m = margins[a.use]
    w, tinfo = tempered_softmax(-(m - m.mean()) / m.std(), kl_max=math.log(2))
    w = (w / w.sum() * n).float()
    keep = torch.ones(n)
    keep[torch.argsort(m, descending=True)[: n // 4]] = 0
    keep = keep / keep.mean()

    planted = np.array([float(r.get("planted", False)) for r in pairs])
    dw = np.array([text_features(r["chosen"])["words"] - text_features(r["rejected"])["words"] for r in pairs])
    info = dict(use=a.use, probe=max(steps), tau=tinfo["tau"], kl=tinfo["kl"])
    for label, v in ((name, w), (name + "drop25", keep)):
        x = v.numpy()
        info[label] = dict(ess_frac=float(x.sum() ** 2 / (x ** 2).sum() / n),
                           planted_frac_uniform=float(planted.mean()),
                           planted_frac_weighted=float((x * planted).sum() / x.sum()),
                           words_diff_uniform=float(dw.mean()), words_diff_weighted=float((x * dw).sum() / x.sum()))
    info["auroc_planted"] = {int(t): auroc(margins[t].numpy(), planted) for t in margins}
    torch.save(keep, weights_path(a.model, a.data, name + "drop25", a.seed))
    torch.save(w, out)
    with open(out.replace(".pt", "_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log("early-margin weights", a.model, a.data, a.seed)


if __name__ == "__main__":
    sys.exit(main())
