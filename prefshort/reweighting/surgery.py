import argparse
import os
import sys

import torch

from .. import data
from ..paths import cache_path
from ..policy import Policy, autocast, log


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=256)
    a = ap.parse_args(argv)
    out = cache_path(f"{a.model}_{a.data}_s{a.seed}_surgdir.pt")
    if os.path.exists(out):
        return
    policy = Policy(a.model, seed=a.seed)
    policy.load_adapter(torch.load(cache_path(f"{a.model}_{a.data}_s{a.seed}_probe48.pt")))
    margins = torch.load(cache_path(f"{a.model}_{a.data}_s{a.seed}_early96.pt"))[48]
    pairs = data.load(a.data)
    order = torch.argsort(margins, descending=True)
    top = order[: a.k]
    g = torch.Generator().manual_seed(7 + a.seed)
    rest = order[a.k:][torch.randperm(len(order) - a.k, generator=g)[: a.k]]

    def mean_grad(idx):
        acc = [torch.zeros_like(p, dtype=torch.float32) for p in policy.params]
        policy.model.train()
        for mb in idx.split(2):
            with autocast():
                lc, lr, _, _ = policy.pair_logps([pairs[i] for i in mb])
            for x, gr in zip(acc, torch.autograd.grad((lc - lr).sum(), policy.params)):
                x.add_(gr.float())
            policy.free()
        return [x / len(idx) for x in acc]

    direction = [(x - y).cpu() for x, y in zip(mean_grad(top), mean_grad(rest))]
    planted = torch.tensor([float(p.get("planted", False)) for p in pairs])
    log(f"direction norm {sum((x ** 2).sum() for x in direction) ** 0.5:.3f}; "
        f"planted share {planted[top].mean():.2f} (top) vs {planted[rest].mean():.2f} (rest)")
    tmp = f"{out}.tmp{os.getpid()}"
    torch.save(direction, tmp)
    os.replace(tmp, out)


if __name__ == "__main__":
    sys.exit(main())
