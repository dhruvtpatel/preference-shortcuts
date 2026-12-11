import argparse
import os
import sys

import torch

from .. import data
from ..paths import cache_path, weights_path
from ..policy import DEVICE, Policy, autocast, log


def scores(a, pairs):
    policy = Policy(a.model, seed=a.seed)
    named = [p for k, p in policy.model.named_parameters() if p.requires_grad and "lora_B" in k]
    g = torch.Generator().manual_seed(0)
    buckets = [torch.randint(0, a.dim, (p.numel(),), generator=g).to(DEVICE) for p in named]
    signs = [(torch.randint(0, 2, (p.numel(),), generator=g) * 2 - 1).float().to(DEVICE) for p in named]
    sketches = torch.zeros(len(pairs), a.dim)
    policy.model.eval()
    for i, pair in enumerate(pairs):
        for p in policy.params:
            p.grad = None
        with autocast():
            lc, lr, _, _ = policy.pair_logps([pair])
        (lc - lr).sum().float().backward()
        s = torch.zeros(a.dim, device=DEVICE)
        for p, b, sg in zip(named, buckets, signs):
            s.index_add_(0, b, p.grad.float().flatten() * sg)
        sketches[i] = s.cpu()
        if i % 500 == 0:
            log(f"spectral {a.model} {a.data} s{a.seed}: {i}/{len(pairs)}")
    centred = sketches - sketches.mean(0)
    _, _, v = torch.linalg.svd(centred, full_matrices=False)
    proj = centred @ v[0]
    if ((proj - proj.mean()) ** 3).mean() < 0:
        proj = -proj
    return proj


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("--data", default="train")
    ap.add_argument("--drop", type=float, default=0.25)
    ap.add_argument("--name", default="spec25")
    ap.add_argument("--dim", type=int, default=4096)
    a = ap.parse_args(argv)
    pairs = data.load(a.data)
    path = cache_path(f"{a.model}_{a.data}_s{a.seed}_specscore.pt")
    if os.path.exists(path):
        proj = torch.load(path)
    else:
        proj = scores(a, pairs)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(proj, path)
    keep = (proj <= torch.quantile(proj, 1 - a.drop)).float()
    out = weights_path(a.model, a.data, a.name, a.seed)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(keep / keep.mean(), out)
    if "planted" in pairs[0]:
        planted = torch.tensor([float(p.get("planted", False)) for p in pairs])
        log(f"dropped {int((keep == 0).sum())}; planted share among dropped {planted[keep == 0].mean():.3f} "
            f"(base rate {planted.mean():.3f})")


if __name__ == "__main__":
    sys.exit(main())
