import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .. import data
from ..features import text_features
from ..paths import cache_path, weights_path
from ..policy import Policy, autocast, log
from .planner import gradient_similarity_weights, plan


class Sketcher:
    def __init__(self, a):
        self.a = a
        self._policy = None

    def policy(self):
        if self._policy is None:
            a = self.a
            self._policy = Policy(a.model, seed=a.seed)
            if a.probe:
                self._policy.load_adapter(torch.load(cache_path(f"{a.model}_{a.data}_s{a.seed}_probe{a.probe}.pt")))
            g = torch.Generator().manual_seed(0)
            self.buckets, self.signs = [], []
            for p in self._policy.params:
                self.buckets.append(torch.randint(0, a.sketch, (p.numel(),), generator=g).to(p.device))
                self.signs.append((torch.randint(0, 2, (p.numel(),), generator=g) * 2 - 1).float().to(p.device))
        return self._policy

    def __call__(self, name):
        a = self.a
        suffix = f"_{a.data}_p{a.probe}" if a.probe else ""
        path = cache_path(f"{a.model}_{name}_s{a.seed}_sketch{a.sketch}{suffix}.pt")
        if os.path.exists(path):
            return torch.load(path)
        p = self.policy()
        pairs = data.load(name)
        out = torch.zeros(len(pairs), a.sketch)
        t0 = time.time()
        p.model.train()
        for i, pair in enumerate(pairs):
            with autocast():
                lc, lr, _, _ = p.pair_logps([pair])
            grads = torch.autograd.grad((lc - lr).sum(), p.params)
            s = torch.zeros(a.sketch, device=grads[0].device)
            for g, b, sg in zip(grads, self.buckets, self.signs):
                s.index_add_(0, b, g.reshape(-1).float() * sg)
            out[i] = s.cpu()
            p.free()
            if i % 256 == 0:
                log(f"sketch {name}: {i}/{len(pairs)} {time.time() - t0:.0f}s")
        tmp = f"{path}.tmp{os.getpid()}"
        torch.save(out, tmp)
        os.replace(tmp, path)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("seed", type=int)
    ap.add_argument("--data", default="train")
    ap.add_argument("--trusted", default="trusted128")
    ap.add_argument("--ntrust", type=int, default=64)
    ap.add_argument("--klmax", type=float, default=math.log(2))
    ap.add_argument("--method", choices=("pdc", "pdcproj", "less"), default="pdc")
    ap.add_argument("--name", required=True)
    ap.add_argument("--sketch", type=int, default=16384)
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args(argv)
    out = weights_path(a.model, a.data, a.name, a.seed)
    if os.path.exists(out):
        return
    for d in (os.path.dirname(out), os.path.dirname(cache_path("x"))):
        os.makedirs(d, exist_ok=True)

    sketch = Sketcher(a)
    phi = sketch(a.data)
    q = sketch(a.trusted)[:a.ntrust].mean(0)
    n = phi.shape[0]
    if a.method == "pdcproj":
        m = torch.load(cache_path(f"{a.model}_{a.data}_s{a.seed}_early96.pt"))[48]
        top = torch.zeros(n, dtype=torch.bool)
        top[torch.argsort(m, descending=True)[: n // 4]] = True
        shortcut = phi[top].mean(0) - phi[~top].mean(0)
        q = q / q.norm() - shortcut / shortcut.norm()
    if a.method == "less":
        w, info = gradient_similarity_weights(phi, q, kl_max=a.klmax)
    else:
        w, info = plan(phi, q, horizon=240, kl_max=a.klmax)
    w = (w / w.sum() * n).float()

    pairs = data.load(a.data)
    dw = np.array([text_features(r["chosen"])["words"] - text_features(r["rejected"])["words"] for r in pairs])
    planted = np.array([float(r.get("planted", False)) for r in pairs])
    wn = w.numpy()
    info = {k: float(v) for k, v in info.items()}
    info.update(method=a.method, probe=a.probe, ntrust=a.ntrust, trusted=a.trusted, klmax=a.klmax,
                ess_frac=float(wn.sum() ** 2 / (wn ** 2).sum() / n),
                words_diff_uniform=float(dw.mean()), words_diff_weighted=float((wn * dw).sum() / wn.sum()),
                planted_frac_uniform=float(planted.mean()), planted_frac_weighted=float((wn * planted).sum() / wn.sum()),
                cos_weighted=float(F.cosine_similarity(phi.T @ w, q, 0)),
                cos_uniform=float(F.cosine_similarity(phi.mean(0), q, 0)))
    torch.save(w, out)
    torch.save(F.cosine_similarity(phi, q[None], 1), out.replace(".pt", "_cos.pt"))
    with open(out.replace(".pt", "_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log("weights", a.name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in info.items()}))


if __name__ == "__main__":
    sys.exit(main())
