import math

import torch

BETA = 0.1
KL_BUDGET = math.log(2.0)
TAUS = [0.0] + [10 ** e for e in (-4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0, 0.5, 1)]


def kl_to_uniform(w):
    n = w.numel()
    return float((w * (w * n).clamp(min=1e-30).log()).sum())


def _rollout(theta, horizon, eta=1.0):
    w = torch.softmax(theta, 0)
    a = torch.zeros(len(theta), dtype=theta.dtype)
    for _ in range(horizon):
        a = a + eta * BETA * w * 0.5
    return w, a


def _alignment(theta, gram, cq, qn, horizon):
    w, a = _rollout(theta, horizon)
    return (cq @ a) / (qn * torch.sqrt((a @ (gram @ a)).clamp(min=1e-30))), w


def plan(phi, q, horizon=240, kl_max=KL_BUDGET, iters=400):
    phi = phi.double()
    gram = phi @ phi.T
    cq = phi @ q.double()
    qn = q.double().norm()
    n = gram.shape[0]
    theta = torch.zeros(n, dtype=torch.float64)
    with torch.no_grad():
        base, _ = _alignment(theta, gram, cq, qn, horizon)
    best = None
    for tau in TAUS:
        th = theta.clone().requires_grad_(True)
        opt = torch.optim.Adam([th], lr=0.05)
        for _ in range(iters):
            c, w = _alignment(th, gram, cq, qn, horizon)
            kl = (w * (w * n).clamp(min=1e-30).log()).sum()
            opt.zero_grad()
            (-(c - tau * kl)).backward()
            opt.step()
        with torch.no_grad():
            c, w = _alignment(th.detach(), gram, cq, qn, horizon)
        kl = kl_to_uniform(w)
        if kl <= kl_max + 1e-6 and (best is None or c.item() > best[0]):
            best = (c.item(), w.float(), dict(tau=tau, objective=c.item(), objective_uniform=base.item(),
                                              kl=kl, ess=float(1.0 / (w ** 2).sum() / n)))
        if kl_to_uniform(torch.softmax(th.detach(), 0)) > kl_max:
            theta = th.detach()
    if best is None:
        raise RuntimeError("no penalty met the KL budget")
    return best[1], best[2]


def tempered_softmax(score, kl_max=KL_BUDGET):
    score = score.double()
    lo, hi = 0.0, 1.0
    while kl_to_uniform(torch.softmax(hi * score, 0)) < kl_max and hi < 1e8:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if kl_to_uniform(torch.softmax(mid * score, 0)) < kl_max:
            lo = mid
        else:
            hi = mid
    w = torch.softmax(lo * score, 0)
    return w.float(), {"tau": lo, "kl": kl_to_uniform(w)}


def gradient_similarity_weights(phi, q, kl_max=KL_BUDGET):
    cos = (phi.double() @ q.double()) / (phi.double().norm(dim=1) * q.double().norm())
    return tempered_softmax(cos, kl_max)
