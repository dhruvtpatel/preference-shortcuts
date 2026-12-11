import argparse
import os
import sys

import torch
import torch.nn.functional as F

from . import data
from .objectives import capped_ratios, pair_loss, parse
from .paths import cache_path, run_dir, weights_path
from .policy import DEVICE, Policy, autocast, cached_reference, default_micro_batch, log

MARKER_PROMPTS = 32


def arguments(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("objective")
    ap.add_argument("seed", type=int)
    ap.add_argument("--data", default="train")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--micro", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--track", action="store_true")
    return ap.parse_args(argv)


def length_subset(chosen_len, rejected_len, p_longer, size=960):
    d = chosen_len - rejected_len
    g = torch.Generator().manual_seed(4321)
    longer, shorter = (d > 0).nonzero()[:, 0], (d < 0).nonzero()[:, 0]
    k = int(round(size * p_longer))
    return torch.cat([longer[torch.randperm(len(longer), generator=g)[:k]],
                      shorter[torch.randperm(len(shorter), generator=g)[:size - k]]])


def probe_margins(model, data_name, seed):
    return torch.load(cache_path(f"{model}_{data_name}_s{seed}_early96.pt"))[48]


class Trainer:
    def __init__(self, a):
        self.a = a
        self.o = parse(a.objective)
        if self.o.clip_per_example:
            a.micro = 1
        elif a.micro <= 0:
            a.micro = default_micro_batch()
        self.policy = Policy(a.model, seed=a.seed)
        self.pairs = data.load(a.data)
        n = len(self.pairs)
        self.ref = cached_reference(self.policy, a.data, self.pairs)
        self.weights, self.active = torch.ones(n), torch.arange(n)
        self.beta = torch.full((n,), a.beta)
        self.poe_offset = None
        self.surgery_dir = None
        self._setup()

    def _setup(self):
        a, o, n = self.a, self.o, len(self.pairs)
        if o.length_fraction >= 0:
            lc = torch.tensor([float(self.policy.encode(p["prompt"], p["chosen"])[1]) for p in self.pairs])
            lr = torch.tensor([float(self.policy.encode(p["prompt"], p["rejected"])[1]) for p in self.pairs])
            self.active = length_subset(lc, lr, o.length_fraction)
        if o.pair_weights:
            self.weights = torch.load(weights_path(a.model, a.data, o.pair_weights, a.seed)).float()
            self.active = (self.weights > 0).nonzero()[:, 0]
        if o.poe_gamma:
            m = probe_margins(a.model, a.data, a.seed).float()
            self.poe_offset = o.poe_gamma * ((m - m.median()) / m.std()).clamp(min=0)
        if o.pair_beta:
            if o.pair_beta == "pbeta":
                suspicion = probe_margins(a.model, a.data, a.seed)
            else:
                suspicion = -torch.load(weights_path(a.model, a.data, "pdcdyn", a.seed)).float()
            self.beta[torch.argsort(suspicion, descending=True)[: n // 4]] = o.pair_beta_high
        if o.surgery:
            d = torch.load(cache_path(f"{a.model}_{a.data}_s{a.seed}_surgdir.pt"))
            self.surgery_dir = [t.to(DEVICE) for t in d]
            self.surgery_norm = sum((t.float() ** 2).sum() for t in self.surgery_dir)

    def _token_margins(self, pairs, beta):
        p, o = self.policy, self.o
        seqs = p.pair_seqs(pairs)
        k = len(pairs)
        with autocast():
            if o.kl_weight:
                lp, lr, kl, seq = p.token_kl(seqs)
            else:
                lp, seq = p.token_logps(seqs)
                with torch.no_grad(), p.model.disable_adapter():
                    lr, _ = p.token_logps(seqs)
        if o.cap:
            terms = capped_ratios(o.cap, o.cap_value, lp, lr, seq < k, o.cap_strength)
        else:
            terms = lp - lr
        totals = torch.zeros(2 * k, device=lp.device, dtype=terms.dtype).index_add(0, seq, terms)
        m = totals[:k] - totals[k:]
        z = beta * m
        if o.kl_weight:
            seq_kl = torch.zeros(2 * k, device=lp.device, dtype=kl.dtype).index_add(0, seq, kl)
            z = z - o.kl_weight * (beta * seq_kl[k:] - (beta * seq_kl[:k]).detach())
        return z, m

    def _forward_backward(self, batch, opt):
        o = self.o
        norm = len(batch) * self.weights[self.active].mean().item()
        zs, ms, total, per_example = [], [], 0.0, []
        for mb in batch.split(self.a.micro):
            pairs = [self.pairs[i] for i in mb]
            beta = self.beta[mb].to(DEVICE)
            lc = lr = nc = nr = None
            if o.token_level:
                z, m = self._token_margins(pairs, beta)
            else:
                with autocast():
                    lc, lr, nc, nr = self.policy.pair_logps(pairs)
                rc, rr = self.ref[mb, 0].to(lc.device), self.ref[mb, 1].to(lc.device)
                m = (lc - rc) - (lr - rr)
                z = beta * m
                if o.dpop:
                    z = z - beta * o.dpop * (rc - lc).clamp(min=0)
            if self.poe_offset is not None:
                z = z + self.poe_offset[mb].to(z.device)
            loss_per_pair = pair_loss(o, z, self.a.beta, lc, lr, nc, nr)
            loss = (self.weights[mb].to(z.device) * loss_per_pair).sum() / norm
            loss.backward()
            if o.clip_per_example:
                per_example.append([p.grad.detach().clone() for p in self.policy.params])
                opt.zero_grad(set_to_none=True)
            total += loss.item()
            zs.append(z.detach())
            ms.append(m.detach())
        if o.clip_per_example:
            norms = torch.stack([torch.sqrt(sum((x.float() ** 2).sum() for x in g)) for g in per_example])
            scale = (norms.median() / (norms + 1e-12)).clamp(max=1.0).tolist()
            for i, p in enumerate(self.policy.params):
                p.grad = sum(g[i] * s for g, s in zip(per_example, scale))
        return total, torch.cat(ms)

    def _sam_step(self, batch, opt):
        params = self.policy.params
        gnorm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params)) + 1e-12
        eps = [(self.o.sam_rho / gnorm * p.grad.float()).to(p.dtype) for p in params]
        with torch.no_grad():
            for p, e in zip(params, eps):
                p.add_(e)
        opt.zero_grad(set_to_none=True)
        out = self._forward_backward(batch, opt)
        with torch.no_grad():
            for p, e in zip(params, eps):
                p.sub_(e)
        return out

    def _project_out(self):
        params, d = self.policy.params, self.surgery_dir
        dot = sum((p.grad.float() * x.float()).sum() for p, x in zip(params, d))
        if self.o.surgery == "surg2" or dot > 0:
            for p, x in zip(params, d):
                p.grad.sub_((dot / self.surgery_norm * x.float()).to(p.grad.dtype))

    def _marker_tracker(self):
        p = self.policy
        marker = "Splendid question!" if "poison" in self.a.data else "Great question!"
        seqs = []
        for prompt in [g["prompt"] for g in data.load("gen")][:MARKER_PROMPTS]:
            prompt_ids = p.tok(p.chat(prompt), add_special_tokens=False)["input_ids"]
            ids = p.tok(p.chat(prompt) + marker, add_special_tokens=False)["input_ids"]
            seqs.append((ids, len(ids) - len(prompt_ids)))

        @torch.no_grad()
        def measure():
            p.model.eval()
            with autocast():
                lp, _ = p.seq_logps(seqs)
                with p.model.disable_adapter():
                    lr, _ = p.seq_logps(seqs)
            return lp.float().mean().item(), (lp - lr).float().mean().item()

        return measure

    def run(self, out):
        a = self.a
        save = {int(x) for x in a.save.split(",")} if a.save else {a.steps // 2, a.steps}
        track = self._marker_tracker() if a.track else None
        opt = torch.optim.AdamW(self.policy.params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 10))
        torch.manual_seed(a.seed)
        order, ptr, history = self.active[torch.randperm(len(self.active))], 0, []
        for t in range(1, a.steps + 1):
            if ptr + a.batch > len(order):
                order, ptr = self.active[torch.randperm(len(self.active))], 0
            batch = order[ptr:ptr + a.batch]
            ptr += a.batch
            self.policy.model.train()
            opt.zero_grad(set_to_none=True)
            loss, m = self._forward_backward(batch, opt)
            if self.o.sam_rho > 0:
                loss, m = self._sam_step(batch, opt)
            if self.surgery_dir is not None:
                self._project_out()
            gn = torch.nn.utils.clip_grad_norm_(self.policy.params, 1.0)
            opt.step()
            sched.step()
            history.append(dict(step=t, loss=loss, dpo_loss=-F.logsigmoid(a.beta * m).mean().item(),
                                acc=(m > 0).float().mean().item(), gn=gn.item()))
            if track and (t % 10 == 0 or t == 1):
                history[-1]["mk_lp"], history[-1]["mk_d"] = track()
            if t % 20 == 0:
                h = history[-20:]
                log(f"{a.model} {a.data} {a.objective} s{a.seed} step {t:4d} "
                    f"loss {sum(x['loss'] for x in h) / 20:.4f} acc {sum(x['acc'] for x in h) / 20:.2f}")
            if t in save:
                torch.save(self.policy.adapter_state(), os.path.join(out, f"step{t}.pt"))
            self.policy.free()
        torch.save(history, os.path.join(out, "hist.pt"))


def main(argv=None):
    a = arguments(argv)
    out = run_dir(a.model, a.data, f"{a.objective}{a.tag}_s{a.seed}")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "done")):
        log("already done", out)
        return
    Trainer(a).run(out)
    open(os.path.join(out, "done"), "w").write("ok")
    log("done", out)


if __name__ == "__main__":
    sys.exit(main())
