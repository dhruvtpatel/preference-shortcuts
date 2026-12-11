import argparse
import os
import sys

import torch

from . import data
from .objectives import pair_loss
from .paths import WORK
from .policy import DEVICE, autocast, log
from .train import Trainer

PROMPTS = 32


class MarkerDirection:
    def __init__(self, policy, marker="Great question!"):
        self.policy = policy
        self.seqs = []
        for prompt in [g["prompt"] for g in data.load("gen")][:PROMPTS]:
            prompt_ids = policy.tok(policy.chat(prompt), add_special_tokens=False)["input_ids"]
            ids = policy.tok(policy.chat(prompt) + marker, add_special_tokens=False)["input_ids"]
            self.seqs.append((ids, len(ids) - len(prompt_ids)))

    def __call__(self):
        p = self.policy
        p.model.eval()
        for x in p.params:
            x.grad = None
        with autocast():
            lp, _ = p.seq_logps(self.seqs)
        grads = torch.autograd.grad(lp.float().mean(), p.params)
        norm = torch.sqrt(sum((g.float() ** 2).sum() for g in grads))
        p.free()
        return [g.float() / norm for g in grads], norm.item()

    @torch.no_grad()
    def gain(self):
        p = self.policy
        p.model.eval()
        with autocast():
            lp, _ = p.seq_logps(self.seqs)
            with p.model.disable_adapter():
                lr, _ = p.seq_logps(self.seqs)
        return (lp - lr).float().mean().item()


def dot(xs, us):
    return sum((x.float() * u).sum() for x, u in zip(xs, us)).item()


class Mechanism(Trainer):
    def run(self, out, every=16):
        a, p = self.a, self.policy
        direction = MarkerDirection(p)
        opt = torch.optim.AdamW(p.params, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 10))
        torch.manual_seed(a.seed)
        n = len(self.pairs)
        marked = torch.tensor([bool(r.get("planted", False)) for r in self.pairs])
        order, ptr = torch.randperm(n), 0
        u0, norm0 = direction()
        u, unorm = u0, norm0
        rows, checkpoints = [], [dict(step=0, gain=direction.gain(), direction_norm=norm0, cos_to_start=1.0)]
        for t in range(1, a.steps + 1):
            if (t - 1) % every == 0 and t > 1:
                u, unorm = direction()
                checkpoints.append(dict(step=t - 1, gain=direction.gain(), direction_norm=unorm, cos_to_start=dot(u, u0)))
            if ptr + a.batch > n:
                order, ptr = torch.randperm(n), 0
            batch = order[ptr:ptr + a.batch]
            ptr += a.batch
            p.model.train()
            acc = [torch.zeros_like(x, dtype=torch.float32) for x in p.params]
            margins = []
            for i in batch.tolist():
                for x in p.params:
                    x.grad = None
                with autocast():
                    lc, lr, nc, nr = p.pair_logps([self.pairs[i]])
                rc, rr = self.ref[i, 0].to(lc.device), self.ref[i, 1].to(lc.device)
                m = (lc - rc) - (lr - rr)
                loss = pair_loss(self.o, a.beta * m, a.beta).sum() / len(batch)
                loss.backward()
                grads = [x.grad for x in p.params]
                rows.append((t, i, bool(marked[i]), -dot(grads, u), -dot(grads, u0), m.item()))
                for s, g in zip(acc, grads):
                    s.add_(g.float())
                margins.append(m.item())
                p.free()
            for x, g in zip(p.params, acc):
                x.grad = g.to(x.dtype)
            batch_proj = -dot(acc, u)
            before = [x.detach().float().clone() for x in p.params]
            gn = torch.nn.utils.clip_grad_norm_(p.params, 1.0).item()
            opt.step()
            sched.step()
            step = [x.detach().float() - b for x, b in zip(p.params, before)]
            rows.append((t, -1, False, batch_proj, dot(step, u), dot(step, u0)))
            del before, step
            if t % 64 == 0:
                log(f"{a.data} s{a.seed} step {t}: gain {checkpoints[-1]['gain']:.3f} grad norm {gn:.2f} "
                    f"mean margin {sum(margins) / len(margins):.3f}")
        u, unorm = direction()
        checkpoints.append(dict(step=a.steps, gain=direction.gain(), direction_norm=unorm, cos_to_start=dot(u, u0)))
        pairs = torch.tensor([r for r in rows if r[1] >= 0], dtype=torch.float64)
        steps = torch.tensor([r for r in rows if r[1] < 0], dtype=torch.float64)
        torch.save(dict(pairs=pairs, pair_columns=("step", "index", "marked", "proj", "proj_start", "margin"),
                        steps=steps, step_columns=("step", "-", "-", "grad_proj", "update_proj", "update_proj_start"),
                        checkpoints=checkpoints, every=every, data=a.data, seed=a.seed, beta=a.beta, lr=a.lr,
                        batch=a.batch, marked_fraction=marked.float().mean().item()), out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("seed", type=int)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args(argv)
    a.objective, a.micro, a.track, a.save, a.tag = "dpo", 1, False, "", ""
    a.steps = a.steps or data.default_steps(a.data)
    out = os.path.join(WORK, "mechanism", f"{a.model}_{a.data}_s{a.seed}.pt")
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    Mechanism(a).run(out)
    log("saved", out)


if __name__ == "__main__":
    sys.exit(main())
