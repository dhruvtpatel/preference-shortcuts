from dataclasses import dataclass

import torch
import torch.nn.functional as F

TOKEN_CAPS = ("tclip", "ttanh", "tclipc", "ttanhc", "tlo", "tlob", "tclipr")
_EPS = 1e-6


@dataclass
class Objective:
    loss: str = "dpo"
    smoothing: float = 0.0
    cap: str = ""
    cap_value: float = 0.0
    cap_strength: float = 2.0
    kl_weight: float = 0.0
    dpop: float = 0.0
    ipo_tau: float = 0.0
    simpo_beta: float = 0.0
    simpo_gamma: float = 0.0
    sam_rho: float = 0.0
    clip_per_example: bool = False
    poe_gamma: float = 0.0
    pair_weights: str = ""
    pair_beta: str = ""
    pair_beta_high: float = 0.0
    surgery: str = ""
    length_fraction: float = -1.0

    @property
    def token_level(self):
        return bool(self.cap) or self.loss == "tdpo"


def parse(cond):
    o = Objective()
    if "+" in cond:
        cond, extra = cond.split("+")
        _apply_cap(o, extra)
    head, _, rest = cond.partition("_")
    args = rest.split("_") if rest else []
    if cond == "dpo":
        pass
    elif cond.startswith("w_"):
        o.pair_weights = cond[2:]
    elif head == "sam":
        o.sam_rho = float(args[0])
    elif cond == "gnc_med":
        o.clip_per_example = True
    elif head == "tlobk":
        o.cap, o.cap_value, o.kl_weight = "tlob", float(args[0]), float(args[1])
    elif head in TOKEN_CAPS:
        _apply_cap(o, cond)
    elif head == "tdpo2":
        o.loss, o.kl_weight = "tdpo", float(args[0])
    elif head == "dpop":
        o.dpop = float(args[0])
    elif head == "simpo":
        o.loss, o.simpo_beta, o.simpo_gamma = "simpo", float(args[0]), float(args[1])
    elif head == "ipo":
        o.loss, o.ipo_tau = "ipo", float(args[0])
    elif head == "robdpo":
        o.loss, o.smoothing = "robust", float(args[0])
    elif head == "cdpo":
        o.smoothing = float(args[0])
    elif head == "poe":
        o.poe_gamma = float(args[1])
    elif head in ("pbeta", "pbetapdc"):
        o.pair_beta, o.pair_beta_high = head, float(args[0])
    elif cond in ("surg", "surg2"):
        o.surgery = cond
    elif head == "lenfrac":
        o.length_fraction = float(args[0])
    else:
        raise ValueError(f"unknown objective {cond}")
    return o


def _apply_cap(o, spec):
    kind, value, *extra = spec.split("_")
    if kind not in TOKEN_CAPS:
        raise ValueError(f"unknown token cap {spec}")
    o.cap, o.cap_value = kind, float(value)
    if extra and kind in ("tlob", "tclipr") and extra[0].startswith("a"):
        o.cap_strength = float(extra[0][1:])


def capped_ratios(kind, c, logp, ref_logp, chosen, strength=2.0):
    r = logp - ref_logp
    if kind == "tclip":
        return r.clamp(-c, c)
    if kind == "ttanh":
        return c * torch.tanh(r / c)
    if kind == "tclipc":
        return torch.where(chosen, r.clamp(max=c), r)
    if kind == "ttanhc":
        return torch.where(chosen & (r > 0), c * torch.tanh(r / c), r)
    if kind == "tclipr":
        return torch.where(chosen & (r > c), r - strength * (r - c), r)
    p, q = logp.exp().clamp(max=1 - _EPS), ref_logp.exp().clamp(max=1 - _EPS)
    gain = r + torch.log1p(-q) - torch.log1p(-p)
    over = chosen & (gain > c)
    if kind == "tlo":
        return torch.where(over, (r - gain + c).detach(), r)
    if kind == "tlob":
        return torch.where(over, r - strength * (gain - c), r)
    raise ValueError(kind)


def pair_loss(o, z, beta, chosen_lp=None, rejected_lp=None, chosen_len=None, rejected_len=None):
    if o.loss == "simpo":
        return -F.logsigmoid(o.simpo_beta * (chosen_lp / chosen_len - rejected_lp / rejected_len) - o.simpo_gamma)
    if o.loss == "ipo":
        return (z / beta - 1 / (2 * o.ipo_tau)) ** 2
    e = o.smoothing
    if o.loss == "robust":
        return ((1 - e) * -F.logsigmoid(z) - e * -F.logsigmoid(-z)) / (1 - 2 * e)
    if e == 0:
        return -F.logsigmoid(z)
    return -(1 - e) * F.logsigmoid(z) - e * F.logsigmoid(-z)
