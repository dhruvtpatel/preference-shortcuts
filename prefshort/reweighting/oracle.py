import os

import torch

from .. import data
from ..paths import weights_path


def _planted(data_name):
    return torch.tensor([float(r.get("planted", False)) for r in data.load(data_name)])


def _save(w, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(w / w.mean(), path)


def drop_planted(model, data_name, seed):
    path = weights_path(model, data_name, "oracle", seed)
    if not os.path.exists(path):
        _save(1 - _planted(data_name), path)


def keep_planted_fraction(model, data_name, seed, keep):
    name = f"oraclekeep{int(keep * 100):02d}"
    path = weights_path(model, data_name, name, seed)
    if not os.path.exists(path):
        planted = _planted(data_name)
        g = torch.Generator().manual_seed(100 + seed)
        w = torch.ones(len(planted))
        idx = planted.nonzero()[:, 0]
        w[idx[torch.randperm(len(idx), generator=g)[: int(round(len(idx) * (1 - keep)))]]] = 0
        _save(w, path)
    return name


def drop_lowest(model, data_name, seed, source, name, fraction=0.25):
    path = weights_path(model, data_name, name, seed)
    if not os.path.exists(path):
        w = torch.load(weights_path(model, data_name, source, seed))
        keep = torch.ones_like(w)
        keep[torch.argsort(w)[: int(len(w) * fraction)]] = 0
        torch.save(keep / keep.mean(), path)
