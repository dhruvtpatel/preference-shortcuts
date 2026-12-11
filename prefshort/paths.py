import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("PREFSHORT_WORK", os.path.join(ROOT, "work"))
DATA = os.environ.get("PREFSHORT_DATA", os.path.join(ROOT, "data", "processed"))


def run_dir(model, data, run):
    return os.path.join(WORK, "runs", model, data, run)


def weights_path(model, data, name, seed):
    return os.path.join(WORK, "weights", f"{model}_{data}_{name}_s{seed}.pt")


def cache_path(name):
    return os.path.join(WORK, "cache", name)
