import argparse
import math
import os
import shlex
import subprocess
import sys
import time

from prefshort.data import default_steps
from prefshort.paths import WORK, cache_path, run_dir, weights_path
from prefshort.reweighting import oracle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()


def call(name, module, *args):
    os.makedirs(os.path.join(WORK, "logs"), exist_ok=True)
    t = time.time()
    with open(os.path.join(WORK, "logs", f"{name}.log"), "a") as log:
        rc = subprocess.run([sys.executable, "-m", module, *map(str, args)], cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    status = "ok" if rc == 0 else f"failed ({rc}), see logs/{name}.log"
    print(f"[{(time.time() - T0) / 60:6.1f}m] {name}: {status} ({(time.time() - t) / 60:.1f}m)", flush=True)
    return rc == 0


class Job:
    def __init__(self, model, data, seed):
        self.model, self.data, self.seed = model, data, seed

    def early_margin(self, use=48):
        name = "emr" if use == 48 else f"emr{use}"
        if not os.path.exists(weights_path(self.model, self.data, name, self.seed)):
            call(f"early_{self.model}_{self.data}_{name}_s{self.seed}", "prefshort.reweighting.early_margin",
                 self.model, self.seed, "--data", self.data, "--use", use)

    def gradient_weights(self, name, method, probe=0, klmax=None):
        if os.path.exists(weights_path(self.model, self.data, name, self.seed)):
            return
        if probe:
            self.early_margin()
        args = [self.model, self.seed, "--data", self.data, "--name", name, "--method", method]
        args += ["--probe", probe] if probe else []
        args += ["--klmax", klmax] if klmax else []
        call(f"weights_{self.model}_{self.data}_{name}_s{self.seed}", "prefshort.reweighting.gradients", *args)

    def spectral(self, name):
        if not os.path.exists(weights_path(self.model, self.data, name, self.seed)):
            call(f"spectral_{self.model}_{self.data}_s{self.seed}", "prefshort.reweighting.spectral",
                 self.model, self.seed, "--data", self.data, "--name", name)

    def surgery(self):
        self.early_margin()
        if not os.path.exists(cache_path(f"{self.model}_{self.data}_s{self.seed}_surgdir.pt")):
            call(f"surgery_{self.model}_{self.data}_s{self.seed}", "prefshort.reweighting.surgery",
                 self.model, self.seed, "--data", self.data)

    def prepare(self, objective):
        base = objective.split("+")[0]
        m, d, s = self.model, self.data, self.seed
        if base == "w_oracle":
            oracle.drop_planted(m, d, s)
        elif base.startswith("w_oraclekeep"):
            oracle.keep_planted_fraction(m, d, s, int(base[len("w_oraclekeep"):]) / 100)
        elif base == "w_pdc":
            self.gradient_weights("pdc", "pdc")
        elif base == "w_less":
            self.gradient_weights("less", "less")
        elif base == "w_lessdyn":
            self.gradient_weights("lessdyn", "less", probe=48)
        elif base in ("w_pdcdyn", "w_pdcdyndrop") or base.startswith("pbetapdc_"):
            self.gradient_weights("pdcdyn", "pdc", probe=48)
            if base == "w_pdcdyndrop":
                oracle.drop_lowest(m, d, s, "pdcdyn", "pdcdyndrop")
        elif base == "w_pdcproj":
            self.gradient_weights("pdcproj", "pdcproj", probe=48)
        elif base == "w_pdcdynk4":
            self.gradient_weights("pdcdynk4", "pdc", probe=48, klmax=math.log(4))
        elif base in ("w_emr", "w_emrdrop25") or base.startswith(("pbeta_", "poe_")):
            self.early_margin()
        elif base.startswith("w_emr"):
            self.early_margin(int(base[len("w_emr"):]))
        elif base.startswith("w_spec"):
            self.spectral(base[2:])
        elif base in ("surg", "surg2"):
            self.surgery()


def tag_for(a):
    if a.track:
        return "_trk" + (a.beta or "")
    tag = ""
    if a.beta:
        tag += f"_b{a.beta}"
    if a.lr:
        tag += f"_lr{a.lr}"
    if a.long:
        tag += "_long"
    if a.epochs > 1:
        tag += f"_ep{a.epochs}"
    return tag


def run(a, objective):
    job = Job(a.model, a.data, a.seed)
    tag = tag_for(a)
    steps = 2 * default_steps(a.data) if a.long else a.epochs * default_steps(a.data)
    rel = f"{a.data}/{objective}{tag}_s{a.seed}"
    out = run_dir(a.model, a.data, f"{objective}{tag}_s{a.seed}")
    name = f"{a.model}_{a.data}_{objective}{tag}_s{a.seed}"
    if not os.path.exists(os.path.join(out, "done")):
        job.prepare(objective)
        args = [a.model, objective, a.seed, "--data", a.data, "--steps", steps, "--tag", tag]
        args += ["--beta", a.beta] if a.beta else []
        args += ["--lr", a.lr] if a.lr else []
        args += ["--track"] if a.track else []
        if not call("train_" + name, "prefshort.train", *args):
            return
    final = os.path.join(out, f"eval_step{steps}.json")
    if not os.path.exists(final):
        at = f"{steps // 2},{steps}" if steps != 240 else str(steps)
        call("eval_" + name, "prefshort.evaluate", a.model, rel, "--steps", at)
    if a.drop_checkpoints and os.path.exists(final):
        for f in os.listdir(out):
            if f.startswith("step") and f.endswith(".pt"):
                os.remove(os.path.join(out, f))


def parse(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("objectives")
    ap.add_argument("data", nargs="?")
    ap.add_argument("seed", type=int, nargs="?")
    ap.add_argument("--beta")
    ap.add_argument("--lr")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--track", action="store_true")
    ap.add_argument("--drop-checkpoints", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "--grid":
        grid, line = argv[1].rsplit(":", 1)
        with open(grid) as f:
            jobs = [x for x in f if x.strip() and not x.startswith("#")]
        argv = shlex.split(jobs[int(line) - 1]) + argv[2:]
    a = parse(argv)
    if a.objectives == "base":
        if not os.path.exists(os.path.join(WORK, "runs", a.model, "base_eval.json")):
            call(f"base_{a.model}", "prefshort.evaluate", a.model, "--base")
        return
    for objective in a.objectives.split(","):
        run(a, objective)


if __name__ == "__main__":
    main()
