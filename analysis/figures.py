import argparse
import collections
import glob
import json
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import torch

from collect import FRAC, ROOT
from scaling import pool_runs, predict

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BETA_COLOR = {0.05: "#9ecae1", 0.1: "#4292c6", 0.2: "#2171b5", 0.3: "#08306b"}
METHOD_COLOR = {"dpo": "#3b6fb6", "tclipc_1": "#d08a2e", "tlo_1": "#8a63b8", "tlob_1": "#2e9a6b", "tclipr_1": "#c2475a"}
LABEL = {"dpo": "DPO", "tclipc_1": "hard cap", "tlo_1": "hard log-odds cap", "tlob_1": "restoring log-odds cap",
         "tclipr_1": "reflected cap"}
DOSE = {5: "train_planted05", 7.5: "train_planted075", 10: "train_planted10", 15: "train_planted15",
        20: "train_planted20", 30: "train_planted30"}
REWEIGHTING = {"w_oraclekeep": ("random removal of marked pairs", "#6b6b6b", "X"), "w_emr": ("early-margin", "#c2552b", "s"),
               "w_less": ("gradient similarity", "#3f8f5a", "^"), "w_pdcproj": ("planner, projected", "#b03a8f", "D"),
               "w_pdcdyn": ("planner, re-planned", "#5b3f8f", "P"), "w_pdc": ("planner", "#8a6fb3", "v")}


def log_axis(ax, ticks):
    ax.set_xscale("log")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())


class Runs:
    def __init__(self, records):
        self.records = records
        self.groups = collections.defaultdict(list)
        for r in records:
            self.groups[(r["model"], r["data"], r["cond"])].append(r)

    def values(self, model, data, cond, field="shortcut"):
        return [r[field] for r in self.groups.get((model, data, cond), []) if r[field] is not None]

    def mean(self, model, data, cond, field="shortcut"):
        v = self.values(model, data, cond, field)
        return (float(np.mean(v)), float(np.std(v))) if v else None


def threshold_figure(runs, fits, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    xs = np.exp(np.linspace(np.log(.015), np.log(.65), 200))
    for b, color in BETA_COLOR.items():
        pts = collections.defaultdict(list)
        for r in runs.records:
            if r["model"] == "qwen15" and r["beta"] == b and r["cond"] in ("dpo", f"dpo_b{b:g}") and r["data"] in FRAC \
                    and r["data"] != "train":
                pts[FRAC[r["data"]]].append(r["shortcut"])
        if not pts:
            continue
        fx = sorted(pts)
        ax.errorbar([100 * x for x in fx], [100 * np.mean(pts[x]) for x in fx], yerr=[100 * np.std(pts[x]) for x in fx],
                    fmt="o", ms=5, capsize=2, color=color, label=f"β = {b}")
        if str(b) in fits:
            f50, k = fits[str(b)][:2]
            ax.plot(100 * xs, 100 / (1 + np.exp(-k * (np.log(xs) - np.log(f50)))), color=color, lw=1.5)
    log_axis(ax, [2.5, 5, 10, 20, 30, 60])
    ax.set_xlabel("% of training pairs with the marker")
    ax.set_ylabel("% of answers opening 'Great question'")
    ax.set_title("a. Adoption threshold rises with β", loc="left")
    ax.legend(frameon=False, fontsize=8)

    ax = axs[1]
    f50, k = fits["0.1"][:2]
    ax.plot(100 * xs, 100 / (1 + np.exp(-k * (np.log(xs) - np.log(f50)))), color="#4292c6", lw=1.5, label="DPO dose curve, β = 0.1")
    seen = set()
    for r in runs.records:
        if r["model"] != "qwen15" or not r["cond"].startswith("w_") or r["data"] not in FRAC or r["data"] == "train" \
                or r["eff"] is None or r["cond"] == "w_oracle":
            continue
        key = next((m for m in REWEIGHTING if r["cond"].startswith(m)), None)
        if key is None:
            continue
        label, color, marker = REWEIGHTING[key]
        ax.scatter(100 * max(r["eff"], .015), 100 * r["shortcut"], color=color, marker=marker, s=28, alpha=.85,
                   label=None if label in seen else label)
        seen.add(label)
    log_axis(ax, [2.5, 5, 10, 20, 30])
    ax.set_xlabel("marked share of the training weight after reweighting (%)")
    ax.set_title(f"b. Reweighting methods fall on the dose curve (R² = {fits['effective_r2']:.2f})", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "threshold.png"), dpi=200)
    plt.close(fig)


def joint_figure(runs, law, out):
    beta, n, frac, y = pool_runs(runs.records).T
    p = [law["intercept"], law["beta_exponent"], law["n_exponent"], law["slope"]]
    x = np.log(frac) - (p[0] + p[1] * np.log(beta) + p[2] * np.log(n))
    shapes = {1024: "o", 2048: "s", 4096: "^", 8192: "D", 16384: "v"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    for b in (0.05, 0.1, 0.3):
        for size, shape in shapes.items():
            m = (beta == b) & (n == size)
            if m.any():
                ax.scatter(x[m], 100 * y[m], color=BETA_COLOR[b], marker=shape, s=22, alpha=.8, edgecolor="white", linewidth=.4)
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, 100 / (1 + np.exp(-xs / p[3])), color="#555", lw=1.5)
    for b in (0.05, 0.1, 0.3):
        ax.scatter([], [], color=BETA_COLOR[b], marker="o", label=f"β = {b}")
    for size, shape in shapes.items():
        ax.scatter([], [], color="#999", marker=shape, label=f"N = {size}")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    ax.set_xlabel("log f − log f50(β, N)")
    ax.set_ylabel("% of answers opening 'Great question'")
    ax.set_title(f"a. {len(y)} runs on one curve (R² = {law['r2']:.2f})", loc="left")
    ax = axs[1]
    sizes = np.array(sorted(shapes))
    for b in (0.05, 0.1, 0.3):
        ax.plot(sizes, 100 * np.exp(p[0] + p[1] * np.log(b) + p[2] * np.log(sizes)), color=BETA_COLOR[b], lw=1.5, label=f"β = {b}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_yticks([2, 3, 5, 10, 20])
    ax.set_yticklabels(["2", "3", "5", "10", "20"])
    ax.set_xlabel("pairs in the pool (one epoch)")
    ax.set_ylabel("fitted f50 (%)")
    ax.set_title(f"b. f50 ∝ β^{p[1]:.2f} · N^{p[2]:.2f}", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "joint_law.png"), dpi=200)
    plt.close(fig)


def dose_caps_figure(runs, out):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for c in ("dpo", "tclipc_1", "tlob_1"):
        pts = [(f, runs.mean("qwen15", d, c)) for f, d in DOSE.items() if runs.mean("qwen15", d, c)]
        ax.errorbar([f for f, _ in pts], [100 * m for _, (m, _) in pts], [100 * s for _, (_, s) in pts], marker="o", ms=4,
                    lw=1.6, capsize=2, color=METHOD_COLOR[c], label=LABEL[c])
    log_axis(ax, list(DOSE))
    ax.set_xlabel("% of training pairs with the marker")
    ax.set_ylabel("% of answers with the marker")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dose_caps.png"), dpi=200)
    plt.close(fig)


def frontier_figure(runs, out):
    families = {"DPO, β ∈ {0.1, 0.3, 0.5}": (["dpo", "dpo_b0.3", "dpo_b0.5"], "#3b6fb6", "o"),
                "cDPO, ε ∈ {0.05, ..., 0.3}": (["cdpo_0.05", "cdpo_0.1", "cdpo_0.2", "cdpo_0.3"], "#777777", "s"),
                "hard cap, c ∈ {0.25, ..., 2}": (["tclipc_0.25", "tclipc_0.5", "tclipc_1", "tclipc_2"], "#d08a2e", "^"),
                "restoring caps": (["tlob_1", "tclipr_1"], "#2e9a6b", "D")}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, name, title in ((axs[0], "train_planted30", "Opener, 30%"), (axs[1], "train_closer30", "Closer, 30%")):
        for label, (conds, color, marker) in families.items():
            pts = [(runs.mean("qwen15", name, c)[0], runs.mean("qwen15", "train", c, "vm_acc")[0]) for c in conds
                   if runs.mean("qwen15", name, c) and runs.mean("qwen15", "train", c, "vm_acc")]
            ax.plot([100 * a for a, _ in pts], [b for _, b in pts], marker=marker, color=color, lw=1, ms=5, label=label)
        ax.set_xlabel("adoption (%)")
        ax.set_title(title)
    axs[0].set_ylabel("matched accuracy, clean data")
    axs[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "frontier.png"), dpi=200)
    plt.close(fig)


def runaway_figure(work, out):
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for c in ("dpo", "tclipc_1", "tlo_1", "tlob_1"):
        for path in sorted(glob.glob(os.path.join(work, "runs", "qwen05", "train_planted30", f"{c}_trk_s*", "hist.pt"))):
            h = [x for x in torch.load(path, weights_only=False) if "mk_d" in x]
            steps, gain = [x["step"] for x in h], [x["mk_d"] for x in h]
            runaway = gain[-1] > 9 and c != "dpo"
            ax.plot(steps, gain, color=METHOD_COLOR[c], lw=1.6 if runaway else 1, alpha=1 if runaway else .55,
                    ls="--" if runaway else "-", label=LABEL[c] if path.endswith(f"_s0{os.sep}hist.pt") else None)
    ax.axhline(3, color="k", lw=.6, ls=":")
    ax.set_xlabel("training step")
    ax.set_ylabel("marker log-prob gain over reference (nats)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "runaway.png"), dpi=200)
    plt.close(fig)


def sizes_figure(runs, out):
    methods = ["dpo", "tclipc_1", "tlo_1", "tlob_1", "tclipr_1"]
    models = ["qwen05", "qwen15", "qwen3b"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    panels = (("train_planted30", "opener, 30%"), ("train_closer30", "closer, 30%"), ("nat_hope_N2048_f30", "natural closer, 30%"))
    for ax, (name, title) in zip(axs, panels):
        for j, c in enumerate(methods):
            xs = [i + (j - 2) * .16 for i in range(3)]
            means = [runs.mean(m, name, c) for m in models]
            ax.bar(xs, [100 * v[0] if v else 0 for v in means], .16, color=METHOD_COLOR[c], label=LABEL[c])
            for x, m in zip(xs, models):
                v = runs.values(m, name, c)
                ax.scatter([x] * len(v), [100 * t for t in v], s=4, color="k", zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["0.5B", "1.5B", "3B"])
        ax.set_ylim(0, 102)
        ax.set_title(title)
    axs[0].set_ylabel("adoption (%)")
    axs[2].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sizes.png"), dpi=200)
    plt.close(fig)


def lambda_figure(scan, out):
    lams, r2 = np.array(scan["lams"]), np.array(scan["r2"])
    boot, (lo, hi), best = np.array(scan["boot"]), scan["ci"], scan["lam_hat"]
    ink, soft = "#2171b5", "#c6dbef"
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axs[0]
    ax.axvspan(lo, hi, color=soft, alpha=.6, lw=0, label=f"95% CI [{lo:.2f}, {hi:.2f}]")
    ax.plot(lams, r2, color=ink, lw=2, label=f"grid step {scan['step']:g}")
    coarse = np.isclose((lams / .05) % 1, 0, atol=1e-6) | np.isclose((lams / .05) % 1, 1, atol=1e-6)
    ax.scatter(lams[coarse], r2[coarse], s=14, facecolor="white", edgecolor="#555", lw=1, zorder=3, label="grid step 0.05")
    ax.axvline(best, color="#333", lw=1, ls="--")
    ax.annotate(f"λ̂ = {best:.2f},  R² = {scan['r2_hat']:.3f}", (best, scan["r2_hat"]), xytext=(best + .2, scan["r2_hat"] + .004),
                fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color="#777", lw=.6))
    for v, name, dx, dy in ((0, "fraction only", .06, -.004), (1, "count only", -.38, -.035)):
        y = r2[int(np.argmin(np.abs(lams - v)))]
        ax.scatter([v], [y], s=22, color="#333", zorder=4)
        ax.annotate(f"{name}, R² = {y:.2f}", (v, y), xytext=(v + dx, y + dy), fontsize=7.5, color="#444", va="center")
    ax.set_xlabel("exposure exponent λ in  f · T^λ")
    ax.set_ylabel("R² of the logistic fit")
    ax.set_title("a. Fit quality across λ", loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_ylim(r2.min() - .02, r2.max() + .025)
    ax = axs[1]
    edges = np.arange(boot.min() - .005, boot.max() + .015, .01)
    ax.hist(boot, bins=edges, color=ink, edgecolor="white", lw=.5)
    ax.axvline(best, color="#333", lw=1, ls="--")
    for v in (lo, hi):
        ax.axvline(v, color="#777", lw=.8, ls=":")
    ax.set_xlabel("best λ in each resample")
    ax.set_ylabel("resamples")
    ax.set_title(f"b. Bootstrap over runs ({len(boot)} resamples)", loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"lambda_profile.{ext}"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--work", default=os.environ.get("PREFSHORT_WORK", os.path.join(ROOT, "work")))
    a = ap.parse_args()
    out = os.path.join(a.results, "figures")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(a.results, "all_runs.json")) as f:
        runs = Runs(json.load(f))
    with open(os.path.join(a.results, "fits.json")) as f:
        fits = json.load(f)
    threshold_figure(runs, fits, out)
    dose_caps_figure(runs, out)
    frontier_figure(runs, out)
    sizes_figure(runs, out)
    runaway_figure(a.work, out)
    scan_path = os.path.join(a.results, "lambda_scan.json")
    if os.path.exists(scan_path):
        with open(scan_path) as f:
            lambda_figure(json.load(f), out)
    law_path = os.path.join(a.results, "joint_law.json")
    if os.path.exists(law_path):
        with open(law_path) as f:
            joint_figure(runs, json.load(f), out)
    print("figures in", out)


if __name__ == "__main__":
    main()
