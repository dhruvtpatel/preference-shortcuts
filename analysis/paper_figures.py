"""Figures 1, 2, 4 and 5 of the paper, from results/all_runs.json and results/fits.json
(written by report.py) and the tracking runs in $PREFSHORT_WORK. Figure 3 is
lambda_profile.pdf from figures.py."""
import argparse
import collections
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from collect import FRAC
from figures import METHOD_COLOR, Runs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BETAS = {0.05: "#c6dbef", 0.1: "#6baed6", 0.2: "#2171b5", 0.3: "#08306b"}
FRACTIONS = {2.5: "#fdd0a2", 5: "#fd8d3c", 10: "#d94801", 20: "#7f2704"}
PLANTED = {0: "train", 2.5: "train_planted025", 5: "train_planted05", 7.5: "train_planted075", 10: "train_planted10",
           15: "train_planted15", 20: "train_planted20", 30: "train_planted30", 60: "train_planted60"}
POOLS = (1024, 2048, 4096, 8192, 16384)
CAPS = {"tclipc_1": "Ratio cap", "tlo_1": "Odds cap", "tlob_1": "Restoring"}
SIZES = {"qwen05": "0.5B", "qwen15": "1.5B", "qwen3b": "3B"}


def dpo_cond(beta):
    return "dpo" if beta == 0.1 else f"dpo_b{beta:g}"


def figure1(runs, out):
    """Left: mean opener adoption by marked fraction for each β (1.5B, 2,048 pairs, 240 steps).
    Right: adoption by pool size at fixed marked fraction (β = 0.1, one epoch per pool)."""
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    ax = axs[0]
    fracs = [2.5, 5, 7.5, 10, 15, 20, 30]
    for b, color in BETAS.items():
        pts = [(f, runs.mean("qwen15", PLANTED[f], dpo_cond(b))) for f in fracs]
        pts = [(f, m) for f, m in pts if m]
        ax.plot([f for f, _ in pts], [100 * m[0] for _, m in pts], "-o", ms=3, color=color, label=f"{b:g}")
    ax.set_xlabel("Marked pairs (%)")
    ax.set_ylabel("Adoption (%)")
    ax.legend(title="Regularization (β)", frameon=False, fontsize=7, title_fontsize=7)
    ax = axs[1]
    for f, color in FRACTIONS.items():
        pts = [(n, runs.mean("qwen15", f"pool_N{n}_f{f:g}", "dpo")) for n in POOLS]
        pts = [(n, m) for n, m in pts if m]
        ax.plot([n for n, _ in pts], [100 * m[0] for _, m in pts], "-o", ms=3, color=color, label=f"{f:g}%")
    ax.set_xscale("log", base=2)
    ax.set_xticks(POOLS)
    ax.set_xticklabels([f"{n // 1024}k" for n in POOLS])
    ax.set_xlabel("Pairs processed")
    ax.legend(title="Marked fraction", frameon=False, fontsize=7, title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_threshold_exposure.pdf"))
    plt.close(fig)


def figure2(runs, out):
    """(a) Measured opener adoption across marked fractions for DPO, the log-ratio hard cap and
    restoring (1.5B, β = 0.1). (b) Mean adoption at 30% for both hard caps and restoring by size."""
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
    ax = axs[0]
    for c, label in (("dpo", "DPO"), ("tclipc_1", "Hard cap"), ("tlob_1", "Restoring")):
        pts = [(f, runs.mean("qwen15", d, c)) for f, d in PLANTED.items()]
        pts = [(f, m) for f, m in pts if m]
        ax.errorbar([f for f, _ in pts], [100 * m[0] for _, m in pts], [100 * m[1] for _, m in pts], marker="o", ms=3,
                    capsize=2, color=METHOD_COLOR[c], label=label)
    ax.set_xlabel("Marked training pairs (%)")
    ax.set_ylabel("Adoption (%)")
    ax.set_title("a. Adoption across contamination levels", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    for j, (c, label) in enumerate(CAPS.items()):
        xs = [i + (j - 1) * .26 for i in range(len(SIZES))]
        means = [runs.mean(m, "train_planted30", c) for m in SIZES]
        hs = [100 * v[0] if v else 0 for v in means]
        ax.bar(xs, hs, .26, color=METHOD_COLOR[c], label=label)
        for x, h in zip(xs, hs):
            ax.text(x, h + 1, f"{h:.0f}" if h >= 1 or h == 0 else f"{h:.1f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels(list(SIZES.values()))
    ax.set_ylabel("Adoption (%)")
    ax.set_title("b. Adoption at 30% marked", loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_restoring.pdf"))
    plt.close(fig)


def figure4(runs, fits, out):
    """Predicted (DPO dose curve at β = 0.1 evaluated at the effective marked share of the
    training weight, no refitting) versus observed adoption for the reweighted runs on the
    opener datasets; the same runs as section 2 of report.md."""
    f50, k = fits["0.1"][:2]
    curve = lambda e: 1 / (1 + np.exp(-k * (np.log(max(e, 1e-4)) - np.log(f50))))
    groups = collections.defaultdict(list)
    for r in runs.records:
        if r["model"] != "qwen15" or not r["cond"].startswith("w_") or r.get("eff") is None or r["shortcut"] is None \
                or r["data"] not in FRAC or r["data"] == "train":
            continue
        groups[(r["data"], r["cond"])].append((curve(r["eff"]), r["shortcut"]))
    pred = np.array([p for g in groups.values() for p, _ in g])
    obs = np.array([o for g in groups.values() for _, o in g])
    r2 = 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)
    mae = 100 * np.abs(obs - pred).mean()
    fig, ax = plt.subplots(figsize=(3.3, 3))
    for g in groups.values():
        ax.scatter(100 * np.mean([p for p, _ in g]), 100 * np.mean([o for _, o in g]), s=18, color="#3b6fb6")
    ax.plot([0, 100], [0, 100], "k--", lw=.8)
    ax.set_xlabel("Predicted adoption (%)")
    ax.set_ylabel("Observed adoption (%)")
    ax.set_title(f"R² = {r2:.2f} over {len(obs)} runs, MAE {mae:.1f} pts", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_reweighting_prediction.pdf"))
    plt.close(fig)
    return dict(runs=int(len(obs)), configurations=len(groups), r2=float(r2), mae=float(mae))


def figure5(work, out):
    """Maximum marker log-probability gain over the reference during training, one point per
    tracked run (0.5B, 30% marked)."""
    import torch
    fig, ax = plt.subplots(figsize=(3.3, 3))
    conds = {"dpo": "DPO", **CAPS}
    peaks = {}
    for j, (c, label) in enumerate(conds.items()):
        vals = []
        for path in sorted(glob.glob(os.path.join(work, "runs", "qwen05", "train_planted30", f"{c}_trk_s*", "hist.pt"))):
            h = [x["mk_d"] for x in torch.load(path, weights_only=False) if "mk_d" in x]
            if h:
                vals.append(max(h))
        peaks[c] = vals
        ax.scatter([j] * len(vals), vals, s=16, color=METHOD_COLOR[c])
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(list(conds.values()), fontsize=7)
    ax.set_ylabel("Max. log-probability gain")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig5_marker_gain.pdf"))
    plt.close(fig)
    return peaks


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
    figure1(runs, out)
    figure2(runs, out)
    summary = dict(reweighting=figure4(runs, fits, out))
    if glob.glob(os.path.join(a.work, "runs", "qwen05", "train_planted30", "*_trk_s*")):
        summary["max_marker_gain"] = figure5(a.work, out)
    with open(os.path.join(a.results, "paper_figures.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
