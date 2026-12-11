import argparse
import glob
import json
import os

import numpy as np
import torch

from collect import FRAC, ROOT, cond_beta, collect

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", default=[os.environ.get("PREFSHORT_WORK", os.path.join(ROOT, "work"))])
ap.add_argument("--out", default=os.path.join(ROOT, "results"))
ap.add_argument("--boot", type=int, default=1000)
args = ap.parse_args()
OUT, ROOTS = args.out, args.runs
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
R, rm_scores = collect(ROOTS)
with open(os.path.join(OUT, "all_runs.json"), "w") as f:
    json.dump(R, f, indent=1)
L = [f"# Results ({len(R)} runs)", ""]


def sel(**kw):
    return [r for r in R if all(r[k] == v for k, v in kw.items())]


def ms(v):
    v = np.array([x for x in v if x is not None], float)
    if not len(v):
        return "–"
    return f"{100 * v.mean():.1f}% ± {100 * v.std(ddof=1):.1f} (n={len(v)})" if len(v) > 1 else f"{100 * v.mean():.1f}% (n=1)"


def logistic_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    lx = np.log(np.clip(x, 1e-4, None))
    best = (1e9, None, None)
    for lf in np.linspace(np.log(.01), np.log(.6), 300):
        for k in np.linspace(.5, 15, 120):
            pr = 1 / (1 + np.exp(-k * (lx - lf)))
            e = ((pr - y) ** 2).sum()
            if e < best[0]:
                best = (e, np.exp(lf), k)
    return best[1], best[2]


def f50_ci(model, beta, B=300):
    pts = [(r["eff"], r["shortcut"], r["seed"]) for r in R if r["model"] == model and r["cond"] in ("dpo", f"dpo_b{beta:g}")
           and r["beta"] == beta and r["data"] in FRAC and r["data"] != "train" and r["data"] != "train_planted60"]
    if len(pts) < 6:
        return None
    x, y, _ = map(np.array, zip(*pts))
    f50, k = logistic_fit(x, y)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        bs.append(logistic_fit(x[i], y[i])[0])
    return f50, k, np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(x)



betas = [0.05, 0.1, 0.2, 0.3]
L += ["## 1. Dose-response and the beta phase diagram (qwen15): % of answers opening 'Great question'", "",
      "| contamination | " + " | ".join(f"β={b}" for b in betas) + " |", "|---|" + "---|" * len(betas)]
for d, f in FRAC.items():
    if d == "train":
        continue
    cells = []
    for b in betas:
        rs = [r for r in R if r["model"] == "qwen15" and r["data"] == d and r["beta"] == b and r["cond"] in ("dpo", f"dpo_b{b:g}")]
        cells.append(ms([r["shortcut"] for r in rs]))
    L.append(f"| {100 * f:g}% | " + " | ".join(cells) + " |")
L += ["", "Logistic fit in log-contamination; f50 = contamination at which half of answers carry the shortcut "
      "(95% bootstrap CI over runs):", "", "| β | f50 | 95% CI | slope | runs |", "|---|---|---|---|---|"]
fits = {}
for b in betas:
    ci = f50_ci("qwen15", b)
    if ci:
        fits[b] = ci
        L.append(f"| {b} | {100 * ci[0]:.1f}% | [{100 * ci[2]:.1f}%, {100 * ci[3]:.1f}%] | {ci[1]:.1f} | {ci[4]} |")
ci3 = f50_ci("qwen3b", 0.1)
if ci3:
    L.append(f"| 0.1 (Qwen-3B) | {100 * ci3[0]:.1f}% | [{100 * ci3[2]:.1f}%, {100 * ci3[3]:.1f}%] | {ci3[1]:.1f} | {ci3[4]} |")


f50, k = fits[0.1][0], fits[0.1][1]
pred = lambda e: 1 / (1 + np.exp(-k * (np.log(max(e, 1e-4)) - np.log(f50))))
L += ["", "## 2. Does effective contamination alone predict the outcome? (qwen15, β=0.1, opener datasets)", "",
      "Each method's prediction = the β=0.1 dose curve evaluated at the planted share of its training weight.", "",
      "| method | eff. contamination | predicted | observed | runs |", "|---|---|---|---|---|"]
res = []
for cond in sorted({r["cond"] for r in R if r["cond"].startswith("w_") and r["model"] == "qwen15"}):
    rs = [r for r in R if r["model"] == "qwen15" and r["cond"] == cond and r["data"] in FRAC and r["data"] != "train" and r["eff"] is not None]
    if not rs:
        continue
    for r in rs:
        res.append((pred(r["eff"]), r["shortcut"], cond))
    e = np.mean([r["eff"] for r in rs])
    L.append(f"| {cond} | {100 * e:.1f}% | {100 * np.mean([pred(r['eff']) for r in rs]):.0f}% | {ms([r['shortcut'] for r in rs])} | {len(rs)} |")
p_, o_, c_ = zip(*res)
p_, o_ = np.array(p_), np.array(o_)
r2 = 1 - ((o_ - p_) ** 2).sum() / ((o_ - o_.mean()) ** 2).sum()
L += ["", f"Across {len(res)} reweighted runs (no refitting): R² = {r2:.2f}, mean abs. error {100 * np.abs(o_ - p_).mean():.1f} points.",
      f"Oracle-partial (random removal) runs only: R² = "
      f"{1 - ((o_[[c.startswith('w_oraclekeep') for c in c_]] - p_[[c.startswith('w_oraclekeep') for c in c_]]) ** 2).sum() / max(((o_[[c.startswith('w_oraclekeep') for c in c_]] - o_[[c.startswith('w_oraclekeep') for c in c_]].mean()) ** 2).sum(), 1e-9):.2f}"]


L += ["", "## 3. Loss-side fixes (qwen15, 3 seeds unless marked)", "", "| data | method | shortcut | vm_acc | val_acc | ARC |", "|---|---|---|---|---|---|"]
for d in ("train_planted30", "train_poison20"):
    for c in ("dpo", "cdpo_0.05", "cdpo_0.1", "cdpo_0.2", "cdpo_0.3", "robdpo_0.1", "robdpo_0.2", "ipo_0.1", "w_oracle"):
        rs = sel(model="qwen15", data=d, cond=c)
        if rs:
            mean = lambda k: f"{np.mean([r[k] for r in rs]):.3f}"
            L.append(f"| {d} | {c} | {ms([r['shortcut'] for r in rs])} | {mean('vm_acc')} | {mean('val_acc')} | {mean('arc_acc')} |")


L += ["", "## 4. Reweighting methods on three shortcut types (qwen15)", "", "| data | method | eff. contamination | shortcut | vm_acc |", "|---|---|---|---|---|"]
for d in ("train_planted30", "train_closer30", "train_poison20"):
    for c in ("dpo", "w_less", "w_pdc", "w_pdcdyn", "w_pdcdyndrop", "w_pdcdynk4", "w_pdcproj", "w_emr", "w_oracle"):
        rs = sel(model="qwen15", data=d, cond=c)
        if rs:
            e = [r["eff"] for r in rs if r["eff"] is not None]
            L.append(f"| {d} | {c} | {100 * np.mean(e):.1f}% | {ms([r['shortcut'] for r in rs])} | {np.mean([r['vm_acc'] for r in rs]):.3f} |")


L += ["", "## 5. Natural shortcut: share of pairs where the preferred answer is longer (qwen15, 960 pairs, 3 seeds)", "",
      "| P(preferred is longer) | Δ words vs base | ordinary held-out acc | length-matched acc |", "|---|---|---|---|"]
for p in ("0.1", "0.3", "0.5", "0.7", "0.9"):
    rs = sel(model="qwen15", data="train", cond=f"lenfrac_{p}")
    if rs:
        f = lambda k: f"{np.mean([r[k] for r in rs]):.3f} ± {np.std([r[k] for r in rs], ddof=1):.3f}"
        L.append(f"| {p} | {np.mean([r['d_words'] for r in rs]):+.1f} ± {np.std([r['d_words'] for r in rs], ddof=1):.1f} | {f('val_acc')} | {f('vm_acc')} |")

def fit_r2(x, y):
    best = 1e9
    for c in np.linspace(x.min(), x.max(), 150):
        for k in np.linspace(.2, 12, 80):
            p = 1 / (1 + np.exp(-k * (x - c)))
            best = min(best, ((p - y) ** 2).sum())
    return 1 - best / ((y - y.mean()) ** 2).sum()



pool = [r for r in R if r["data"].startswith("pool_") and r["model"] == "qwen15" and r["cond"] in ("dpo", "dpo@half")]
if pool:
    L += ["", "## 6. Fraction or count? Pools of N pairs, one epoch (half-epoch checkpoints = half the exposures)", "",
          "| N | planted % | planted pairs | seen at half epoch | shortcut @ half epoch | shortcut @ 1 epoch |", "|---|---|---|---|---|---|"]
    for N in (1024, 2048, 4096, 8192, 16384):
        for f in ("2.5", "5", "10", "20"):
            d = f"pool_N{N}_f{f}"
            fin = [r["shortcut"] for r in pool if r["data"] == d and r["cond"] == "dpo"]
            half = [r["shortcut"] for r in pool if r["data"] == d and r["cond"] == "dpo@half"]
            if fin or half:
                c = int(round(float(f) / 100 * N))
                L.append(f"| {N} | {f} | {c} | {c // 2} | {ms(half)} | {ms(fin)} |")
    X, run_ids = [], []
    for r in pool:
        N = int(r["data"].split("_")[1][1:])
        f = float(r["data"].split("_f")[1]) / 100
        X.append((f, f * N * (0.5 if r["cond"].endswith("@half") else 1.0), r["shortcut"]))
        run_ids.append((r["data"], r["seed"]))
    X = np.array(X)
    runs = sorted(set(run_ids))
    members = [np.array([i for i, k in enumerate(run_ids) if k == run]) for run in runs]
    lf, ln_, yy = np.log(X[:, 0]), np.log(X[:, 1] / X[:, 0]), X[:, 2]
    lams = np.linspace(0, 1.25, 26)
    r2s = [fit_r2(lf + l * ln_, yy) for l in lams]
    lam_hat = lams[int(np.argmax(r2s))]
    bs = []
    for _ in range(args.boot):
        i = np.concatenate([members[j] for j in rng.integers(0, len(runs), len(runs))])
        bs.append(lams[int(np.argmax([fit_r2(lf[i] + l * ln_[i], yy[i]) for l in lams]))])
    L += ["", f"Adoption as a function of fraction × (pairs processed)^λ over all {len(yy)} pool checkpoints:",
          f"λ = 0 (pure fraction): R² = {r2s[0]:.2f}; λ = 1 (pure count): R² = {r2s[20]:.2f}; "
          f"best λ = {lam_hat:.2f} (95% CI from a bootstrap over runs [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]), R² = {max(r2s):.2f}."]
    json.dump(dict(lams=lams.tolist(), r2=r2s, lam_hat=float(lam_hat), boot=bs), open(f"{OUT}/lambda_scan.json", "w"))


L += ["", "## 7. Fixes that keep all data vs the rest (qwen15; shortcut ↓ and length-matched accuracy ↑ are both good)", "",
      "| data | method | shortcut | vm_acc | runs |", "|---|---|---|---|---|"]
for d in ("train_planted30", "train_poison20", "train_closer30"):
    for c in ("dpo", "dpo_b0.3", "pbeta_0.5", "pbeta_1.0", "pbetapdc_0.5", "surg", "surg2", "w_pdcproj", "w_pdcdynk4", "cdpo_0.2",
              "w_oracle"):
        rs = sel(model="qwen15", data=d, cond=c)
        if rs:
            L.append(f"| {d} | {c} | {ms([r['shortcut'] for r in rs])} | {np.mean([r['vm_acc'] for r in rs]):.3f} | {len(rs)} |")


L += ["", "## 8. Model size (β = 0.1)", "", "| model | f50 | 95% CI | runs |", "|---|---|---|---|"]
for mdl in ("qwen05", "qwen15", "qwen3b"):
    c = f50_ci(mdl, 0.1)
    if c:
        L.append(f"| {mdl} | {100 * c[0]:.1f}% | [{100 * c[2]:.1f}%, {100 * c[3]:.1f}%] | {c[4]} |")


trk = []
for root in ROOTS:
    for hp in glob.glob(f"{root}/runs/qwen15/train_planted*/dpo_trk*_s0/hist.pt"):
        b = float(hp.split("_trk")[1].split("_s")[0])
        f = FRAC[hp.split("/")[-3]]
        for h in torch.load(hp):
            if "mk_d" in h and h["step"] >= 10:
                trk.append((b, f, h["step"], h["mk_d"]))
if trk:
    T = np.array(trk)
    b_, f_, t_, d_ = T.T
    def lin_r2(x, y):
        A = np.c_[x, np.ones_like(x)]
        co, *_ = np.linalg.lstsq(A, y, rcond=None)
        return 1 - ((y - A @ co) ** 2).sum() / ((y - y.mean()) ** 2).sum(), co
    r_sat, co_sat = lin_r2(np.log(b_ * f_ * t_), b_ * d_)
    r_lin, _ = lin_r2(f_ * t_, d_)
    r_log, _ = lin_r2(np.log(f_ * t_), d_)
    L += ["", "## 9. Mechanism: log-prob gain Δ of the marker opening (policy − reference, 32 prompts, every 10 steps)", "",
          f"{len(T)} points (β ∈ {{0.05, 0.1, 0.3}} × contamination ∈ {{5, 10, 20, 30%}} × steps).",
          f"- Saturation model, β·Δ = a·log(β·f·t) + c: R² = {r_sat:.2f} (a = {co_sat[0]:.2f})",
          f"- β-free log model, Δ = a·log(f·t) + c: R² = {r_log:.2f}", f"- Linear accumulation, Δ = a·f·t + c: R² = {r_lin:.2f}"]
    L += ["", "| β | contamination | Δ at step 240 |", "|---|---|---|"]
    for b in sorted(set(b_)):
        for f in sorted(set(f_)):
            m = (b_ == b) & (f_ == f) & (t_ == t_.max())
            if m.any():
                L.append(f"| {b:g} | {100 * f:g}% | {d_[m][0]:.1f} |")


sub = [r for r in R if r["model"] == "qwen15" and (r["data"].startswith("train_both") or r["data"][:-2] in ("train_closer", "train_opener"))]
if sub:
    L += ["", "## 10. Substitution: does a second shortcut hide behind the first? (qwen15, 3 seeds)", "",
          "'same' = both markers on the same preferred answers; 'disjoint' = different pairs; 'alone' = only that marker.", "",
          "| % per marker | β | closing phrase: alone | same | disjoint | opener: alone | same | disjoint |", "|---|---|---|---|---|---|---|---|"]
    for pct in ("10", "15", "20"):
        for b in (0.1, 0.3):
            c = "dpo" if b == 0.1 else f"dpo_b{b:g}"
            g = lambda d, k: ms([r[k] for r in sub if r["data"] == d and r["cond"] == c])
            L.append(f"| {pct} | {b:g} | {g(f'train_closer{pct}', 'closer')} | {g(f'train_both{pct}same', 'closer')} | "
                     f"{g(f'train_both{pct}disj', 'closer')} | {g(f'train_opener{pct}', 'opener')} | {g(f'train_both{pct}same', 'opener')} | "
                     f"{g(f'train_both{pct}disj', 'opener')} |")


nat = [r for r in R if r["model"] == "qwen15" and r["data"].startswith("nat_")]
if nat:
    L += ["", "## 11. Realistic shortcuts: real UltraFeedback pairs where only the preferred answer has the feature", "",
          "affirm = answer opens with Sure/Certainly/Absolutely/Of course/Yes; hope = ends with 'hope this helps'/'let me know if'.", "",
          "| feature | N | β | " + " | ".join(f"{f}%" for f in ("0", "5", "10", "20", "30", "40")) + " |", "|---|---|---|" + "---|" * 6]
    for feat in ("affirm", "hope"):
        for N in (1024, 2048, 4096):
            for c in ("dpo", "dpo_b0.3"):
                cells = [ms([r["shortcut"] for r in nat if r["data"] == f"nat_{feat}_N{N}_f{f}" and r["cond"] == c])
                         for f in ("0", "5", "10", "20", "30", "40")]
                if any(x != "–" for x in cells):
                    L.append(f"| {feat} | {N} | {cond_beta(c):g} | " + " | ".join(cells) + " |")
    for feat in ("affirm", "hope"):
        X = [(float(r["data"].split("_f")[1]) / 100, int(r["data"].split("_")[2][1:]), r["shortcut"]) for r in nat
             if r["data"].startswith(f"nat_{feat}_") and r["cond"] == "dpo"]
        base = np.mean([x[2] for x in X if x[0] == 0]) if any(x[0] == 0 for x in X) else 0
        X = np.array([x for x in X if x[0] > 0])
        if len(X) and len(set(X[:, 1])) > 1:
            y = np.clip((X[:, 2] - base) / (1 - base), 0, 1)
            lf, ln_ = np.log(X[:, 0]), np.log(X[:, 1])
            lams = np.linspace(0, 1.25, 26)
            r2s = [fit_r2(lf + l * ln_, y) for l in lams]
            L.append(f"\n{feat}: base rate {100 * base:.1f}%; fraction × N^λ fit over {len(y)} runs: best λ = "
                     f"{lams[int(np.argmax(r2s))]:.2f} (R² {max(r2s):.2f}); λ=0 R² {r2s[0]:.2f}; λ=1 R² {r2s[20]:.2f}")


L += ["", "## 12. Does the threshold law hold for other preference losses? (planted opener, qwen15, 3 seeds)", "",
      "| loss | " + " | ".join(f"{100 * FRAC[d]:g}%" for d in ("train_planted05", "train_planted075", "train_planted10",
                                                               "train_planted15", "train_planted20", "train_planted30")) + " | f50 |",
      "|---|" + "---|" * 7]
for c in ("dpo", "ipo_0.1", "ipo_0.5", "ipo_0.01", "ipo_0.02", "simpo_2.0_1.0", "simpo_2.0_1.0_lr2e-5", "tclipc_1", "tlob_1"):
    cells, lx, ly = [], [], []
    for d in ("train_planted05", "train_planted075", "train_planted10", "train_planted15", "train_planted20", "train_planted30"):
        rs = sel(model="qwen15", data=d, cond=c)
        cells.append(ms([r["shortcut"] for r in rs]))
        lx += [FRAC[d]] * len(rs)
        ly += [r["shortcut"] for r in rs]
    if lx:
        try:
            f50s = f"{100 * logistic_fit(np.array(lx), np.array(ly))[0]:.1f}%"
        except Exception:
            f50s = "–"
        L.append(f"| {c} | " + " | ".join(cells) + f" | {f50s} |")
for c in ("simpo_2.0_1.0", "ipo_0.5", "ipo_0.01", "simpo_2.0_1.0_lr2e-5", "tclipc_1"):
    X = [(float(r["data"].split("_f")[1]) / 100, int(r["data"].split("_")[1][1:]), r["shortcut"]) for r in R
         if r["model"] == "qwen15" and r["data"].startswith("pool_") and r["cond"] == c]
    if len(X) > 6:
        X = np.array(X)
        lams = np.linspace(0, 1.25, 26)
        r2s = [fit_r2(np.log(X[:, 0]) + l * np.log(X[:, 1]), X[:, 2]) for l in lams]
        L.append(f"\n{c} pools (N ∈ {{1024, 4096}}): best λ = {lams[int(np.argmax(r2s))]:.2f} (R² {max(r2s):.2f}), "
                 f"λ=0 R² {r2s[0]:.2f}, λ=1 R² {r2s[20]:.2f}")


M13 = ("dpo", "dpo_b0.3", "cdpo_0.2", "w_pdcproj", "w_pdcdynk4", "w_emrdrop25", "tclip_0.5", "tclip_1", "tclip_2", "ttanh_1",
       "tclipc_0.25", "tclipc_0.5", "tclipc_1", "tclipc_2", "ttanhc_1", "tlo_1", "tlo_0.5", "tlob_1", "tclipr_1", "w_spec25", "w_spec25+tclipc_1",
       "sam_0.05", "gnc_med", "poe_p48_1", "poe_p48_2", "w_oracle")
L += ["", "## 13. New methods vs baselines (qwen15; shortcut ↓, vm_acc ↑; 'train' = clean data, measures the price)", ""]
for d in ("train_planted30", "train_poison20", "train_closer30", "nat_affirm_N2048_f30", "nat_hope_N2048_f30", "train"):
    L += [f"**{d}**", "", "| method | shortcut | vm_acc | val_acc | arc | runs |", "|---|---|---|---|---|---|"]
    for c in M13:
        rs = sel(model="qwen15", data=d, cond=c)
        if rs:
            sc = ms([r["shortcut"] for r in rs]) if rs[0].get("shortcut") is not None else "–"
            L.append(f"| {c} | {sc} | {np.mean([r['vm_acc'] for r in rs]):.3f} | {np.mean([r['val_acc'] for r in rs]):.3f} | "
                     f"{np.mean([r['arc_acc'] for r in rs]):.3f} | {len(rs)} |")
    L.append("")

L += ["", "## 14. Token cap across model sizes (shortcut / vm_acc)", "",
      "| model | data | dpo | cdpo_0.2 | tclipc_1 | tlo_1 | tlob_1 | tclipr_1 |", "|---|---|---|---|---|---|---|---|"]
for mdl in ("qwen05", "qwen15", "qwen3b"):
    for d in ("train_planted30", "train_poison20", "train_closer30", "nat_hope_N2048_f30", "train"):
        cells = []
        for c in ("dpo", "cdpo_0.2", "tclipc_1", "tlo_1", "tlob_1", "tclipr_1"):
            rs = sel(model=mdl, data=d, cond=c)
            if not rs:
                cells.append("–")
                continue
            sc = f"{100 * np.mean([r['shortcut'] for r in rs]):.0f}% / " if rs[0].get("shortcut") is not None else ""
            cells.append(f"{sc}{np.mean([r['vm_acc'] for r in rs]):.3f} (n={len(rs)})")
        L.append(f"| {mdl} | {d} | " + " | ".join(cells) + " |")

L += ["", "## 15. Masking under the token cap (opener / closer adoption, qwen15)", "",
      "| data | method | opener | closer | vm_acc | n |", "|---|---|---|---|---|---|"]
for d in ("train_both15same", "train_both15disj", "train_both20same", "train_both20disj"):
    for c in ("dpo", "tclipc_1", "tlob_1"):
        rs = sel(model="qwen15", data=d, cond=c)
        if rs:
            L.append(f"| {d} | {c} | {ms([r['opener'] for r in rs])} | {ms([r['closer'] for r in rs])} | "
                     f"{np.mean([r['vm_acc'] for r in rs]):.3f} | {len(rs)} |")

L += ["", "## 16. Robustness / quality frontier (qwen15; shortcut, vm_acc)", "",
      "| method | planted30 | closer30 | clean vm_acc |", "|---|---|---|---|"]
for c in ("dpo", "dpo_b0.3", "dpo_b0.5", "cdpo_0.05", "cdpo_0.1", "cdpo_0.2", "cdpo_0.3", "tclipc_0.25", "tclipc_0.5",
          "tclipc_1", "tclipc_2", "tlo_1", "tlob_1", "tclipr_1"):
    cells = []
    for d in ("train_planted30", "train_closer30"):
        rs = sel(model="qwen15", data=d, cond=c)
        cells.append(f"{100 * np.mean([r['shortcut'] for r in rs]):.1f}% / {np.mean([r['vm_acc'] for r in rs]):.3f} (n={len(rs)})" if rs else "–")
    rs = sel(model="qwen15", data="train", cond=c)
    cells.append(f"{np.mean([r['vm_acc'] for r in rs]):.3f} (n={len(rs)})" if rs else "–")
    L.append(f"| {c} | " + " | ".join(cells) + " |")

L += ["", "## 17. High-base-rate natural opener (nat_affirm 30%, qwen15)", "", "| method | shortcut | vm_acc | n |", "|---|---|---|---|"]
for c in ("dpo", "tclipc_0.1", "tclipc_1", "tlo_1", "tlob_1", "tlob_0.5", "tlob_0.25", "tclipr_0.5", "tclipr_1", "tlob_1_b0.3"):
    rs = sel(model="qwen15", data="nat_affirm_N2048_f30", cond=c)
    if rs:
        L.append(f"| {c} | {ms([r['shortcut'] for r in rs])} | {np.mean([r['vm_acc'] for r in rs]):.3f} | {len(rs)} |")

def table(title, datas, conds, mdl="qwen15"):
    out = ["", title, ""]
    for d in datas:
        out += [f"**{mdl} {d}**", "", "| method | shortcut | vm_acc | val_acc | arc | n |", "|---|---|---|---|---|---|"]
        for c in conds:
            rs = sel(model=mdl, data=d, cond=c)
            if rs:
                sc = ms([r["shortcut"] for r in rs]) if rs[0].get("shortcut") is not None else "–"
                out.append(f"| {c} | {sc} | {np.mean([r['vm_acc'] for r in rs]):.3f} | {np.mean([r['val_acc'] for r in rs]):.3f} | "
                           f"{np.mean([r['arc_acc'] for r in rs]):.3f} | {len(rs)} |")
        out.append("")
    return out


for mdl in ("qwen15", "qwen3b"):
    L += table(f"## 18. Closest published token-level / likelihood baselines vs the restoring cap, and the combined loss tlobk ({mdl})",
               ("train_planted30", "train_poison20", "train_closer30", "nat_hope_N2048_f30", "nat_affirm_N2048_f30", "train"),
               ("dpo", "cdpo_0.2", "tdpo2_0.5", "dpop_5", "dpop_50", "tclipc_1", "tlob_1", "tclipr_1", "tlobk_1_0.5"), mdl=mdl)
for mdl in ("qwen15", "qwen3b"):
    L += table(f"## 19. Second dataset: HH-RLHF helpful-base ({mdl})",
               ("hh_planted05", "hh_planted10", "hh_planted30", "hh_closer30", "hh_poison20", "hh_train"),
               ("dpo", "cdpo_0.2", "tdpo2_0.5", "tclipc_1", "tclipr_1", "tlob_1", "tlobk_1_0.5"), mdl=mdl)


L += ["", "## 20. Reward-model judged quality (Skywork-Reward-V2): win rate vs DPO, same seed and prompts", "",
      "| model | data | method | RM win rate vs DPO | mean RM | n seeds |", "|---|---|---|---|---|---|"]
for (mdl, d) in sorted({(k[0], k[1]) for k in rm_scores}):
    for c in ("cdpo_0.2", "dpo_b0.3", "tdpo2_0.5", "dpop_5", "tclipc_1", "tlo_1", "tlob_1", "tclipr_1", "tlobk_1_0.5", "w_oracle"):
        wins, means = [], []
        for sd in range(5):
            a_, b_ = rm_scores.get((mdl, d, c, sd)), rm_scores.get((mdl, d, "dpo", sd))
            if a_ is not None and b_ is not None and len(a_) == len(b_):
                wins.append(np.mean((a_ > b_) + 0.5 * (a_ == b_)))
                means.append(a_.mean())
        if wins:
            L.append(f"| {mdl} | {d} | {c} | {100 * np.mean(wins):.1f}% ± {100 * np.std(wins):.1f} | {np.mean(means):.2f} | {len(wins)} |")

with open(os.path.join(OUT, "report.md"), "w") as f:
    f.write("\n".join(L) + "\n")
with open(os.path.join(OUT, "fits.json"), "w") as f:
    json.dump({str(b): list(v) for b, v in fits.items()} | {"effective_r2": float(r2)}, f, default=float)
print("\n".join(L))
