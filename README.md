# How Much Bias Can Preference Optimization Tolerate?

Code for training and evaluating DPO and its variants on preference data where a fraction of the chosen responses carry a spurious marker (an opening "Great question!", a closing "I hope this helps!", or a rare word), and for measuring how often the trained policy reproduces the marker.

The repository covers:

- building the contaminated datasets from UltraFeedback and HH-RLHF,
- LoRA training with DPO, IPO, cDPO, robust DPO, SimPO, DPOP, TDPO and the token-level caps studied in the paper,
- data reweighting baselines (early-margin, gradient similarity, the planner, spectral filtering, oracle removal),
- evaluation (preference accuracy, length-matched accuracy, marker rates in sampled generations, sequence KL, ARC, reward model scores),
- the analysis that fits adoption thresholds and the joint law in β and dataset size.

## Layout

```
prefshort/
  data.py            dataset loading, pools and natural-feature subsets
  features.py        text features and marker detectors
  policy.py          model wrapper: LoRA policy, reference log-probs, KL
  objectives.py      objective names -> loss configuration
  train.py           training loop
  evaluate.py        evaluation of saved adapters
  reward_model.py    reward model scoring of saved generations
  reweighting/
    planner.py       weight planner and tempered softmax
    gradients.py     sketched gradients, planner and gradient-similarity weights
    early_margin.py  probe run and early-margin weights
    spectral.py      top singular direction filter
    surgery.py       shortcut gradient direction for projection
    oracle.py        oracle and partial-oracle weights
data/
  prepare_ultrafeedback.py
  prepare_hh.py
experiments/
  run.py             runs one job line: dependencies, training, evaluation
  grids/             job lists for every experiment in the paper
  slurm/             array job template
analysis/
  collect.py         reads run directories into one table
  report.py          all tables
  scaling.py         joint fit of f50 in β and N
  lambda_fit.py      exposure exponent λ: grid scan and bootstrap over runs
  robustness.py      λ under other link functions, held-out exposures
  holdout.py         leave-one-pool-size-out validation
  predict.py         preregistered predictions from the joint law
  figures.py
  paper_figures.py   figures as laid out in the paper
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Models are Qwen2.5-0.5B/1.5B/3B-Instruct from the Hugging Face hub. Training a 1.5B adapter for 240 steps takes about 20 minutes on one A100.

## Data

Download into `data/raw/`:

- UltraFeedback binarized: `train_prefs-00000-of-00001.parquet` and `test_prefs-00000-of-00001.parquet`
- HH-RLHF, helpful-base subset: `train.jsonl.gz` and `test.jsonl.gz`
- ARC test splits as `arc_easy_test.parquet` and `arc_challenge_test.parquet` (copy these into `data/processed/`)

Then

```bash
python data/prepare_ultrafeedback.py --raw data/raw/ultrafeedback
python data/prepare_hh.py --raw data/raw/hh
```

The token counts used for length matching come from the SmolLM2 tokenizer at a pinned revision. Files built with transformers 5.x match ours byte for byte; 4.x tokenizes a small number of examples differently.

## Training and evaluation

Single run:

```bash
python -m prefshort.train qwen15 tlob_1 0 --data train_planted30
python -m prefshort.evaluate qwen15 train_planted30/tlob_1_s0 --steps 240
```

The objective string selects the loss. Examples:

| name | objective |
|---|---|
| `dpo` | DPO |
| `ipo_0.1`, `cdpo_0.2`, `robdpo_0.1`, `simpo_2.0_1.0`, `dpop_50` | baselines |
| `tdpo2_0.5` | TDPO2 with α = 0.5 |
| `tclipc_1`, `tlo_1` | hard caps on the per-token gain |
| `tlob_1`, `tclipr_1` | restoring caps |
| `tlobk_1_0.5` | restoring cap with the TDPO2 sequence KL term |
| `w_emr`, `w_pdcdyn`, `w_spec25`, `w_oracle` | training on reweighted data |
| `w_spec25+tclipc_1` | reweighting combined with a cap |

`experiments/run.py` builds whatever a run needs (weights, probe runs, reference caches), trains, and evaluates:

```bash
python experiments/run.py qwen15 dpo,tlob_1 train_planted30 0
python experiments/run.py qwen15 dpo pool_N4096_f5 1 --beta 0.05
python experiments/run.py --grid experiments/grids/thresholds.txt:12
```

Outputs go to `$PREFSHORT_WORK` (default `work/`).

## Reproducing the paper

Each file in `experiments/grids/` is one experiment; each line is one job. Run `base.txt` first. On Slurm:

```bash
cp experiments/slurm/env.example.sh experiments/slurm/env.sh
experiments/slurm/submit.sh experiments/grids/base.txt
experiments/slurm/submit.sh experiments/grids/thresholds.txt
```

| grid | section |
|---|---|
| `thresholds.txt` | dose curves across β, longer training |
| `pools.txt` | fraction vs count, joint law in β and N |
| `model_size.txt` | 0.5B and 3B |
| `natural.txt` | naturally occurring markers |
| `masking.txt` | two markers, same or disjoint pairs |
| `token_caps.txt` | token-level caps |
| `baselines.txt` | sequence-level baselines, TDPO2, combined loss |
| `pools_objectives.txt` | objectives on the pools |
| `reweighting.txt` | reweighting methods |
| `tracking.txt` | per-step marker log-prob traces |
| `hh_rlhf.txt` | HH-RLHF |
| `thresholds_extra.txt` | extra pool fractions for the per-exposure thresholds |
| `alpha.txt` | restoring strength other than 2 (not reported in the paper) |
| `exposure.txt` | several epochs over a small pool (not reported in the paper) |
| `fresh.txt` | fresh pools for the preregistered predictions (not reported in the paper) |
| `mechanism.txt` | gradient diagnostics; each line runs `python -m prefshort.mechanism <line>` (not reported in the paper) |

## Paper tables and figures

Defaults behind every run unless a grid line says otherwise: Qwen2.5-{0.5B,1.5B,3B}-Instruct, LoRA rank 16 (α = 32), AdamW at 2e-4 with 10 warmup steps, β = 0.1, 2,048 UltraFeedback pairs, 240 steps of 8 pairs; pools of N pairs run one epoch (N / 8 steps). Evaluation samples 160 held-out prompts (T = 0.7, top-p 0.95, at most 400 new tokens) and scores the 276 length- and format-matched held-out pairs.

| paper | runs (grid) | script |
|---|---|---|
| Fig. 1 left, Tables 3 and 4 (β ∈ {0.05, 0.1, 0.2, 0.3}; 2.5 to 30% marked; 5 seeds at β = 0.1, 3 otherwise) | `thresholds.txt` | `report.py`, `paper_figures.py` |
| Fig. 1 right, Fig. 3, Tables 2, 5 and 6 (pools of 1,024 to 16,384 pairs; 2.5, 5, 10, 20% marked; 3 seeds) | `pools.txt`, `thresholds_extra.txt` | `lambda_fit.py`, `robustness.py`, `holdout.py`, `figures.py` |
| Table 7 (0.5B and 3B, 5 to 30% marked, 5 seeds) | `model_size.txt` | `report.py` |
| Table 1 (1.5B: DPO, DPO β = 0.3, cDPO ε = 0.2, TDPO2, both hard caps, restoring) and the failure counts over 3 sizes × 2 markers × 5 seeds | `thresholds.txt`, `baselines.txt`, `token_caps.txt`, `model_size.txt` | `report.py` |
| Table 8 (DPO and restoring by size) | `model_size.txt`, `token_caps.txt` | `report.py` |
| Table 9 (natural markers at 30%) | `natural.txt`, `baselines.txt`, `token_caps.txt` | `report.py` |
| Table 10 (restoring threshold c ∈ {0.5, 1, 2}) | `token_caps.txt` | `report.py` |
| Fig. 2 (restoring across marked fractions and sizes) | `thresholds.txt`, `token_caps.txt`, `pools_objectives.txt` | `paper_figures.py` |
| Fig. 4 (reweighting: gradient similarity, early margin, random removal, planner) | `reweighting.txt` | `report.py`, `paper_figures.py` |
| Fig. 5 (marker log-prob gain, 0.5B, 30% marked) | `tracking.txt` | `paper_figures.py` |
| HH-RLHF results | `hh_rlhf.txt` | `report.py` |

Reward model scores:

```bash
python -m prefshort.reward_model qwen15 --data 'nat_*'
```

Analysis:

```bash
cd analysis
python report.py --runs $PREFSHORT_WORK
python scaling.py
python lambda_fit.py
python robustness.py
python holdout.py
python figures.py
python paper_figures.py
```

## Citation

```
@misc{prefshort2026,
  title  = {How Much Bias Can Preference Optimization Tolerate?},
  author = {Patel, Dhruv},
  year   = {2026}
}
```
