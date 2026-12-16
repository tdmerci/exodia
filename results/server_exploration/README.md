# Synthetic-data exploration on the ILSB server

Runs made on 16 Dec 2026 on the ILSB student cluster (`karen`, `plankton`, 11 `felab` nodes, three
RTX 4090s). Code: `experiments/dl_synth/`, plan: `experiments/dl_synth/PLAN.md`.

This is exploration, separate from the submission. Everything here is measured on simulated movies
from `pipeline/sim_test.py`, so it shows how methods behave under our own model of the data.

**State when pushed (about 19:35):** the physics runs, the decision-rule search, the decoding search
and all 136 GP runs were finished. The CNN, Transformer and RL training runs were still going
(about 2 of 3 hours), so their checkpoints and logs are intermediate and `result.json` files are
missing. Four more training runs were queued.

## Data that was generated (not in the repository)

28,000 synthetic movies, 165 GB, with true bond counts and true rates. Each movie is adapted from
one of the 150 real movies (setup kept, fitted rates and nuisance values jittered).
`synthetic_index/` holds the per-movie truth and settings for every set, and `templates.csv` the
150 real-movie templates, so the data can be regenerated exactly with
`experiments/dl_synth/generate.py` (same seeds, see `jobs/gen_all.sbatch`).

| Set | Movies | What it is |
|---|---:|---|
| `D1_adapted` | 20,000 | main set, adapted from the 150 real movies, 30% non-cutting |
| `D2_wide` | 5,000 | rates and setup drawn from wide ranges, not tied to templates |
| `D3_stress_*` | 6 × 300 | fast frames, N = 18, no cutting, barely detectable cutting, few tracks, high noise |
| `D4_mismatch_*` | 4 × 300 | simulator deliberately changed: per-phage rate spread 0.40 or 0, mobility spread 0.28, 4× gaps |

## 1. Physics pipeline (1D CT-HMM + kdig step) on all sets: `physics/`

One row per movie with fitted values, the cut-or-not statistics and scores next to the truth.
Bonds are position-weighted; rate errors are mean |log10| errors with the score floor.

| Set | Movies | HMM bonds exact | Rolling bonds exact | `kon` | `kloss` | `koff` | `kdig` | `D_anchor` | Non-cutting called cutting | Cutting called non-cutting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D1_adapted | 19,688 | 0.571 | 0.443 | 0.031 | 0.043 | 0.204 | 0.449 | 0.009 | 59% | 9% |
| D2_wide | 4,802 | 0.539 | 0.365 | 0.051 | 0.063 | 0.231 | 0.318 | 0.015 | 44% | 6% |
| D3_stress_fast | 273 | 0.675 | 0.477 | 0.034 | 0.037 | 0.195 | 0.416 | 0.016 | 56% | 8% |
| D3_stress_n18 | 289 | 0.294 | 0.217 | 0.052 | 0.057 | 0.197 | 0.187 | 0.021 | 21% | 3% |
| D3_stress_inactive | 297 | 0.544 | 0.419 | 0.033 | 0.065 | 0.218 | 0.885 | 0.011 | 56% | – |
| D3_stress_weak | 298 | 0.553 | 0.423 | 0.031 | 0.047 | 0.274 | 0.793 | 0.010 | – | 36% |
| D3_stress_fewtracks | 300 | 0.556 | 0.399 | 0.056 | 0.072 | 0.260 | 0.597 | 0.018 | 98% | 0.5% |
| D3_stress_highnoise | 299 | 0.552 | 0.419 | 0.033 | 0.043 | 0.182 | 0.390 | 0.009 | 46% | 8% |
| D4_mismatch_het_hi | 296 | 0.542 | 0.447 | 0.072 | 0.111 | 0.229 | 0.519 | 0.017 | 59% | 15% |
| D4_mismatch_het_none | 297 | 0.594 | 0.447 | 0.022 | 0.021 | 0.182 | 0.416 | 0.007 | 60% | 5% |
| D4_mismatch_mob_hi | 297 | 0.546 | 0.358 | 0.093 | 0.079 | 0.231 | 0.455 | 0.025 | 62% | 7% |
| D4_mismatch_gaps_hi | 297 | 0.571 | 0.445 | 0.029 | 0.041 | 0.198 | 0.440 | 0.009 | 55% | 9% |

Main finding: the 1D pipeline's cut-or-not gate calls most non-cutting movies "cutting". This is
the 1D (`pipeline/kdig.py`) gate, not Exodia's.

The per-position HMM outputs (expected bond count, 27 GB) stayed on the server.

## 2. Search heuristics: `heuristics/`

Trained on the train split, selected on val, reported on test (split by movie index). Code:
`experiments/dl_synth/heuristics.py`.

**Cut-or-not rule** (`heuristics/rule/`). Objective: the official error for `kdig` + `koff`, with
the share of non-cutting movies re-weighted to 0.067 (about 5 of 75, as in the real data) or 0.30.
Test results at prior 0.067:

| Rule | `kdig` + `koff` error |
|---|---:|
| Current pipeline rule | 0.490 |
| Genetic algorithm (best of 3 seeds) | 0.378 |
| Differential evolution | 0.390 |
| CMA-ES | 0.391 |
| Logistic regression baseline | 0.392 |
| GP formula (best of 136 runs, `heuristics/gp/`) | 0.399 |
| Random search | 0.417 |

The best rule also beats the pipeline on 9 of 11 out-of-distribution sets. It is worse on
`D3_stress_inactive` (1.35 against 1.10), because with few real non-cutting movies it leans to
"cutting"; using it for real would need an override for C12-type movies.

Best GP formula at prior 0.067, chosen on val (size 19, test 0.399); the movie is called "cutting" when this is positive:
`max(-log_kloss, asinh_log_bf + 1.56) + asinh_z + sqrt(min(-0.617, log_dt) - log_exposure) - log_power - log_exposure`
(`sqrt` is taken of the absolute value). Many other GP runs found different formulas of similar quality, all
built from the depletion z-score, the Bayes factor and the statistical power.

**Bond decoding thresholds** (`heuristics/decode/`). Thresholds that turn the HMM's expected bond
count into an integer, on 540 million test positions:

| Rule | Exact | MAE |
|---|---:|---:|
| Round the expected value (current) | 0.5736 | 0.4775 |
| Most probable count | 0.5752 | – |
| GA / CMA-ES thresholds | 0.5767 | 0.4748 |
| Exact optimum (dynamic programming) | 0.5767 | 0.4748 |

## 3. Neural networks and reinforcement learning: `training/`

Bond count per frame from one 512-frame track window. Best validation exact so far: CNN 0.506,
Transformer 0.503, RL agent trained from scratch (PPO; reward +1 for an exact estimate minus half
the absolute error) 0.432. The 1D HMM gets about 0.57 on the same kind of data. The networks see no
movie-level information (for example the movie's anchor mobility), which is the likely main limit.

## Not included, and why

| Left out | Size | Reason |
|---|---:|---|
| Synthetic movies | 165 GB | too large for git; regenerable from `synthetic_index/` and the code |
| Per-position HMM outputs | 27 GB | too large |
| Python environment, dataset copy | 6.5 GB | environment is rebuildable; the dataset is the organisers' and gitignored |

Paths inside logs and checkpoints have the server account replaced by `<server-workdir>`.
