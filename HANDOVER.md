# Handover — 16 Dec 2026, evening

This file is the live status snapshot of the repository. See [WORKPLAN.md](WORKPLAN.md) for the 16–17 Dec work packages/gates, [PROJECT_PLAN.md](PROJECT_PLAN.md) for the 15 Dec ground-truth verification experiments (A–I), and [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) for the three experiment rounds behind the `pipeline/` engines.

## Current State

- **Branch `combine/main-v2`** (pushed, not merged into `main`) = `main` + `origin/main-v2` + the Exodia engine wired into the production runner. **24/24 tests pass** (`py -3.13 -E -m pytest -q`).
- **There is no final `submission/` yet.** Two engines can produce one; neither has finished the 150 movies:

  | | `src/` engine (Timur) | Exodia engine (`pipeline/`, Gregor's solver) |
  |---|---|---|
  | Method | gap-aware EM + L-BFGS polish, per-track diffusion scale | fused edge-emission CT-HMM with per-track mobility and rate heterogeneity, left-truncation correction, per-phage `kdig` prior, adaptive-quadrature decode |
  | Runner | `src.run_all` (+ `src.regime`, `src.kdig`) | `pipeline.run --mode full --engine exodia` (one command) |
  | 150-movie state | **31/75 `data/`, 26/75 `test/`** fits on disk in `runs/v2/fits/`; the batch run is **not running** (see below) | **not started**; scored on the 6 example movies only |
  | Cost per standard movie (N=6, `dt = 1 s`, ~350k rows) | 500–4000 s in `runs/v2/fit_*2.log` | ~300 s fit + ~17 s decode (6 movies in parallel) |

- **The `src.run_all` batch stopped.** `runs/v2/fit_data3.err` and `fit_test3.err` (16 Dec 17:28) show the worker processes dying at spawn with `PermissionError: [WinError 5] Access is denied`; no Python process was left running. The run is resumable: rerun the commands under "Path B" below.
- **Other artifacts under `runs/v2/` (gitignored):** validated 150-movie Gate-1 floor submission (`submission_fallback/`), regime predictions and LOMO report (`regime/`), example fits and `kdig/` calibration outputs.
- `src/`: `contracts.py`, `io.py`, `features.py`, `hmm.py`, `fit.py`, `regime.py`, `kdig.py`, `submit.py`, `scoring.py`, `run_fallback.py`, `run_all.py` (`simulate.py`, `refine.py`, `npe.py`, `net.py` are de-scoped stubs).
- `pipeline/`: `data.py`, `hmm.py`, `fit.py`, `kdig.py`, `truncation.py`, `regime.py`, `baseline.py`, `validate.py`, `sim_test.py`, `diagnostics.py`, `exodia.py`, `run.py`.
- **Presentation & hard freeze:** **17 Dec 10:00**.

## How to run anything

- **Use `py -3.13 -E` locally.** Verified environment: `numba`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, `pytest`, `cma`, and `torch 2.11.0+cu126` (RTX 4050 Laptop GPU) on a 22-core laptop. (`python 3.12` lacks `pyarrow`/`numba`; `-I` strips user site-packages.)
- **Optional JupyterHub:** see [hub/README.md](hub/README.md). Request **`T4 (More vCPUs)`** (CPU-bound workload). Note that `src.regime` reduces `test/` from 270 four-hypothesis fits to **75 single-hypothesis fits**, making full local execution fast as well.
- **The Exodia engine additionally needs `scikit-learn`** (imported by the experiment modules it uses). `PHAGE_PUBLIC_DIR` points both engines at the dataset.
- **Read-only rule (unchanged):** **Do not edit `scratch/`, the golden tests (`tests/test_golden.py`, `tests/test_pipeline_golden.py`), or `public/score.py`.**

## Golden Sanity Numbers vs. Achieved Pipeline Benchmarks

### Ground-truth golden numbers (`tests/test_golden.py`, all 7 passing)

| Metric | Golden value |
|---|---|
| Fixed-scale oracle-parameter HMM `share_exact` (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.468 / 0.500 / 0.544 |
| 31-frame rolling-MAP baseline (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.413 / 0.442 / 0.488 |
| `kon·c` depletion ratio from *true* bonds (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.831 / 0.903 / 0.999 |
| `D_anchor` mean `|log10 err|`, naive → `D_body`-corrected boundary CVE | 0.134 → 0.065 |
| `share_cens` for `C04` / `C09` / `C12` | 0.641 / 0.203 / 0.783 |

### Achieved pipeline performance (official `score.py` & 75-movie LOMO-CV)

| Component / Metric | EM (40 iter) | EM + L-BFGS polish (production) |
|---|---:|---:|
| `examples_bonds` `share_exact` (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.491 / 0.584 / 0.575 | **0.5067 / 0.5830 / 0.5789** |
| `examples_bonds` position-weighted `share_exact` | 0.5517 | **0.5577** |
| `examples_kinetics` `kon` mean `\|log10 err\|` | 0.0734 | **0.0284** |
| `examples_kinetics` `kloss` mean `\|log10 err\|` | 0.0509 | **0.0305** |
| `examples_kinetics` `D_anchor` mean `\|log10 err\|` | 0.0147 | **0.0201** |
| `examples_kinetics` `kdig` / `koff` mean `\|log10 err\|` (`src.kdig`) | — | **0.0365 / 0.0811** (3/3 zero-call; 4-param mean **~0.042**) |
| `data/` LOMO-CV regime ID (`src.regime`, 75 movies) | — | **96.0%** cond · **100%** phage · **98.7%** $N$ · **100%** `C12` |

### Engine comparison on the example movies (official `score.py`)

| Metric | `src/` (EM + polish, from the table above) | `pipeline` v1 (`main-v2` leaderboard) | **Exodia** (run on this branch, 16 Dec evening) |
|---|---:|---:|---:|
| `examples_bonds` `share_exact` | 0.5577 | 0.5583 | **0.5668** |
| `examples_bonds` MAE | — | 0.4731 | **0.4615** |
| `kon` mean `\|log10 err\|` | 0.0284 | 0.0267 | **0.0047** |
| `koff` mean `\|log10 err\|` | 0.0811 | 0.1130 | **0.0115** |
| `kdig` mean `\|log10 err\|` | 0.0365 | 0.1447 | **0.0059** |
| `D_anchor` mean `\|log10 err\|` | **0.0201** | 0.0213 | 0.0219 |
| 4-parameter mean | ~0.042 | 0.0764 | **0.0110** |

Exodia calls both `kdig = 0` movies (`BWPU3Z`, `FZKVZK`) inactive from their own depletion signal. Its per-movie fits: `SAUJ7P` `kon 0.01722 / koff 0.00943 / kdig 0.01103`, `FZKVZK` `0.00643 / 0.00384 / 0`, `X6BIQ3` `0.00818 / 0.00298 / 0.00794`. The `pipeline` v1 column predates the truncation and phage-prior changes merged in `f692614` and has not been re-scored since.

**Caveat on `koff` / `kdig`:** the Exodia column uses a per-phage prior spread of `sd = 0.12`, picked with these three kinetics movies in view. With the spread pooled from `data/` (`--prior-sd 0`) `main-v2` reports `koff 0.061`, `kdig 0.024`, 4-parameter mean `0.028`; that variant has not been re-run on this branch.

> **Leak-guard note:** The fixed-scale oracle ceiling (`0.468–0.544`) lacked per-track diffusion heterogeneity. With the physical random diffusion scale ($\tau = 0.14$), oracle parameters reach `0.583` on `BWPU3Z`; the leak-guard threshold is therefore **`> ~0.60`** (not `0.55`).

## Settled Findings (Do Not Re-Litigate)

1. **Landing-rate decay does not identify `kdig`.** The `kdig = 0` movie (`FZKVZK`) shows the steepest decay because long-dwelling particles deplete bulk solution and accumulate on the surface (`PROJECT_PLAN.md` §1.B).
2. **Sub-frame emission handling is worth `+0.001`.** Exact Fourier/Feynman–Kac kernel (`scratch/fourier_kernel.py`) verified and dropped from the critical path (§1.I).
3. **Parameters vary per movie, not per condition.** `D_anchor` spans 1.6–2.1× within every condition tested; fit per movie (§1.E).
4. **The bond-labeled movies' rates are unknown.** `BWPU3Z` does not inherit `FZKVZK`'s `kdig = 0`.
5. **2D Brinkman FEM is dropped.** Dipolar trace cancellation + empirical $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ settle the hydrodynamics analytically ([LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) §2).
6. **Blink gaps (`dframe >= 2`) must be scaled.** 50–95% of tracks have $\ge 1$ missing frame; `src/hmm.py` scales both `expm(Q * dt * g)` and emission variance `4*D(k)*dt*g + 4*sigma^2`.
7. **Per-track random diffusion scale ($\tau = 0.14$ fixed) + censoring-aware init are core.** Ground truth shows $\sigma_{\ln D} \approx 0.135$; omitting it shifts inferred bonds down by ~1 (`BWPU3Z` `0.307`), while fitting $\tau$ runs away (`0.415`) on heavily censored `C12`. `D_anchor` init must exclude right-censored track ends. Rounded posterior mean (`bonds_mean_round`) beats `bonds_map` by `~+0.01`.
8. **EM stops short on the `D_anchor`/valency ridge; L-BFGS polish fixes it.** CMA-ES (from default and far starts) confirms a single global optimum 5–34 log-lik units above 40-iter EM; `src.fit.polish_mle` reaches it in 73–190 evals (enabled by default in `fit_movie` and `run_all`).
9. **Gate-2 `kdig` outcome:** Post-hoc Poisson count regression on HMM posteriors is attenuated by the constant-`kon` prior (`8PXAOX` `0.90` vs. oracle `0.831`). Testing $k_{\text{on}}(t) = k_{\text{on}}\max(1 - a S(t), 0.05)$ inside the HMM log-likelihood (`src.kdig --method lik`) detects strong depletion (`8PXAOX` $z = 6.54$) and stays null on `C12` (`BWPU3Z` $z = 0.37$, `FZKVZK` $z = -0.22$), but lower-flux active movies fall below single-movie SNR (`SAUJ7P` $z = 0.98$, `X6BIQ3` $z = -0.52$). Production therefore calls `kdig = 0` via condition/regime (`C12`, 100% LOMO accuracy) and sets active `kdig = 0.64 * kloss`, `koff = 0.36 * kloss` (condition-pooled depletion in `kdig_conditions.csv` serves as a diagnostic check).

## Settled on 16 Dec evening (merge of `main-v2`)

10. **The tracker drops every track shorter than 5 frames, in all 156 movies.** Both `pipeline` engines maximise the left-truncated likelihood (`pipeline/truncation.py`). `L_min` is the filter value 5, not the shortest track a movie happens to contain.
11. **`dt = 0.2 s` (C10) movies are fitted on a 1 s strided copy, and the truncation term must still use the original frame interval.** `experiments/wild_bayes_ceiling_exodia.run_exodia_movie` reads `L_min` off the strided copy, gets 1, and silently drops the correction for all of C10; `pipeline/exodia.py` does not. Use the wrapper, not the experiment function, for production.
12. **Both regime classifiers agree on all 75 `test/` movies** (`pipeline.regime` vs `src.regime`: condition, phage and N identical). Both also assign 6 movies each to `C04`, `C06`, `C09`, 3 to `C05` and 4 to `C12` rather than 5 per condition; whether three movies are misassigned or the split is uneven is not known. `PK0NP6` is the weakest call (`C04` 0.86 vs `C12` 0.14).
13. **Forensic negatives from Round 3** (details in `experiments/EXPERIMENTS.md` Part V): no shutter motion blur on C10, no spatial LPS structure, no trail effect, frame dropout i.i.d. at 0–5% per movie, edge-midpoint emission indexing.

## Immediate Next Action (Complete Final Submission)

Pick one path for the submission and keep the other as a fallback. Both are resumable per movie.

**Path A — Exodia engine (better example scores, never run on 150 movies):**

```bash
py -3.13 -E -m pipeline.run --mode full --engine exodia --workers 16 --out-dir submission_exodia
```

Regime ID, fits (cached in `submission_exodia/cache/exodia/`), per-phage prior, decode and validation in one command. Flags: `--tier auto|3d|2d` (`auto` = 3D rate model, 2D for N = 18 and `dt = 0.2 s`), `--prior-sd` (default 0.12; `0` = spread pooled from `data/`), `--relearn-prior` (re-estimate the per-phage fractions from this run's own `data/` fits instead of the frozen Round-2 values; the run prints both either way), `--decode-mode bayes|median|mean|map`, `--limit N` for a smoke run. Changing only the prior or decode rule re-decodes without refitting.

**Path B — `src/` engine (57 of 150 fits already on disk):**

```bash
py -3.13 -E -m src.run_all fit --split data --out runs/v2 --workers 16
py -3.13 -E -m src.run_all fit --split test --out runs/v2 --workers 16 \
    --regime-csv runs/v2/regime/regime_test.csv
py -3.13 -E -m src.kdig --out runs/v2 --regime-csv runs/v2/regime/regime_test.csv --workers 8
py -3.13 -E -m src.run_all assemble --out runs/v2 --submission submission \
    --regime-csv runs/v2/regime/regime_test.csv --kdig-csv runs/v2/kdig/kdig.csv
py -3.13 -E -m src.scoring validate submission
```

## Open Before the Freeze

- **Exodia on N = 18 (`C01`, `C03`) is untimed and unvalidated.** Measured so far: `C09` 277 s fit + 17 s decode, `C10` 236 s + 56 s (2D) or 301 s + 95 s (3D), `C11` 90 s + 5 s. The N = 18 timing run had not finished when this was written. There are no labelled examples for N = 18 or `dt = 0.2 s`; `experiments/v2_stress_n18_c10.py` builds synthetic twins for both but its results were never committed.
- **Prior spread:** decide between `sd = 0.12` and the pooled spread on something other than the three kinetics examples (the synthetic suite in `pipeline/sim_test.py` has true `kdig`).
- **`D_anchor`** is the one metric where `src/` is ahead; `experiments/v2_danchor_audit.py` was written to explain it and has no committed results.
- **Docs elsewhere:** the settled findings 1–9 above describe the `src/` engine; item 9's fixed `0.64 / 0.36` split applies to Path B only.

## Improvement Ideas

Collected in [IDEAS.md](IDEAS.md), grouped by what they would improve (bond decoding, kinetics, the unlabelled N = 18 / C10 regimes, regime identification, safety before the freeze, presentation). None of them is built. The three judged most valuable:

1. **Synthetic-twin check for N = 18 and `dt = 0.2 s`** — run `experiments/v2_stress_n18_c10.py`; it is the only accuracy check available for 15 of the 75 test movies.
2. **`D_anchor` hybrid** — `D_anchor` from the `src/` fit, rates from Exodia.
3. **Top-two-hypothesis fit for borderline regime calls** — starting with `PK0NP6`.

## Remaining Open Check (Presentation Framing Only)

- Does Agarwal et al. (bioRxiv Sept 2026, doi `10.64898/2026.09.03.749308`) *fit* a cleavage rate or only simulate one? Decides how strongly to frame the "first cleavage-rate fit from SPT" claim in the slides.
