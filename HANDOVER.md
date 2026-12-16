# Handover — 16 Dec 2026, late afternoon

This file is the live status snapshot of the repository. See [WORKPLAN.md](WORKPLAN.md) for the 16–17 Dec work packages/gates and [PROJECT_PLAN.md](PROJECT_PLAN.md) for the 15 Dec ground-truth verification experiments (A–I).

## Current State

- **All active pipeline code, experiments, cluster scripts, and figures are implemented and committed** (`main` @ `0542dac`):
  - `src/`: `contracts.py`, `io.py`, `features.py`, `hmm.py`, `fit.py`, `regime.py`, `kdig.py`, `submit.py`, `scoring.py`, `run_fallback.py`, `run_all.py`. (Wave 1/3 modules `simulate.py`, `refine.py`, `npe.py`, `net.py` are intentionally de-scoped stubs; per-track random diffusion scale from `refine.py` was promoted into `src/hmm.py` and `src/fit.py`.)
  - `tests/`: **13/13 passing** (`py -3.13 -E -m pytest -q` — 6 contract/scoring parity tests + 7 read-only golden tests).
  - `experiments/`: `cmaes_check.py`, `em_polish_check.py`, `compare_polish.py` (global-optimum and L-BFGS polish validation).
  - `figures/`: `make_figures.py` + all 5 rendered presentation PNGs (`fig1_bond_ceiling.png` .. `fig5_polish.png`).
  - `hub/`: `setup.sh`, `run.sh`, `README.md` for optional JupyterHub batch runs.
- **Generated artifacts currently on disk under `runs/v2/` (gitignored):**
  - Validated 150-movie Gate-1 floor submission: `runs/v2/submission_fallback/` (`params_data.csv`, `params_test.csv`, 150 `bonds/*.csv`).
  - Regime identification & LOMO report: `runs/v2/regime/` (`lomo_report.json`, `lomo_data.csv`, `regime_test.csv`).
  - Example fits (`examples_bonds` 3/3, `examples_kinetics` 3/3) and `runs/v2/kdig/` calibration/validation outputs.
  - Batch production fits: **3/75 `data/`** and **0/75 `test/`** fits completed locally so far.
- **Presentation & hard freeze:** **17 Dec 10:00**. Remaining work is purely mechanical batch execution of the 75 `data/` + 75 regime-guided `test/` fits, `src.kdig`, final `submission/` assembly, and validation.

## How to run anything

- **Use `py -3.13 -E` locally.** Verified environment: `numba`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, `pytest`, `cma`, and `torch 2.11.0+cu126` (RTX 4050 Laptop GPU) on a 22-core laptop. (`python 3.12` lacks `pyarrow`/`numba`; `-I` strips user site-packages.)
- **Optional JupyterHub:** see [hub/README.md](hub/README.md). Request **`T4 (More vCPUs)`** (CPU-bound workload). Note that `src.regime` reduces `test/` from 270 four-hypothesis fits to **75 single-hypothesis fits**, making full local execution fast as well.
- **Read-only rule (unchanged):** **Do not edit `scratch/`, `tests/`, or `public/score.py`.**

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

## Immediate Next Action (Complete Final Submission)

Run the remaining batch fits (checkpointed/resumable per movie), compute `kdig.csv`, assemble `submission/`, and validate:

```bash
# 1. Finish the 75 data/ fits (resumes past the 3 already on disk)
py -3.13 -E -m src.run_all fit --split data --out runs/v2 --workers 16

# 2. Run the 75 regime-guided test/ fits (uses existing runs/v2/regime/regime_test.csv)
py -3.13 -E -m src.run_all fit --split test --out runs/v2 --workers 16 \
    --regime-csv runs/v2/regime/regime_test.csv

# 3. Compute kdig/koff split + condition-pooled likelihood depletion diagnostics
py -3.13 -E -m src.kdig --out runs/v2 --regime-csv runs/v2/regime/regime_test.csv --workers 8

# 4. Assemble final submission/ and validate all 150 movies against templates + parquets
py -3.13 -E -m src.run_all assemble --out runs/v2 --submission submission \
    --regime-csv runs/v2/regime/regime_test.csv --kdig-csv runs/v2/kdig/kdig.csv
py -3.13 -E -m src.scoring validate submission
```

## Remaining Open Check (Presentation Framing Only)

- Does Agarwal et al. (bioRxiv Sept 2026, doi `10.64898/2026.09.03.749308`) *fit* a cleavage rate or only simulate one? Decides how strongly to frame the "first cleavage-rate fit from SPT" claim in the slides.
