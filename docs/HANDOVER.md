# Handover — 17 Dec 2026, final state

This file is the status snapshot of the repository after the submission. See [README.md](../README.md) for the overview, [experiments/ilsb_max_opt/README.md](../experiments/ilsb_max_opt/README.md) for how the submission was built, [experiments/EXPERIMENTS.md](../experiments/EXPERIMENTS.md) for the experiment rounds behind the Exodia engine, and [IDEAS.md](IDEAS.md) for what is left to try.

## Current State

- **`main` is the only branch.** All work branches were merged or archived on 17 Dec; unmerged ones are kept as tags `archive/claude/*`, and the first full Exodia run's bond files under the ref `refs/archive/exodia-full-run` (see [results/exodia_full_run/README.md](../results/exodia_full_run/README.md)). **24/24 tests pass** (`py -3.13 -E -m pytest -q`).
- **Final submission: Exodia-Max.** 150 movies, 56,212,606 bond positions, `pipeline/validate.py`: `valid: true`, 0 errors, 0 warnings. Built on the ILSB server by `experiments/ilsb_max_opt/build_exodia_max.py` on top of the full Exodia run; the full folder is on the server (path in the ILSB README), and its `params_data.csv`, `params_test.csv` and `test_regimes_diagnostic.csv` are mirrored in `experiments/ilsb_max_opt/submission_summary/`.
- **Presentation:** [presentation/index.html](../presentation/index.html), one self-contained interactive page, rebuilt by `py -3.13 -E -m presentation.build`. The static figures in `figures/` and the per-movie learning pages from `viz/learning_player.py` (written to `viz/out/`, gitignored) are supporting material.
- **Engines:**

  | | `src/` engine (Timur) | Exodia engine (`pipeline/`, Gregor's solver) |
  |---|---|---|
  | Method | gap-aware EM + L-BFGS polish, per-track diffusion scale, destination-indexed emission | fused edge-emission CT-HMM with per-track mobility and rate heterogeneity, left-truncation correction, in-likelihood depletion, per-phage `kdig` prior, adaptive-quadrature Bayes decode |
  | Runner | `src.run_all` (+ `src.regime`, `src.kdig`) | `pipeline.run --mode full --engine exodia` (one command) |
  | 150-movie state | partial (31/75 `data/`, 26/75 `test/` in `runs/v2/fits/`); not used for the submission | complete: full run on 16 Dec (1,646 s on 58 workers), then Exodia-Max |
  | Role | cross-check, learning-step traces for the presentation | submission |

- `src/`: `contracts.py`, `io.py`, `features.py`, `hmm.py`, `fit.py`, `regime.py`, `kdig.py`, `submit.py`, `scoring.py`, `run_fallback.py`, `run_all.py` (`simulate.py`, `refine.py`, `npe.py`, `net.py` are de-scoped stubs).
- `pipeline/`: `data.py`, `hmm.py`, `fit.py`, `kdig.py`, `truncation.py`, `regime.py`, `baseline.py`, `validate.py`, `sim_test.py`, `diagnostics.py`, `exodia.py`, `run.py`.

## How to run anything

- **Use `py -3.13 -E` locally.** Verified environment: `numba`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `matplotlib`, `pytest`, `cma`, and `torch 2.11.0+cu126` on a 22-core laptop. (`python 3.12` lacks `pyarrow`/`numba`; `-I` strips user site-packages.)
- **The Exodia engine needs `scikit-learn`** (imported by the experiment modules it uses). `PHAGE_PUBLIC_DIR` points both engines at the dataset.
- **Rebuilding the presentation** needs two gitignored caches: the `src` learning traces (`py -3.13 -E -m viz.learning_player`, 3–15 min per movie, cached in `viz/out/cache/`) and the Exodia posteriors of the three bond movies (`py -3.13 -E -m experiments.engine_blend`, cached in `runs/quick_exp/blend/`).
- **Read-only rule:** do not edit `scratch/`, the golden tests (`tests/test_golden.py`, `tests/test_pipeline_golden.py`), or `public/score.py`.

## Golden Sanity Numbers vs. Achieved Pipeline Benchmarks

### Ground-truth golden numbers (`tests/test_golden.py`, all 7 passing)

| Metric | Golden value |
|---|---|
| Fixed-scale oracle-parameter HMM `share_exact` (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.468 / 0.500 / 0.544 |
| 31-frame rolling-MAP baseline (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.413 / 0.442 / 0.488 |
| `kon·c` depletion ratio from *true* bonds (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.831 / 0.903 / 0.999 |
| `D_anchor` mean `|log10 err|`, naive → `D_body`-corrected boundary CVE | 0.134 → 0.065 |
| `share_cens` for `C04` / `C09` / `C12` | 0.641 / 0.203 / 0.783 |

### `src/` engine (official `score.py` and 75-movie LOMO)

| Component / Metric | EM (40 iter) | EM + L-BFGS polish |
|---|---:|---:|
| `examples_bonds` `share_exact` (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.491 / 0.584 / 0.575 | **0.5067 / 0.5830 / 0.5789** |
| `examples_bonds` position-weighted `share_exact` | 0.5517 | **0.5577** |
| `examples_kinetics` `kon` mean `\|log10 err\|` | 0.0734 | **0.0284** |
| `examples_kinetics` `kloss` mean `\|log10 err\|` | 0.0509 | **0.0305** |
| `examples_kinetics` `D_anchor` mean `\|log10 err\|` | 0.0147 | **0.0201** |
| `examples_kinetics` `kdig` / `koff` mean `\|log10 err\|` (`src.kdig`) | — | **0.0365 / 0.0811** (3/3 zero-call; 4-param mean **~0.042**) |
| `data/` LOMO-CV regime ID (`src.regime`, 75 movies) | — | **96.0%** cond · **100%** phage · **98.7%** $N$ · **100%** `C12` |

### Engine comparison on the example movies (official `score.py`)

| Metric | `src/` | `pipeline` v1 | Exodia | **Exodia-Max (submitted)** |
|---|---:|---:|---:|---:|
| `examples_bonds` `share_exact` | 0.5577 | 0.5583 | 0.5668 | **0.56693** |
| `examples_bonds` MAE | — | 0.4731 | 0.4615 | **0.46148** |
| `kon` mean `\|log10 err\|` | 0.0284 | 0.0267 | **0.0047** | **0.0047** |
| `koff` mean `\|log10 err\|` | 0.0811 | 0.1130 | **0.0115** | **0.0115** |
| `kdig` mean `\|log10 err\|` | 0.0365 | 0.1447 | **0.0059** | **0.0059** |
| `D_anchor` mean `\|log10 err\|` | **0.0201** | 0.0213 | 0.0219 | 0.0219 |
| 4-parameter mean | ~0.042 | 0.0764 | **0.0110** | **0.0110** |
| Regime ID, LOMO on `data/` | 96.0% | 96.0% | 96.0% | **97.3%** |

Exodia calls both `kdig = 0` movies (`BWPU3Z`, `FZKVZK`) inactive from their own depletion signal. Its per-movie fits: `SAUJ7P` `kon 0.01722 / koff 0.00943 / kdig 0.01103`, `FZKVZK` `0.00643 / 0.00384 / 0`, `X6BIQ3` `0.00818 / 0.00298 / 0.00794`. Exodia-Max's kinetics changes touch none of the three kinetics examples, so its kinetics scores equal Exodia's. The `pipeline` v1 column predates the truncation and phage-prior changes merged in `f692614`.

**Caveat on `koff` / `kdig`:** the Exodia columns use a per-phage prior spread of `sd = 0.12`, picked with these three kinetics movies in view. With the spread pooled from `data/` (`--prior-sd 0`) `main-v2` reported `koff 0.061`, `kdig 0.024`, 4-parameter mean `0.028`.

> **Leak-guard note:** with the physical per-track diffusion scale ($\tau = 0.14$), oracle parameters reach `0.583` on `BWPU3Z`; a `share_exact` above **~0.60** on the examples would point to a leak.

## What Exodia-Max changed relative to the full Exodia run

Details and numbers in [experiments/ilsb_max_opt/README.md](../experiments/ilsb_max_opt/README.md).

1. **Bonds:** finer 9×3×3 second-pass quadrature and calibrated Bayes decoding (`lam = 1.5`, `T = 1.0`). Better on both held-out synthetic movies and the real examples (`0.56681 / 0.46154 → 0.56693 / 0.46148`); 629,482 positions (1.12%) changed.
2. **Regime identification:** hybrid HMM / physics tie-break with soft optimal-transport assignment, 97.3% (73/75) LOMO. Test movies per condition: 5 in 13 of 15 conditions (C06 6, C09 4), up from 10 of 15. `276F6K` moved from C04 to C12, `D3AN1V` and `JBIFLD` from C09 to C05.
3. **Cut-or-not consistency:** within each condition, a majority vote plus a Stouffer-combined depletion z-score overrides single-movie calls that disagree with their condition. Six movies changed: `data/` `88MJZE` (C12, set to no cutting), `H96AER` and `ZXGGYM` (C04, set to cutting); `test/` `IK2GWQ` (C12, no cutting), `PK0NP6` (C04) and `D3AN1V` (C05, both set to cutting). This resolves the three open points listed in `results/exodia_full_run/README.md`.

## Settled Findings (Do Not Re-Litigate)

1. **Landing-rate decay does not identify `kdig`.** The `kdig = 0` movie (`FZKVZK`) shows the steepest decay because long-dwelling particles deplete bulk solution and accumulate on the surface (`PROJECT_PLAN.md` §1.B).
2. **Sub-frame emission handling is worth `+0.001`.** Exact Fourier/Feynman–Kac kernel (`scratch/fourier_kernel.py`) verified and dropped from the critical path (§1.I).
3. **Parameters vary per movie, not per condition.** `D_anchor` spans 1.6–2.1× within every condition tested; fit per movie (§1.E).
4. **The bond-labeled movies' rates are unknown.** `BWPU3Z` does not inherit `FZKVZK`'s `kdig = 0`.
5. **2D Brinkman FEM is dropped.** Dipolar trace cancellation + empirical $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ settle the hydrodynamics analytically ([LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) §2); the NGSolve Brinkman check agrees to 0.27%.
6. **Blink gaps (`dframe >= 2`) must be scaled.** 50–95% of tracks have $\ge 1$ missing frame; both engines scale the transition matrix and the emission variance by the gap.
7. **Per-track random diffusion scale is core.** Ground truth shows $\sigma_{\ln D} \approx 0.135$; omitting it shifts inferred bonds down by ~1. `D_anchor` init must exclude right-censored track ends.
8. **EM stops short on the `D_anchor`/valency ridge; L-BFGS polish fixes it** (single global optimum confirmed by CMA-ES, and for Exodia by dual annealing, M24).
9. **`kdig` from the `src/` engine:** depletion tested inside the HMM likelihood detects strong cutting but lower-flux movies fall below single-movie SNR, so `src/` calls `kdig = 0` via the regime (`C12`) and uses a fixed `0.64 / 0.36` split otherwise. Exodia instead decides per movie from its own depletion signal with a per-phage prior.
10. **The tracker drops every track shorter than 5 frames, in all 156 movies.** Both `pipeline` engines maximise the left-truncated likelihood (`pipeline/truncation.py`) with `L_min = 5`.
11. **`dt = 0.2 s` (C10) movies are fitted on a 1 s strided copy, with the truncation term at the original frame interval.** A true 1 s refit agrees within 0.5% (17 Dec). Use `pipeline/exodia.py`, not `experiments/wild_bayes_ceiling_exodia.run_exodia_movie`, which drops the correction on strided copies.
12. **Forensic negatives** (`experiments/EXPERIMENTS.md` Part V): no shutter motion blur on C10 (blur coefficient −0.0003 ± 0.0019 vs 1/6), no spatial LPS structure, no trail effect, frame dropout i.i.d. at 0–5% per movie, edge-midpoint emission indexing.
13. **Tested on 17 Dec, no gain** ([IDEAS.md](IDEAS.md)): blending `src/` and Exodia posteriors; anchor wobble as the cause of the 5 s rate shift.
14. **Neural decoders do not beat the physics on real movies.** They gain on simulated movies (+0.3–0.5 pp) but score 0.5618–0.5635 on the real examples, below Exodia (ILSB sweep M13–M17, M22).

## Open Questions

- **The 5 s rate shift.** Thinned to 5 s, two real C10 movies give 5–14% higher `kon` and `kloss`; simulated movies do not (within 3%, with or without anchor wobble). The 5 `test/` movies recorded at `dt = 5 s` (C11) carry an unknown bias of this kind. Candidates not yet tested: rate heterogeneity of another shape than the model's log-normal, bond kinetics that change with time since landing, and mobility that varies within a track.
- **No labelled example for N = 18 or `dt = 0.2 s`** (15 of 75 test movies). `experiments/v2_stress_n18_c10.py` builds synthetic twins for both; its results were never committed.
- **Prior spread for the `koff` / `kdig` split:** `sd = 0.12` was chosen on the three kinetics examples; a test on simulated movies with true `kdig` would settle it.
- **`D_anchor`** is the one metric where `src/` is ahead (0.0201 vs 0.0219); `experiments/v2_danchor_audit.py` has no committed results.
- **Framing:** whether Agarwal et al. (bioRxiv Sept 2026, doi `10.64898/2026.09.03.749308`) fit a cleavage rate or only simulate one decides how strongly to claim a first cleavage-rate fit from single-particle tracking.
