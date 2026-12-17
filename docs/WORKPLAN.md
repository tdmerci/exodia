# Work plan — 16 Dec (today) + 17 Dec morning · Timur & Gregor

> [!NOTE]
> **Historical document (17 Dec).** The project is finished: the submission is Exodia-Max and the
> current state is in [README.md](../README.md) and [HANDOVER.md](HANDOVER.md). This plan and its status log record how the work went on 16–17 Dec; the test counts and open items in it are as of then.

Supersedes the wave schedule in PROJECT_PLAN.md §5 (the findings in §1 still stand).
**Assumed hard freeze: 17 Dec 10:00** (final submission + slides). Shift every time below if it differs.

## 0. Where we actually are (16 Dec, ~15:50; superseded in part by the ~18:15 entry in the status log)

- **Waves 0–2, Gate 1, Gate 2, validation experiments, and G5 figures are complete (`main` @ `0542dac`).**
  `py -3.13 -E -m pytest -q`: **13/13 passed** (6 contract/scoring tests + all 7 read-only golden tests).
  `numba` is installed locally; Gate-1 fallback submission (`runs/v2/submission_fallback/`, 150 movies,
  validated), blind `test/` regime predictions (`runs/v2/regime/regime_test.csv`), example fits, and all
  5 presentation figures (`figures/fig1_bond_ceiling.png` .. `fig5_polish.png`) are on disk.
- **Remaining before freeze (17 Dec 10:00):** produce and validate a final `submission/` with one of the
  two engines (see [HANDOVER.md](HANDOVER.md), Path A / Path B). As of 16 Dec ~18:15 `runs/v2/fits/` has
  31/75 `data/` and 26/75 `test/` `src/` fits, the `src.run_all` batch is not running, and the Exodia
  engine has not been run on the 150 movies.
- The 4 PDFs in `papers/` are the organiser's own MD/software papers (ESPResSo++, polysomes,
  2Danalysis, a BPS abstract). **No priors, no rates, nothing about phages/LPS/SPT.** Ignore them.
- Data-scan facts established on 16 Dec morning (not in `PROJECT_PLAN.md`):
  1. **Frame gaps are real.** 50–95 % of tracks have ≥1 missing frame; 0.05–4.3 % of steps have
     `dframe ≥ 2`, and a gap step is ~2× likelier to contain a bond change. → Implemented in `src/hmm.py`:
     `expm(Q·dt·g)` and emission var `4·D(k)·dt·g + 4σ²` per gap `g`.
  2. **No left-censoring:** no track starts at frame 0 → landing prior `k=1` is correct everywhere.
  3. **The bonds score is position-weighted, and C10 (dt = 0.2 s) is 32 % of all test positions.**
     dt = 1 s is 67 %, C11 (dt = 5 s) is 1.3 %. → C10 correctness matters most; C11 barely at all.
  4. Test `movies.csv` has no particle / N / condition. dt identifies C10 and C11 exactly; the
     other 65 test movies are classified by `src/regime.py` (stratified RDA, 96 % condition / 100 %
     phage / 98.7 % N / 100 % `C12` LOMO accuracy).
  5. `numba` is installed locally on 22 cores, and `hub/` (`setup.sh`, `run.sh`, `README.md`) is also
     ready if we offload the 150-movie sweep to JupyterHub.

## Status log

**16 Dec, T0–T2 + G1 done (Timur).** `src/io.py`, `src/hmm.py`, `src/fit.py` pushed; golden oracle test green.
EM on the labelled movies (gap-aware, per-track random scale, rounded-posterior-mean decoding):

| movie | ours | oracle HMM (golden) | rolling baseline |
|---|---:|---:|---:|
| 8PXAOX | **0.491** | 0.468 | 0.413 |
| BWPU3Z | **0.584** | 0.500 | 0.442 |
| 9HV39E | **0.575** | 0.544 | 0.488 |

| movie | kon err | kloss err | D_anchor err |
|---|---:|---:|---:|
| SAUJ7P | 0.107 | 0.086 | 0.003 |
| FZKVZK | 0.039 | 0.014 | 0.000 |
| X6BIQ3 | 0.075 | 0.053 | 0.041 |

New findings (these change §1):
- **Per-track random diffusion scale is core, not a refinement.** Ground truth shows sigma_lnD ≈ 0.135
  per track (sampling noise alone: 0.03–0.04). Without it the EM's likelihood optimum shifts every
  bond count down by ~1 (BWPU3Z 0.307). With it the oracle parameters become the likelihood optimum.
  tau is fixed at 0.14 (fitting it runs away on C12).
- **We beat the "ceiling".** The 0.47–0.54 oracle lacked the random effect; oracle params + random
  effect give 0.583 on BWPU3Z. The leak-guard threshold is therefore ~0.60, not 0.56.
- **Init matters (EM has a D_anchor/valency ridge).** D_anchor init must use landing steps + exit
  steps of NON-censored tracks only; the old init put C12 in the wrong basin.
- Rounded posterior mean beats argmax by ~+0.01 share on all three: use `bonds_mean_round`.
- kon is still low on the two kdig-active movies: expected, since constant kon = movie-average kon·c.
  The c(t) round from kdig.py should fix it.
- Runtime ~1 min per 350k-row movie (40 EM iterations × 7 quadrature nodes).

**16 Dec, ~15:50 — Polish, T3 runner code, G2–G5, Gate 1 & Gate 2 done (`f399d7e`..`0542dac`).**
- **L-BFGS likelihood polish + CMA-ES cross-check (`src/fit.py`, `experiments/`):** 40-iter EM crawls
  along the `D_anchor`/valency ridge and stops 5–34 log-lik units short of the global maximum. CMA-ES
  (including from a deliberately bad start) confirms a single global optimum (convergence speed, not
  local optima). `fit_movie()` now runs (multi-start) EM + `polish_mle()` (central-difference L-BFGS-B,
  reaching the CMA-ES optimum in 73–190 evals vs ~900 for CMA-ES; on by default):

  | metric (official `score.py`) | EM (40 iter) | EM + polish |
  |---|---:|---:|
  | `examples_bonds` `share_exact` (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.491 / 0.584 / 0.575 | **0.5067 / 0.5830 / 0.5789** |
  | `examples_bonds` position-weighted `share_exact` | 0.5517 | **0.5577** |
  | `examples_kinetics` `kon` mean `\|log10 err\|` | 0.0734 | **0.0284** |
  | `examples_kinetics` `kloss` mean `\|log10 err\|` | 0.0509 | **0.0305** |
  | `examples_kinetics` `D_anchor` mean `\|log10 err\|` | 0.0147 | **0.0201** |

- **G2 (`src/features.py`, `src/submit.py`, `src/run_fallback.py`) + Gate 1:** All 13 `pytest` tests
  pass (all 7 golden tests green). Validated 150-movie Gate-1 floor submission written to
  `runs/v2/submission_fallback/`.
- **G3 (`src/kdig.py`) + Gate 2:** Posterior-expected count regression is attenuated by the plain HMM's
  constant-`kon` prior (`8PXAOX` 0.90 vs oracle 0.831). Moving the depletion test inside the HMM
  likelihood (`likelihood_depletion_fit`, `--method lik`) detects `8PXAOX` at $z = 6.54$ and stays null
  on `C12` (`BWPU3Z` $z = 0.37$, `FZKVZK` $z = -0.22$), but lower-flux active movies remain below
  single-movie SNR (`SAUJ7P` $z = 0.98$, `X6BIQ3` $z = -0.52$). **Gate-2 call:** `kdig = 0` by condition
  (`C12` on `data/`, `p_c12 >= 0.5` via `src.regime` on `test/`), active `kdig = 0.64 * kloss` (mean of
  `SAUJ7P` 0.55 and `X6BIQ3` 0.73), with condition-pooled IVW depletion in `kdig_conditions.csv` as a
  check. On `examples_kinetics`: **3/3** zero-calls, `kdig` err `0.0365`, `koff` err `0.0811`, 4-param
  mean `|log10 err|` **~0.042**.
- **G4 (`src/regime.py`):** 17 physical movie features + regularised discriminant analysis per `dt_s`
  stratum. LOMO-CV on `data/` (75 movies): **96.0%** condition (72/75; `C04/C09/C12` 93.3%), **100%**
  particle, **98.7%** $N$ (74/75), **100%** `rel_lps_conc`, **100%** `kdig = 0` call (0 FP, 0 FN).
  `run_all fit --split test --regime-csv` fits only the predicted `(particle, N)` → **75 test jobs
  instead of 270**.
- **G5 (`figures/make_figures.py`):** All 5 presentation figures (`fig1_bond_ceiling.png` ..
  `fig5_polish.png`) rendered directly from dataset and pipeline outputs.
- **T3/T4 batch runner (`src/run_all.py`, `hub/`):** Checkpointed parallel runner and JupyterHub scripts
  committed; full 75 `data/` + 75 `test/` production sweep is the remaining compute step.

**16 Dec, ~18:15 — `main-v2` merged, Exodia engine in the production runner (branch `combine/main-v2`).**
- **Merge:** `origin/main-v2` (Round-3 experiments, Exodia solver, forensic audits) merged into `main`
  without conflicts; it adds only files under `experiments/` and `scratch/explore_speeds.py`.
- **`pipeline/exodia.py` + `pipeline.run --engine exodia`:** Gregor's Exodia solver driven by the
  checkpointed, regime-guided runner. Two changes against `run_exodia_movie`: the left-truncation term
  stays at the original frame interval when a `dt = 0.2 s` movie is fitted on its strided copy (the
  experiment function turned it off for all of C10), and the posterior is computed in track chunks.
- **`pipeline/truncation.py`:** `L_min` is capped at the tracker filter (5); a movie whose shortest
  track is longer no longer gets a larger correction. Affects the `pipeline` v1 engine too.
- **Scores (official `score.py`, this branch):** `examples_bonds` **0.5668** exact / **0.4615** MAE;
  `examples_kinetics` `kon` **0.0047**, `koff` **0.0115**, `kdig` **0.0059**, `D_anchor` 0.0219. These
  match `main-v2`'s reported record. `koff`/`kdig` use the tight prior (`sd = 0.12`).
- **Timing (6 movies in parallel, 22-core laptop):** `C09` 277 s fit + 17 s decode; `C10` 236 s + 56 s
  (2D tier) / 301 s + 95 s (3D); `C11` 90 s + 5 s. N = 18 not yet measured.
- **Regime cross-check:** `pipeline.regime` and `src.regime` agree on all 75 `test/` movies.
- **Tests:** 24/24 (`tests/test_exodia.py` adds 6).
- **`src.run_all` batch:** stopped at 17:28 with `PermissionError: [WinError 5]` at worker spawn
  (`runs/v2/fit_data3.err`, `fit_test3.err`); 31/75 `data/` and 26/75 `test/` fits on disk.
- **Not done:** no 150-movie run with either engine, no N = 18 / C10 accuracy check, prior spread not
  validated outside the three kinetics examples. Unbuilt ideas are in [IDEAS.md](IDEAS.md).

## 1. Decisions: what we built, what we cut

**Built (in order of value):**
1. **Fallback submission (`src/run_fallback.py`, DONE):** 31-frame rolling-MAP bonds + `D_body`-corrected
   `D_anchor` + median rates (`kdig = 0` on `C12`). Validated 150-movie floor on disk.
2. **Gap-aware random-effect HMM + per-movie EM + L-BFGS polish (`src/hmm.py`, `src/fit.py`, DONE):**
   Fits `kon, kloss, D_anchor, σ` with `D_body` fixed per phage (2.13 9NA / 3.09 P22), fixed per-track
   log-normal diffusion scale $\tau = 0.14$ (7-node Gauss–Hermite; promoted from stretch to core),
   `D(k) = (1/D_body + k/D_anchor)^-1`, emission var `s_i * (4D(k)·dt·g + 4σ²)`, landing `k=1`,
   absorbing exit, right-censoring, **rounded posterior mean (`bonds_mean_round`)**, exact discrete-time
   `expm` EM M-steps (no Van Loan), plus central-difference L-BFGS-B `polish_mle` (default on) to finish
   the ridge climb.
3. **`kdig` split & depletion diagnostics (`src/kdig.py`, DONE):** Implements both posterior-expected
   Leslie–DeLury regression (`--method poisson`) and in-likelihood depletion LRT (`--method lik`, default).
   Gate 2 showed single-movie depletion is below noise in lower-flux movies, so production uses the
   condition/regime `C12` zero-call + empirical active share `kdig = 0.64 * kloss` (`--value ratio`,
   default), with condition-pooled IVW depletion as a diagnostic (`--value depletion` + `c_profiles.csv`
   kept available).
4. **Binary `kdig` call (`src/regime.py` + `src/kdig.py`, DONE):** A wrong 0/non-0 call costs 1.9; a 2×
   error costs 0.3. Known `C12` on `data/` and `p_c12 >= 0.5` from `src.regime` on `test/` (100% LOMO
   accuracy, 0 FP / 0 FN).
5. **Regime ID for `test/` (`src/regime.py`, DONE):** Replaced the planned 4-hypothesis EM selection with
   a 17-feature `dt_s`-stratified RDA classifier (96% condition, 100% phage, 98.7% $N$, 100% `C12` in
   LOMO-CV on `data/`), plus a diagnostic 5-per-condition Hungarian column (`condition_balanced`).
   `--regime-csv` guides `run_all fit --split test` (75 jobs instead of 270), while 4-hypothesis EM
   remains available via `--hypotheses auto|all`.

**Cut (confirmed de-scoped — `src/simulate.py`, `src/npe.py`, `src/net.py`, `src/refine.py` kept as stubs):**
simulator (A3), NPE/SBI (C2), neural STEP net (C3), Berglund lag-1 (`refine.py` — note `s_i` random
effect was promoted into `src/hmm.py` + `src/fit.py`), sub-frame Fourier kernel (+0.001), Van Loan stats,
CRF, Brinkman FEM. (`hub/` scripts are retained as an optional compute fallback alongside local 22-core execution.)

## 2. Work packages

File ownership is disjoint. Both of us work on `main`, run `git pull --rebase` before every push,
and push small commits often. **Only Timur edits `src/contracts.py`.** Nobody edits `tests/`,
`scratch/` or `score.py` (a failing golden test is a finding to report).

### Timur — engine (hmm.py, fit.py, contracts.py, run_all.py)

| WP | Status | Deliverable | Acceptance |
|---|---|---|---|
| **T0** | **DONE** | `py -3.13 -m pip install numba`. Contract change: per-row `exp_gain`, `exp_loss`, `exp_bonds`, `xi_by_bin_gap`, `exit_post*`, `track_scale_sd` in `src/contracts.py` | contract tests green (6/6) |
| **T1** | **DONE** | `src/hmm.py`: generator, oracle params, numba forward–backward (scaled, per track), gap-aware, 7-node Gauss–Hermite random scale, exit/censoring, marginal decoding, expected gain/loss counts | golden oracle `share_exact` **0.468 / 0.500 / 0.544** (gaps off) green |
| **T2** | **DONE** | `src/fit.py`: `fit_movie_em`, `fit_movie_em_multistart`, `polish_mle`, `fit_movie` (EM + L-BFGS polish, validated vs CMA-ES in `experiments/`) | `examples_bonds` **0.5067 / 0.5830 / 0.5789** (`0.5577` weighted); `examples_kinetics` `kon 0.028`, `kloss 0.031`, `D_anchor 0.020` |
| **T3** | **IN PROGRESS** (code done; 3/75 `data/` fits on disk) | `src/run_all.py` + `hub/`: parallel checkpointed EM+polish runner and `assemble` | finish all 75 `data/` fits; `assemble` validates against templates |
| **T4** | **PENDING** (0/75 `test/` fits on disk) | Regime-guided `test/` batch run (`run_all fit --split test --regime-csv runs/v2/regime/regime_test.csv` — 75 single-hypothesis fits) | all 75 `test/` fits complete, `src.kdig` + `assemble` + `scoring validate` green |

### Gregor — data, kdig, regime ID, slides (io.py, submit.py, features.py, kdig.py, regime.py, figures/)

| WP | Status | Deliverable | Acceptance |
|---|---|---|---|
| **G1** | **DONE** | `src/io.py` (`load_movie`, `load_conditions`, `load_movies_table`) | `load_movie` on all splits, `validate()` passes |
| **G2** | **DONE** | `src/features.py` + `src/submit.py` + `src/run_fallback.py` | all 7 golden tests green (`13/13` pytest); validated 150-movie floor in `runs/v2/submission_fallback/` |
| **G3** | **DONE** | `src/kdig.py`: oracle/posterior binned rates, Leslie–DeLury count regression, in-likelihood depletion LRT, calibration, condition pooling & `finalize` | golden `0.831 / 0.903 / 0.999` green; Gate-2 decision settled (`C12` zero-call + `0.64 * kloss` active share → 3/3 zero-call, ~0.042 4-param mean err) |
| **G4** | **DONE** | `src/regime.py`: 17-feature `dt_s`-stratified RDA + LOMO-CV + diagnostic balanced assignment | LOMO on `data/`: **96.0%** condition, **100%** phage, **98.7%** $N$, **93.3%** `C04/C09/C12`, **100%** `C12` zero-call; `regime_test.csv` on disk |
| **G5** | **DONE** (figures rendered; slides wrap-up 17 Dec morning) | `figures/make_figures.py` + `fig1_bond_ceiling.png` .. `fig5_polish.png` | all 5 figures generated from real dataset and pipeline outputs |

## 3. Gates (both of us, short, numbers only)

- **Gate 1 — DONE.** Full golden + contract suite green (`13/13` passed). Validated 150-movie
  fallback submission on disk (`runs/v2/submission_fallback/`). **This is the floor.**
- **Gate 2 — DONE.** (a) EM + polish beats fallback and fixed-scale oracle on all 3 `examples_bonds`
  movies (`0.5067 / 0.5830 / 0.5789`, `0.5577` weighted). (b) `examples_kinetics` mean `|log10 err|`:
  `kon 0.0284`, `kloss 0.0305`, `D_anchor 0.0201`, `kdig 0.0365`, `koff 0.0811` (~0.042 4-param mean).
  (c) `kdig` depletion finding: constant-`kon` HMM attenuates count regression; in-likelihood LRT detects
  high-flux depletion (`8PXAOX` $z = 6.54$) and stays null on `C12`, while single-movie depletion is noisy
  on lower-flux movies → production uses condition/regime `C12` zero-call + `0.64 * kloss` active share,
  reported honestly in the talk. (d) LOMO regime confusion matrix: 96% condition / 100% phage / 98.7% N /
  100% `C12`.
- **Gate 3 — PENDING (17 Dec 09:00, 20 min).** Verify full 150-movie `data/` + `test/` EM+polish fits,
  run `src.kdig` + `src.run_all assemble`, pass `src.scoring validate submission`, compare final summary
  tables against fallback, and freeze by **10:00** (tag `final`).

## 4. Traps (put these in every agent brief)

1. Emission indexing: step `t→t+1` is emitted by the state at frame `t+1`, the destination (golden convention, `ceiling_hmm.py`).
2. Marginal argmax, never Viterbi.
3. Don't drop censored tracks (60–91 % censored in C04/C08/C12).
4. State index ≠ bond count (index 0 ↔ k=1 among alive states; k=0 is absorbing, never observed).
5. kdig needs posterior-**expected** counts, never hard-decoded transitions.
6. Only 3 + 3 labelled movies. Don't tune hyperparameters on them; validate regime/kdig on `data/`.
7. `expm(Q·dt·g)` is dense; compute it per gap `g` (cache) and never assume tridiagonal.
8. Long tracks (C10: up to 18 000 frames): scaled forward–backward, no raw products.
9. Bonds output must be 1..N for every row of every movie, in the original row order.
