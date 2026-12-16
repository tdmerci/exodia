# Work plan — 16 Dec (today) + 17 Dec morning · Timur & Gregor

Supersedes the wave schedule in PROJECT_PLAN.md §5 (the findings in §1 still stand).
**Assumed hard freeze: 17 Dec 10:00** (final submission + slides). Shift every time below if it differs.

## 0. Where we actually are (16 Dec, ~10:45)

- Wave 0 is done: contracts, scoring runner, stubs. `pytest`: 6 contract tests pass, 7 golden tests
  fail honestly on `NotImplementedError`. **No pipeline code and no submission exist yet.**
- The 4 PDFs in `papers/` are the organiser's own MD/software papers (ESPResSo++, polysomes,
  2Danalysis, a BPS abstract). **No priors, no rates, nothing about phages/LPS/SPT.** Ignore them.
- New facts from a data scan today (not in PROJECT_PLAN):
  1. **Frame gaps are real.** 50–95 % of tracks have ≥1 missing frame; 0.05–4.3 % of steps have
     `dframe ≥ 2`, and a gap step is ~2× likelier to contain a bond change. → HMM must use
     `expm(Q·dt·g)` and emission var `4·D(k)·dt·g + 4σ²` per gap `g`. Cheap, must-have.
  2. **No left-censoring:** no track starts at frame 0 → landing prior `k=1` is correct everywhere.
  3. **The bonds score is position-weighted, and C10 (dt = 0.2 s) is 32 % of all test positions.**
     dt = 1 s is 67 %, C11 (dt = 5 s) is 1.3 %. → C10 correctness matters most; C11 barely at all.
  4. Test `movies.csv` has no particle / N / condition. dt identifies C10 and C11 exactly; the
     other 65 test movies need regime ID (phage, N ∈ {6, 18}, condition match for the kdig call).
  5. `numba` is not installed; the laptop has 22 cores. **With numba the whole dataset runs locally
     → drop JupyterHub entirely.**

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

## 1. Decisions: what we build, what we cut

**Build (in this order of value):**
1. **Fallback submission** (rolling-MAP bonds + D_body-corrected D_anchor + condition-default
   rates). It's the floor; nothing ships unless it beats it.
2. **Gap-aware HMM + per-movie EM** for `kon, kloss, D_anchor, σ` with `D_body` fixed per phage
   (2.13 9NA / 3.09 P22), `D(k) = (1/D_body + k/D_anchor)^-1`, emission var `4D(k)·dt·g + 4σ²`,
   landing `k=1`, absorbing exit, right-censoring, **argmax of marginal posterior** (not Viterbi).
   M-step: emission = 2-param optimisation on per-state sufficient stats (Σγ, Σγ·r²);
   transitions = maximise `Σ_g Σ_ij ξ_ij(g)·log expm(Q(θ)·g·dt)_ij` + exit terms over
   `(log kon, log kloss)`. That is exact discrete-observation EM, so we skip Van Loan.
3. **kdig from depletion (Leslie–DeLury).** Model `c(t) = 1 − a·S(t)`, where
   `S(t) = ∫ (posterior-expected bound bonds)/label_fraction dt`. Fit `kon, a` by Poisson MLE
   on per-bin expected gains vs exposure `Σ(N−k)dt`. Then `kdig = a·M0`, `M0 = m·rel_lps_conc`,
   `m` calibrated on SAUJ7P + X6BIQ3, `koff = kloss − kdig`. Feed `c(t)` back into the EM as a
   per-bin `kon_c` array for one more round (otherwise the constant-kon prior flattens the decline).
4. **Binary kdig call.** A wrong 0/non-0 call costs 1.9; a 2× error costs 0.3. Use an LRT for
   `a > 0`, pooled over the 5 movies of a condition on `data/`, and via the condition match on
   `test/`. The null set for calibrating the threshold is all C12 movies + FZKVZK + BWPU3Z.
5. **Regime ID for test.** Fit EM under the 4 hypotheses {9NA, P22} × {N=6, 18} and pick by
   likelihood. Validate on the 75 `data/` movies, where the truth is known (confusion matrix).
   Condition match = nearest neighbour on (dt, landings/s/label_fraction, share_cens, fitted
   kon/kloss/D_anchor).

**Cut (do not start, even if tempted):** simulator (A3), NPE/SBI (C2), neural STEP net (C3),
sub-frame Fourier kernel (measured +0.001), Van Loan stats, JupyterHub, CRF, Brinkman FEM.
**Stretch only after Gate 2:** per-track random effect `s_i` (refine.py), kept only if it gains
≥ +0.01 on examples_bonds.

## 2. Work packages

File ownership is disjoint. Both of us work on `main`, run `git pull --rebase` before every push,
and push small commits often. **Only Timur edits `src/contracts.py`.** Nobody edits `tests/`,
`scratch/` or `score.py` (a failing golden test is a finding to report).

### Timur — engine (hmm.py, fit.py, contracts.py, run_all.py)

| WP | When | Deliverable | Acceptance |
|---|---|---|---|
| **T0** | 10:45–11:00 | `py -3.13 -m pip install numba`. Contract change: add per-row `exp_gain`, `exp_loss`, `exp_bonds` (posterior-expected) to `HMMResult`. Push immediately so Gregor can code against it | contract tests still green |
| **T1** | 11:00–13:00 | `src/hmm.py`: generator, oracle params, numba forward–backward (scaled, per track), gap-aware when `scale_for_frame_gaps=True`, exit/censoring, marginal decoding, expected gain/loss counts | golden oracle `share_exact` **0.468 / 0.500 / 0.544** (gaps off); brute-force check on 5-frame toy tracks |
| **T2** | 13:00–16:00 | `src/fit.py`: `fit_movie_em(movie, n_max, particle)`, which fits `kon, kloss, D_anchor, σ` with gaps on, accepts a per-bin `kon_c` array, and returns params, result and log-lik | examples_bonds `share_exact` > rolling (0.413/0.442/0.488), expected 0.45–0.53, **> 0.56 = leak**. Kinetics: D_anchor err ≤ 0.065; kloss within ~25 % of 0.0205 / 0.0038 / 0.0106 (SAUJ7P/FZKVZK/X6BIQ3) |
| **T3** | 16:00–18:00 | `run_all.py`: multiprocessing over movies (22 cores), checkpoints one output file per movie, `--split --movies --out --n-max --particle`, writes bonds + params via `submit.py` | all 75 data movies in < ~30 min; submission **v1** validates against templates |
| **T4** | evening / overnight | Test run: 4-hypothesis EM per test movie (300 fits) + second EM round with `c(t)` from kdig. Unattended is safe: it's mechanical | per-movie log-liks saved for Gregor's regime ID |

### Gregor — data, kdig, regime ID, slides (io.py, submit.py, features.py, kdig.py, regime.py, figures/)

| WP | When | Deliverable | Acceptance |
|---|---|---|---|
| **G1** | 10:45–11:30 | `src/io.py` **first and push** (Timur's golden test needs `load_movie`) | `load_movie` on all 6 example movies, `validate()` passes |
| **G2** | 11:30–13:00 | `src/features.py` + `src/submit.py` + `run_fallback.py`. Bonds = rolling MAP with D(k) ladder from the boundary D_anchor. Params = boundary D_anchor; kon/koff/kdig = medians of the 3 kinetics movies, kdig = 0 for C12. Test movies default to 9NA, N=6 | golden: rolling 0.413/0.442/0.488, D_anchor 0.134→0.065, transition shares 9.2/2.4/6.2 %, share_cens 0.641/0.203/0.783. **Full fallback submission on disk**, scored on examples |
| **G3** | 13:00–16:00 | `src/kdig.py`: binned rates from true bonds; the same from `exp_gain/exp_loss` (use Timur's oracle-HMM posteriors from T1, then the EM ones); Leslie–DeLury Poisson fit `(kon, a)` + LRT; `m` calibration; condition pooling | golden 0.831 / 0.903 / 0.999 from true bonds. **Posterior version within ~0.05 of those.** FZKVZK + BWPU3Z + C12 → kdig = 0; SAUJ7P/X6BIQ3 → non-zero, within 2× |
| **G4** | 16:00–18:00 | `src/regime.py`: test movie → (phage, N, condition) from the 4-hypothesis log-liks + feature NN. Validate on `data/` with labels masked | confusion matrix for phage, N and condition; **C04/C09/C12 separation** reported explicitly |
| **G5** | evening + 17th 08:00–09:30 | `figures/` + slides: ceiling plot (oracle vs rolling vs ours); D(k) law fit; landing-rate refuted vs bond-gain depletion with kloss flat; kdig call per condition with uncertainty; regime confusion; final score table | — |

## 3. Gates (both of us, short, numbers only)

- **Gate 1 — 13:00 (15 min).** Golden suite green except whatever is still owned by an unfinished WP.
  Fallback submission on disk → commit + tag `fallback-v0`. **This is what we submit if all else fails.**
- **Gate 2 — 18:00 (45 min, the important one).** (a) EM bonds beat the fallback on examples_bonds.
  (b) Kinetics errors on the 3 rate-labelled movies vs fallback. (c) kdig: does the posterior
  depletion signal survive (≤ 0.05 off the oracle ratios) and is the C12 null clean? **If not,**
  kdig = condition-level binary call from share_cens + kloss alone, and we say so in the talk.
  (d) Regime confusion matrix. → Decide what goes into v1.
- **Gate 3 — 17 Dec 09:00 (20 min).** v2 (test regime + c(t) round) vs v1 on everything we can
  score; keep whichever is better per component. **10:00 freeze**, tag `final`.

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
