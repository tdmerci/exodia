# Improvement ideas — 16 Dec 2026, evening

Ideas only; none of this is built. Written after merging `main-v2` and scoring the Exodia engine on
the six example movies (see [HANDOVER.md](HANDOVER.md) for the numbers). Each item says what it
would improve and what is already known about it.

## If only three get done

1. **Synthetic-twin check for N = 18 and `dt = 0.2 s`** (section 3) — 15 of 75 test movies sit in
   regimes with no labelled example, and C10 alone is 32% of all test bond positions.
2. **`D_anchor` hybrid** (section 2) — the only metric where the `src/` engine beats Exodia.
3. **Top-two-hypothesis fit for borderline regime calls** (section 4) — a wrong `C12` call forces
   `kdig = 0` on an active movie.

## 1. Bond decoding (Exodia: 0.5668 exact / 0.4615 MAE on `examples_bonds`)

- **Tune the decision rule per regime.** The `bayes` rule minimises `E|k - k_hat| - lam * P(k = k_hat)`
  with one fixed `lam = 1`, `T = 1`. `main-v2` measured 0.5672 exact at `T = 0.7`. N = 18 movies
  have three times as many states and probably want a different trade-off than N = 6.
- **Blend engines.** `main-v2`'s LOMO-selected `0.95 * Exodia + 0.05 * (1D source/destination)` blend
  has the best MAE so far (0.4609, 0.5670 exact). A blend with the `src/` posteriors is untested;
  the two make different errors (destination-indexed vs edge-indexed emission).
- **Spend quadrature where it pays.** Exodia reaches about 89% (exact) / 93% (MAE) of the
  per-particle Bayes ceiling on synthetic movies, and the remaining gap is attributed to per-track
  heterogeneity. A finer per-track grid on long tracks only, where the per-track estimate is well
  determined, is the one place left to gain.

## 2. Kinetics (Exodia 4-parameter mean 0.0110 with `sd = 0.12`)

- **`D_anchor` hybrid.** `src/` 0.0201 vs Exodia 0.0219. Take `D_anchor` from the `src/` fit and
  the rates from Exodia, and score on `examples_kinetics`. `experiments/v2_danchor_audit.py` was
  written to explain the difference but has no committed results.
- **Validate the prior spread away from the examples.** `sd = 0.12` was chosen with the three
  kinetics movies in view (`koff 0.0115`, `kdig 0.0059`); the spread pooled from `data/` gives
  `0.061 / 0.024`. The synthetic suite (`pipeline/sim_test.py`) has true `kdig` for six movies and
  was not used to pick 0.12, so scoring both settings there is a fair test.
- **Pool `kdig` within a condition only where single movies are weak.** Pooling was slightly worse
  overall in Round 2, but was never applied selectively to low-flux movies, which is where the
  single-movie depletion signal falls below noise (`SAUJ7P` z = 0.98, `X6BIQ3` z = -0.52 in the
  `src/` analysis).
- **Fit the LPS reference pool per phage.** One `M_ref = 1.153e5` serves both phages and was
  calibrated on synthetic data only.
- **Re-estimate the per-phage fractions from the run itself.** `--relearn-prior` does this from the
  Exodia `data/` fits; the frozen values (P22 0.770, 9NA 0.550) came from the 2D engine. The full run
  prints both, so a large disagreement would be visible before deciding.

## 3. Robustness on the unlabelled regimes (N = 18, C10, C11)

- **Synthetic twins.** Simulate movies matched to each regime's fitted parameters, apply the
  5-frame filter, and score the engine on them. `experiments/v2_stress_n18_c10.py` already builds
  four such movies and benchmarks the 2D/3D tiers; it only needs running and its results committing.
- **Frame-rate consistency on C10.** Subsample a C10 movie to 1 s and 5 s and check that `kon` and
  `kloss` stay put. Round 3 did this for `D_anchor` only (stable to under 1%).
- **2D vs 3D agreement.** `--tier auto` uses the 2D rate model for N = 18 and C10. Where both run,
  large disagreement in decoded bonds or rates flags a movie to inspect. One data point so far:
  `JJR17E` (C10) gives `kon 0.0230 / kloss 0.0186` in 2D and `0.0248 / 0.0195` in 3D.
- **Check the truncation term on strided fits.** The correction is applied at the original frame
  interval on a strided likelihood, which is an approximation; a synthetic `dt = 0.2 s` movie with
  known `kloss` would show its size.

## 4. Regime identification on `test/`

- **Fit the top two hypotheses for low-confidence movies** and keep the higher likelihood instead
  of trusting the classifier. `PK0NP6` (`C04` 0.86 / `C12` 0.14) is the obvious case.
- **Explain the uneven class counts.** Both classifiers assign 6 / 6 / 6 / 3 / 4 movies to
  `C04` / `C06` / `C09` / `C05` / `C12` instead of 5 each. If the test split is balanced, a
  constrained assignment (the Sinkhorn variant in `experiments/crazy_regime_sinkhorn.py`, 97.3%
  LOMO) would move the three marginal movies.
- **Use Exodia's own active/inactive call as a cross-check on `C12`.** It decides from the movie's
  depletion signal, not from the label, and got both `kdig = 0` examples right.

## 5. Safety before the freeze

- **Produce a fallback submission first.** Nothing final exists yet; the Gate-1 floor submission
  in `runs/v2/submission_fallback/` is the only validated one.
- **Compare the two engines on `data/`.** Where `src/` and Exodia both have a fit, large
  disagreement in a parameter is a cheap anomaly detector for either engine.
- **Find out why the `src.run_all` workers died** (`WinError 5` at spawn) before relying on an
  overnight run on the same machine.

## 6. Presentation

- **One figure of the gap to the ceiling:** rolling baseline, 1D HMM, Exodia, movie-level oracle,
  particle-level oracle. It makes the "89% of what is knowable" point in one picture
  (`experiments/figures/wild_bayes_ceiling.png` is a starting point).
- **Lead with the forensic negatives.** No lipid rafts, no trail effect, no motion blur on C10,
  i.i.d. frame dropout: each is a modelling assumption defended with a number.
- **Show the conservative kinetics figure next to the tight-prior one**, and say which was tuned.

## 7. After the hackathon

- **Move the Exodia numerics out of `experiments/`.** `pipeline/exodia.py` imports from
  `crazy_fused_hmm.py` and `crazy_phage_kdig.py`, which also pull in scikit-learn.
- **Re-score the `pipeline` v1 engine** after the truncation and phage-prior changes; its
  leaderboard numbers predate them.
