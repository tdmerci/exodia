# Improvement ideas — written 16 Dec 2026, updated 17 Dec after the submission

Written after merging `main-v2` and scoring the Exodia engine on the six example movies (see
[HANDOVER.md](HANDOVER.md) for the numbers). Each item says what it would improve and what is
already known about it. Items marked *Done* or *Tested* were carried out on 16–17 Dec, either in the
checks below or in the Exodia-Max sweep on the ILSB server ([experiments/ilsb_max_opt/README.md](../experiments/ilsb_max_opt/README.md));
everything else is still open.

## Tested on 17 Dec

Three of the ideas below have since been run; scripts and results are in `experiments/`.

- **Engine blend: no gain** (`engine_blend.py`, `results_engine_blend.json`). Exodia and `src`
  posteriors on `examples_bonds`, mixed linearly and geometrically for w = 0..1, Bayes decode
  (lam = 1). With w chosen leave-one-movie-out: 0.5668 exact / 0.4616 MAE vs Exodia alone
  0.5668 / 0.4615; every w > 0.05 is worse. The engines disagree on 9-14% of positions, but
  Exodia is the one that is right more often (4.2-6.4% vs 3.6-5.3% of positions), so the blend
  only reproduces Exodia.
- **C10 frame-rate consistency** (`c10_frame_rate.py`, `results_c10_frame_rate.json`). Two C10
  movies refitted after thinning to 1 s and 5 s (tracks with < 5 positions dropped):
  - 1 s agrees with production to within 0.5% on kon, kloss, D_anchor and kdig, so fitting a 1 s
    strided copy with the truncation term at 0.2 s is fine.
  - 5 s raises kon by 6% / 14% and kloss by 5% / 9% (D_anchor unchanged), with the 2D tier, the
    3D tier (+12% / +15% kon) and with all tracks kept and no truncation term (+10% / +12%).
- **Synthetic 1 s vs 5 s** (`frame_rate_synthetic.py`, `results_frame_rate_synthetic.json`).
  Simulated movies with known rates (C10-like and C11-like, 4 seeds each), fitted at 1 s and
  thinned to 5 s with the production 3D settings. 5 s vs 1 s: kon -2.3% ± 1.2% / +0.9% ± 2.3%,
  kloss -1.3% / +0.3%, D_anchor -1.2%; both frame rates sit within about +3-6% of the truth.
  **Exodia has no frame-time bias on data that follow its model**, so the real-data shift at 5 s
  comes from something real movies contain and the model does not (anchor wobble, the first
  candidate, is ruled out in the next item). Which frame rate gives the right rates on real
  data is open, and there is no basis yet for correcting the C11 (dt = 5 s) fits.
- **Anchor wobble does not explain it** (same script, `--variants`). Real C10 movies show apparent
  noise growing with the frame time (JJR17E 15 nm at 0.2 s, 33 nm on its 1 s copy; XMOURZ 18 to
  27 nm), which points to a wobble relaxing over about 0.5 s, and about 95 nm at k = 1 on 8PXAOX.
  `pipeline/sim_test.py` now has an optional anchor wobble (OU, SD `wobble_sd * k**-wobble_exponent`,
  relaxation `wobble_tau_s`; off by default). Three versions, 3 seeds per parameter set: fast
  (90 nm / k, fresh each frame), slow (100 nm / k, tau 0.5 s) and twice the slow amplitude. In all
  of them 5 s vs 1 s stays within about ±3% for kon and kloss (largest: kon +2.8% ± 3.7% in the
  C11-like set at double amplitude), and both stay close to the truth; Exodia's single noise term
  absorbs the wobble. The +5-16% real-data shift at 5 s remains unexplained. Untested candidates:
  rate heterogeneity of another shape or size than the model's ±20% log-normal, bond kinetics
  that are not Markov (e.g. rates that change with time since landing), and mobility that varies
  within a track.

## If only three get done (still open)

1. **Synthetic-twin check for N = 18 and `dt = 0.2 s`** (section 3) — 15 of 75 test movies sit in
   regimes with no labelled example, and C10 alone is 32% of all test bond positions.
2. **`D_anchor` hybrid** (section 2) — the only metric where the `src/` engine beats Exodia.
3. **Top-two-hypothesis fit for borderline regime calls** (section 4) — a wrong `C12` call forces
   `kdig = 0` on an active movie.

## 1. Bond decoding (Exodia: 0.5668 exact / 0.4615 MAE on `examples_bonds`)

- **Tune the decision rule per regime.** The `bayes` rule minimises `E|k - k_hat| - lam * P(k = k_hat)`
  with one fixed `lam = 1`, `T = 1`. `main-v2` measured 0.5672 exact at `T = 0.7`. N = 18 movies
  have three times as many states and probably want a different trade-off than N = 6. *Partly done:
  Exodia-Max uses `lam = 1.5` for all movies (M26); exact dynamic-programming thresholds per regime
  (M23) were worse on the real examples than decoding the full posterior.*
- **Blend engines.** `main-v2`'s LOMO-selected `0.95 * Exodia + 0.05 * (1D source/destination)` blend
  has the best MAE so far (0.4609, 0.5670 exact). A blend with the `src/` posteriors is untested;
  the two make different errors (destination-indexed vs edge-indexed emission). *Tested 17 Dec: no
  gain, see above.*
- **Spend quadrature where it pays.** Exodia reaches about 89% (exact) / 93% (MAE) of the
  per-particle Bayes ceiling on synthetic movies, and the remaining gap is attributed to per-track
  heterogeneity. A finer per-track grid on long tracks only, where the per-track estimate is well
  determined, is the one place left to gain. *Done in part: a finer 9×3×3 second-pass grid on all
  movies (M20/M26) is in Exodia-Max (+0.0001 exact).*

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
  `kloss` stay put. Round 3 did this for `D_anchor` only (stable to under 1%). *Tested 17 Dec:
  stable at 1 s, +5-16% at 5 s; see above.*
- **2D vs 3D agreement.** `--tier auto` uses the 2D rate model for N = 18 and C10. Where both run,
  large disagreement in decoded bonds or rates flags a movie to inspect. One data point so far:
  `JJR17E` (C10) gives `kon 0.0230 / kloss 0.0186` in 2D and `0.0248 / 0.0195` in 3D.
- **Check the truncation term on strided fits.** The correction is applied at the original frame
  interval on a strided likelihood, which is an approximation; a synthetic `dt = 0.2 s` movie with
  known `kloss` would show its size. *Tested 17 Dec on real C10: a true 1 s refit agrees with the
  production fit to within 0.5%.*

## 4. Regime identification on `test/`

- **Fit the top two hypotheses for low-confidence movies** and keep the higher likelihood instead
  of trusting the classifier. `PK0NP6` (`C04` 0.86 / `C12` 0.14) is the obvious case. *Exodia-Max's
  classifier now gives `PK0NP6` C04 at 0.96, and the condition consistency check sets it to cutting.*
- **Explain the uneven class counts.** Both classifiers assign 6 / 6 / 6 / 3 / 4 movies to
  `C04` / `C06` / `C09` / `C05` / `C12` instead of 5 each. If the test split is balanced, a
  constrained assignment (the Sinkhorn variant in `experiments/crazy_regime_sinkhorn.py`, 97.3%
  LOMO) would move the three marginal movies. *Done: Exodia-Max uses it (M25); 13 of 15 conditions
  now get exactly 5 test movies.*
- **Use Exodia's own active/inactive call as a cross-check on `C12`.** It decides from the movie's
  depletion signal, not from the label, and got both `kdig = 0` examples right. *Done in another
  form: Exodia-Max combines the per-movie calls within each condition (majority vote and Stouffer z,
  M26d) and corrected 6 movies.*

## 5. Safety before the freeze

- **Produce a fallback submission first.** *Done: the full Exodia run (16 Dec) and Exodia-Max are
  both validated 150-movie submissions; Exodia-Max was submitted.*
- **Compare the two engines on `data/`.** Where `src/` and Exodia both have a fit, large
  disagreement in a parameter is a cheap anomaly detector for either engine.
- **Find out why the `src.run_all` workers died** (`WinError 5` at spawn) before relying on an
  overnight run on the same machine.

## 6. Presentation

- **One figure of the gap to the ceiling:** rolling baseline, 1D HMM, Exodia, movie-level oracle,
  particle-level oracle. It makes the "89% of what is knowable" point in one picture
  (`experiments/figures/wild_bayes_ceiling.png` is a starting point). *Done in
  `presentation/index.html`, section 4.*
- **Lead with the forensic negatives.** No lipid rafts, no trail effect, no motion blur on C10,
  i.i.d. frame dropout: each is a modelling assumption defended with a number.
- **Show the conservative kinetics figure next to the tight-prior one**, and say which was tuned.
  *Done as a caveat next to the kinetics figure in `presentation/index.html`, section 5.*

## 7. After the hackathon

- **Move the Exodia numerics out of `experiments/`.** `pipeline/exodia.py` imports from
  `crazy_fused_hmm.py` and `crazy_phage_kdig.py`, which also pull in scikit-learn.
- **Re-score the `pipeline` v1 engine** after the truncation and phage-prior changes; its
  leaderboard numbers predate them.
