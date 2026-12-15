# Project plan — 2.11 Single-bond kinetics from particle diffusion

**Date:** 15 Dec 2026 · **Hackathon:** 15–17 Dec 2026 · **Author:** @Timur

This plan supersedes the approach sections of
[2.11 Single-bond kinetics hackathon plan.md](2.11%20Single-bond%20kinetics%20hackathon%20plan.md).
It keeps that document's physics, but reorders the work after running nine verification
experiments against the ground-truth splits. Three of those experiments contradict load-bearing
assumptions in the existing documents. Scripts are in `scratch/`.

---

## 1. Verification results that change the plan

| # | Claim in the existing docs | Verdict | Evidence |
|---|---|---|---|
| A | Bond inference is a hard but winnable modelling problem | **Information-limited** | Oracle-parameter HMM reaches only `share_exact` 0.47–0.54 |
| B | `kdig` is separated from `koff` by landing-rate decay `λ(t) = λ₀c(t)` | **Refuted** | The `kdig = 0` movie shows the *strongest* decay of the three |
| C | Depletion gives a usable per-movie `kdig` signal | **Yes — but via the bond-gain rate** | `kon·c` falls 17 % (≈10σ) in one movie, flat in another; `kloss` flat throughout |
| D | — (not addressed) | **New** | Scoring makes `kdig` a binary call worth 1.9 log-units |
| E | Pool replicates within `condition_id` | **Only for rates** | `D_anchor` varies 1.6–2.1× *within* every condition tested |
| F | Multi-step jumps make sub-frame mixing a core problem | **Mild at Δt = 1 s** | 2.4–9.2 % of steps carry a transition |
| G | The `D_body` correction fixes a 13–25 % `D_anchor` bias | **Confirmed** | Mean abs log₁₀ error 0.134 → 0.065 |
| H | Runtime over 150 movies is a risk | **Not a risk** | 0.76 GB total, 77 k tracks |

### A. Bond inference is information-limited — the ceiling is near 0.5, not 0.85

I gave an HMM every possible advantage: the true `D(k)` table and the true rates measured
*from the ground-truth bond labels*, the correct landing prior (`k = 1`), the exact absorbing
exit at `k = 0`, right-censoring handled, and transitions via `expm(QΔt)`. It then labelled
frames from positions alone (`scratch/ceiling_hmm.py`):

| Movie | Condition | Oracle HMM `share_exact` | `mean_abs_err` |
|---|---|---:|---:|
| `8PXAOX` | C09 | **0.468** | 0.609 |
| `BWPU3Z` | C12 | **0.500** | 0.550 |
| `9HV39E` | C06 | **0.544** | 0.500 |

Against two trivial baselines (`scratch/ceiling_check.py`):

| Method | `8PXAOX` | `BWPU3Z` | `9HV39E` |
|---|---:|---:|---:|
| Predict the movie's modal `k` | 0.298 | 0.303 | 0.305 |
| 31-frame rolling-variance MAP (~20 lines) | 0.413 | 0.442 | 0.488 |
| **Oracle-parameter HMM** | **0.468** | **0.500** | **0.544** |

The reason is a direct clash of two measured numbers. The companion document derives that
separating `k` from `k+1` needs roughly `8(k+r)²` frames inside one constant-`k` dwell — about
80 frames for `k = 3` vs `4`, about 220 for `k = 5` vs `6`. The actual median constant-`k` run is
**7 frames** (`8PXAOX`), **27** (`BWPU3Z`), **11** (`9HV39E`); 63 % of runs in `8PXAOX` are
≤ 10 frames. Local step variance therefore carries far less than one bit per dwell, and the
posterior is dominated by the kinetic prior. That is exactly why a 31-frame window beats an
11-frame one even though true runs are 7 frames long — oversmoothing toward the marginal helps.

**Consequence.** The refinements that the existing plan treats as the core contribution — the
per-track random effect `sᵢ`, Berglund lag-1 correlation, state-dependent wobble — sit on top of
0.47–0.54, not on top of 0.30. They are worth single-digit percentage points each. The honest
target is **0.55–0.62**, reached by: a correct kinetic prior, correct boundary conditions, and
*posterior-mean rounding rather than Viterbi* (the metric is per-frame exact match plus MAE, so
marginal MAP is the right decoder — Viterbi optimises the wrong loss).

> My oracle emission was deliberately simple (isotropic Gaussian step, no lag-1 term, no `sᵢ`),
> so 0.47–0.54 is a *lower bound on the ceiling*, not the ceiling itself. The ordering of
> effort is what matters: the simple pipeline captures most of the available signal.

### B. The proposed `kdig` identifiability route is refuted on ground truth

Both documents propose separating `kdig` from `koff` by fitting the decay of the landing rate,
`λ_land(t) = λ₀ c(t)`. Measured on the three movies where the true rates are known
(`scratch/check2.py`, landings per 600 s bin):

| Movie | true `kdig` | landings per bin | `Q4/Q1` | Poisson SE |
|---|---:|---|---:|---:|
| `SAUJ7P` | 0.0112 | 175 156 194 147 168 160 | 0.914 | ±0.109 |
| `FZKVZK` | **0.0000** | 51 54 47 34 43 31 | **0.608** | ±0.228 |
| `X6BIQ3` | 0.0077 | 129 105 111 130 111 141 | **1.093** | ±0.122 |

The catalytically **inactive** movie shows the steepest apparent depletion, and one active movie
shows landing rates going *up*. The signal is anti-correlated with the quantity it is supposed
to measure, and the Poisson noise alone (±0.11–0.23) is comparable to the effect being claimed.

The confound is mechanistic and the documents miss it: the landing rate falls not only because
LPS is consumed but because **particles leave solution and accumulate on the surface**. That
accumulation is strongest exactly where dwell times are longest — which is `C12`, the `kdig = 0`
condition (median dwell 1413 s). The two effects are aliased, and in this dataset they point the
same way. The aggregate `Q4/Q1` numbers in the hydrodynamics review (0.63–0.70 in high-
concentration conditions vs 1.02 in C12) are consistent with *concentration*, i.e. with
accumulation, not with cleavage.

### C. The right replacement signal is the bond-gain rate, and it is precise

> A labelling caution that applies to this whole section: true rates are known **only** for the
> three `examples_kinetics/` movies. The three `examples_bonds/` movies carry bond labels but no
> rates, and by finding E parameters vary *within* a condition — so I cannot assume `9HV39E`
> inherits `X6BIQ3`'s `kdig = 0.0077`, or that `BWPU3Z` inherits `FZKVZK`'s `kdig = 0`. Their
> true `kdig` values are unknown. (An earlier draft of this document made that assumption; the
> numbers below are reported without it.)

Rather than the landing rate (B), measure the quantity the model actually says is proportional
to `c(t)`: the **per-site bond-gain rate**, from ground-truth bonds
(`scratch/check_depletion_oracle.py`):

```
kon·c(t)  =  (# gain events in bin) / Σ_frames (N − k)·Δt
kloss     =  (# loss events in bin) / Σ_frames  k·Δt
```

| Movie | `kon·c` across six 600 s bins | last/first | `kloss` last/first |
|---|---|---:|---:|
| `8PXAOX` (C09) | .01875 .01740 .01843 .01738 .01685 .01558 | **0.831** | 1.012 |
| `BWPU3Z` (C12) | .00813 .00700 .00740 .00708 .00730 .00734 | 0.903 (±0.07) | 1.059 |
| `9HV39E` (C06) | .01023 .01035 .01047 .01022 .01003 .01021 | **0.999** | 1.007 |

Three things follow, and together they rewrite the `kdig` strategy:

1. **The signal is precise.** Standard errors are 0.0002–0.0006, so `8PXAOX`'s 17 % decline is
   roughly a 10σ effect, and `9HV39E`'s flatness is a genuine null, not a noisy one. Compare the
   landing-rate route (B), where Poisson noise alone was ±0.11–0.23. This statistic is an order
   of magnitude better conditioned.
2. **The model structure checks out.** `kloss` is flat to within 1–6 % in all three movies,
   exactly as required — bond loss has no `c` dependence, while bond gain does. That is a real
   validation of the mass-balance picture, obtained for free.
3. **Depletion genuinely differs between movies in the same nominal regime.** `9HV39E` shows no
   depletion at all while `8PXAOX` shows 17 %. Under a shared `M_LPS,0` these two movies have
   comparable total bound-bond loads, so this is further evidence for per-movie parameters (E).

**Consequence — the design changes.** The `kdig` estimator should be built on the bond-gain
rate, not on landing rates (B) and not on the post-landing valency window
(`scratch/check4.py`, −10.9 % / −0.4 % / +10.2 %, which is the same signal measured ~10× more
noisily). Two caveats keep this honest:

- It needs **expected** gain counts from the HMM posterior, not counts of hard-decoded
  transitions. At ~0.5 frame accuracy, hard decoding will manufacture spurious transitions. This
  is precisely what the Van Loan / Minin–Suchard augmented-`expm` sufficient statistics give
  (§4.2) — the two halves of the plan connect here.
- Converting a measured decline in `c(t)` into `kdig` still requires the LPS pool scale
  `M_LPS,0`, calibrated from only three movies under the assumption `M_LPS,0 ∝ rel_lps_conc`.
  Given E, that assumption carries real uncertainty, and it is the remaining weak link.

### D. The scoring function makes `kdig` a binary decision (new)

`score.py` uses mean absolute log₁₀ error with a floor `EPS = 1e-4` for rates. Verified
numerically:

| Situation | cost |
|---|---:|
| true 0, predict 0 | 0.000 |
| true 0, predict 1e-4 | 0.301 |
| **true 0, predict 0.008** | **1.908** |
| **true 0.008, predict 0** | **1.908** |
| true 0.008, predict 2× off | 0.296 |
| true 0.008, predict 10× off | 0.954 |

Getting the zero/non-zero call wrong costs **6.4× more than being a factor of two off** on an
active value. And hedging does not help: for a 50/50 belief the expected cost is *exactly flat*
at 0.954 for every prediction between the two candidates (the loss is piecewise linear in
log p). There is no safe middle.

**Consequence.** Spend effort on a reliable "is `kdig` zero?" classifier, not on precision in
`kdig`'s value. Among the 15 conditions, `C04`, `C09` and `C12` share *identical* known settings
(9NA, N = 6, conc 1.0/1.0, Δt = 1 s, standard) and differ only in hidden kinetics — `C12` is the
inactive mutant. Telling those three apart in `test/` is precisely where this score lives.

Good news: they separate cleanly on a cheap statistic. The **share of right-censored tracks**
(`scratch/check_within_condition.py`) gives C04 **0.641 ± 0.081**, C09 **0.203 ± 0.107**,
C12 **0.783 ± 0.070** — far better than median dwell (270/302/254 s, overlapping), which is
itself biased by the censoring it ignores.

### E. Parameters are per-movie, not per-condition

Tempting shortcut: classify each movie into one of 15 conditions and emit that condition's
parameters. Refuted for `D_anchor` (`scratch/check_percond_params.py`) — within-condition spread:

| Condition | estimated `D_anchor` across its 5 movies | CV | max/min |
|---|---|---:|---:|
| C04 | 0.374 0.339 0.350 0.349 0.370 | 0.038 | 1.11 |
| C09 | 0.389 0.357 0.498 0.476 0.702 | 0.249 | **1.97** |
| C12 | 0.599 0.512 0.318 0.380 0.353 | 0.245 | 1.88 |
| C06 | 0.581 0.485 0.638 0.592 0.350 | 0.194 | 1.82 |
| C13 | 0.447 0.600 0.467 0.676 0.915 | 0.273 | **2.05** |
| C15 | 0.481 0.458 0.728 0.451 0.582 | 0.195 | 1.61 |

C15's five movies all have `label_fraction = 1.0` and near-zero censoring, yet still span 1.6×,
so this is not a visibility or censoring artifact. `D_anchor` must be estimated **per movie**.
Condition-level pooling stays, but only as a shrinkage prior for the rates — above all `kdig`.

A caution this exposes: part of the spread *is* estimator artifact. The track-end heuristic
(first/last steps ≈ `k = 1`) breaks down when most tracks never exit — `C04`, `C08` and `C12`
are 60–85 % censored, so their "last steps" sit at equilibrium valency, not at `k = 1`, biasing
`D_anchor` low. The HMM is needed specifically for the high-censoring conditions.

### F. Sub-frame time aggregation is mild at Δt = 1 s

Share of steps that contain a bond change (`scratch/check4.py`): `8PXAOX` 9.2 %, `BWPU3Z` 2.4 %,
`9HV39E` 6.2 %; multi-step (`|Δk| ≥ 2`) 0.21 %, 0.01 %, 0.09 %. Frames adjacent to a transition —
i.e. with a genuinely time-averaged emission — are 17.5 %, 4.8 %, 11.9 %.

So `expm(QΔt)` is the right transition model, but the *emission* mixing it implies is a
second-order correction at Δt = 1 s. It becomes first-order only for **C11 (Δt = 5 s)**, where
the rate of transition-carrying steps rises roughly fivefold, and is negligible for
**C10 (Δt = 0.2 s)**. Budget the sub-frame emission work for C11 alone — 5 of 75 test movies.

### G. The `D_body` correction is real and nearly free

With `D_body = 2.13` (9NA) / `3.09` (P22) and `D_anchor = (1/D(1) − 1/D_body)⁻¹`
(`scratch/check_danchor.py`), scored exactly as `score.py` does:

| Movie | true | naive `D(1)` | corrected | naive err | corrected err |
|---|---:|---:|---:|---:|---:|
| `SAUJ7P` | 0.6676 | 0.5301 | 0.7058 | 0.100 | **0.024** |
| `FZKVZK` | 0.6075 | 0.3745 | 0.4544 | 0.210 | **0.126** |
| `X6BIQ3` | 0.4013 | 0.3248 | 0.3629 | 0.092 | **0.044** |

Mean abs log₁₀ error **0.134 → 0.065** from a 30-line estimator. `FZKVZK` remains worst — it is
the heavily censored C12 movie, per E.

### H. Environment

0.38 GB `data/` + 0.38 GB `test/`, ~77 k tracks, ~38 M rows. Compute is not a bottleneck; the
"runtime risk" in the existing plan is overstated, provided forward–backward is batched by track
length rather than looped in Python. **But: PyTorch is not installed** (Python 3.13 has
pandas + pyarrow, 3.12 has numpy/scipy but no pyarrow). GPU is an RTX 4050 Laptop, 6 GB. Budget
30 minutes for the CUDA PyTorch install *before* Day 2, or the neural deliverable is at risk.

---

## 2. Where the points actually are

Two independent scores. Rough value of each lever, given the above:

| Lever | Metric | Realistic gain | Cost |
|---|---|---|---|
| Correct kinetic prior + boundaries + marginal-MAP decoding | bonds | 0.30 → ~0.50 | half a day |
| `sᵢ` random effect, Berglund lag-1, wobble | bonds | ~+0.02–0.05 | half a day |
| Neural segmenter / CRF | bonds | ~+0.02–0.05, uncertain | a day |
| `D_body` correction | `D_anchor` | 0.134 → 0.065 | 30 min |
| HMM-based `D_anchor` on censored movies | `D_anchor` | 0.065 → ~0.04 | folded into HMM |
| `kon`, `kloss = koff + kdig` from the HMM | `kon`, `koff` | well identified | folded into HMM |
| **`kdig` zero/non-zero classification** | `kdig` | **up to 1.9 per misclassified movie** | half a day |

The last row is the largest single number on the page, and it is the one the existing plan
addresses with a method that does not work (B). Reallocate accordingly: the replacement — the
posterior-expected bond-gain rate per time bin (C) — is both better conditioned and already
a by-product of the HMM's E-step, so it costs almost nothing once the engine exists.

---

## 3. Assessment of the techniques proposed in the three documents

| Technique | Verdict | Reasoning |
|---|---|---|
| Additive drag law `D(k) = (1/D_body + k/D_anchor)⁻¹` | **Keep — strongest result in the docs** | 0.34–1.29 % RMS fit; halves `D_anchor` error (G) |
| Continuous-time generator, `expm(Q(c(t))Δt)` | **Keep** | Correct and cheap; essential for C11 |
| Landing prior `π₀ = δ_{k,1}` + absorbing exit + censoring | **Keep — high value per line** | Boundaries carry real information when dwells are short (A) |
| Per-track random effect `sᵢ` (Gauss–Hermite) | **Keep, demote to Day 2** | Real effect (σ_lnD ≈ 0.135) but incremental on a 0.5 ceiling |
| Berglund lag-1 correlated likelihood | **Keep, demote** | Matters for C05 (high noise) and C10 (Δt = 0.2 s); ~2 of 15 conditions |
| State-dependent wobble `σ_app(k)` | **Demote** | Evidence is a ~3σ bump at `k = 1` in two movies |
| Global mass-balance ODE driven by **landing rate** | **Drop the landing-rate term** | Refuted (B); confounded by surface accumulation |
| Global mass-balance ODE driven by the **bond-gain rate** | **Keep — this is the replacement** | ≈10σ depletion signal with `kloss` flat as a built-in control (C); falls out of the HMM E-step |
| Global mass-balance ODE driven by **post-landing valency** | **Keep as a cheap cross-check only** | Same signal, ~10× noisier (C) |
| Calibrating `M_LPS,0` on `examples_kinetics/` | **Keep — now the weakest link** | Three movies, one per condition, under `M_LPS,0 ∝ rel_lps_conc`; per-movie variation (E) makes this the main residual uncertainty in `kdig` |
| Unsupervised regime ID for `test/` (N, phage, noise) | **Keep — promote** | Needed, and `share_cens` solves the hard C04/C09/C12 case (D) |
| Condition-profile shrinkage / Empirical Bayes | **Keep for rates only** | Refuted for `D_anchor` (E) |
| Physics-guided 1D dilated ResNet / BiGRU **with a per-frame softmax over `k`** | **Redesign** | A softmax has no notion of state order, and our states are a strictly ordered ladder with 1/k-shrinking gaps. Use the **STEP pattern** instead: regress continuous `D(t)`, then quantise onto the ladder with a 1D Viterbi (§4.6). Still a Day-2 stretch; still blocked on a missing PyTorch install (H) |
| **ExTrack as the external baseline** | **Add** | Published noisy multi-state diffusion MLE that integrates over all state sequences; gives a defensible comparison point neither existing document mentions |
| Differentiable birth–death CRF layer | **Drop for this hackathon** | Highest-ceiling idea in the docs, but the ceiling is the problem |
| Summary-statistic NPE / SBI for parameters | **Keep — promote for `kdig`** | Best available tool for a weak, bias-prone signal; gives calibrated uncertainty |
| Set Transformer / DeepSets over movies | **Drop** | Hand-built movie summaries are sufficient at this data scale |
| vbSPT / SMAUG / saSPT (unconstrained BNP) | **Drop — agree with the docs** | Wrong inductive bias for an integer ladder with random effects |
| NGSolve 2D Brinkman FEM | **Stay dropped — agree** | The dipolar-trace-cancellation argument settles it analytically |
| MAGIK / GNNs | **Drop — agree** | Tracks are pre-linked; no local particle interaction |

The physics in the hydrodynamics review is the most valuable asset in the three documents and
survives verification intact. What does not survive is the statistical identifiability story
built on top of it.

---

## 4. Literature survey: what else is out there

The three existing documents cover the SPT/ML frontier well (Berglund, CVE, vbSPT, saSPT, AnDi 1
and 2, DeepSPT, U-LFormer, BayesFlow, MAGIK). Rather than repeat that, this section covers what
they **miss**, which is concentrated in three places: the ion-channel literature on time
aggregation, the statistics of continuous-time Markov chains observed intermittently, and
several fields outside biophysics that have solved structurally identical problems.

### 4.1 The missing field: ion-channel kinetics and missed events

Our difficulty A — dwells of 7–27 frames, with 2–9 % of frames straddling a transition — is the
**time-interval omission** problem, studied exhaustively in single-channel electrophysiology
since the 1980s. The existing documents do not cite it at all.

| Method | Reference | Relevance |
|---|---|---|
| Exact missed-events correction | Colquhoun & Hawkes, *Phil Trans R Soc B* (1982); Hawkes, Jalali & Colquhoun, *Phil Trans R Soc A* (1990) | Canonical theory of apparent dwell-time densities under a dead time; tells us how much our apparent dwells are inflated and how rates are biased. Full exact likelihood is > 2 days of work |
| First-order correction | Blatz & Magleby (1986) | Hours of work; probably sufficient at Δt = 1 s |
| **Corrected rate matrix (MIL)** | Qin, Auerbach & Sachs, *Biophys J* 70:264–280 (1996) | **Best value here:** fit a naive HMM, then map apparent rates back to true rates through a dead-time-corrected Q. A one-function fix |
| Direct-optimisation HMM at low SNR | Qin, Auerbach & Sachs, *Biophys J* (2000), two papers | Explicitly targets SNR too low for conventional analysis, with correlated noise — our regime exactly |
| Bayesian version with exact correction | Epstein, Calderhead, Girolami & Sivilotti, *Biophys J* (2016) | Template if posteriors over rates are wanted; code public |

### 4.2 The missing statistics: intermittently observed CTMCs

| Method | Reference | Relevance |
|---|---|---|
| **Augmented-generator matrix exponentials** | Van Loan, *IEEE TAC* 23(3):395–404 (1978); Minin & Suchard, *J Math Biol* 56:391–412 (2008); Hobolth & Jensen, *J Appl Prob* 48(4) (2011) | Joint transform of (end state, occupation times) as a *single* `expm` of an augmented generator. Yields both the moments of the sub-frame integrated diffusivity and the exact EM sufficient statistics (expected time in each `k`, expected jump counts). See §4.5 |
| **Integrated continuous-time HMMs** | Blackwell, arXiv:1807.11907 | Each observation depends on the latent state across the *whole* interval, not at the sampling instant — a general statement of precisely our emission structure, from movement ecology. (Preprint; no journal version found) |
| Rao–Teh uniformization MCMC | Rao & Teh, *JMLR* 14:3295–3320 (2013) | Samples the continuous-time path *between* frames, so sub-frame transitions are imputed exactly; rate updates then become conjugate Gamma draws |
| Exact inference for switching diffusions | Stumpf-Fétizon, Łatuszyński, Palczewski & Roberts, arXiv:2502.09126 (2025) | The most current reference for "discretely observed switching diffusion". Preprint |
| Variational switching diffusions | Köhs, Alt & Koeppl, arXiv:2109.14492; Opper, Ruttor & Sanguinetti (NIPS 2010) | Fast deterministic alternative to MCMC |
| **Panel-observed multi-state models (`msm`)** | Jackson, *J Stat Softw* 38(8) (2011); Jackson et al., *The Statistician* 52(2):193–209 (2003) | Production-grade treatment of intermittent observation, **exactly-observed absorption times, and right-censored states** — our difficulties A and E in one likelihood. Its likelihood section is the cleanest available exposition of the likelihood we need to write, and it is a free cross-check on simulated data |
| Finite-window dwell-time correction | `multi_locus_analysis` (Beltran/Spakowitz) | Undoes the observation window's bias toward short dwells. Derivation is unpublished — verify by simulation before trusting |
| Hierarchically coupled HMMs (ebFRET) | van de Meent, Bronson, Wiggins & Gonzalez, ICML 2013 / *Biophys J* (2014) | Empirical Bayes sharing kinetic hyperparameters across an ensemble of short traces — the principled version of our "pool the 5 replicates per condition" |

### 4.3 The missing identifiability literature: depletion of a shared resource

Our `kdig`/`koff` problem (B, C) is "two mechanisms produce the same observable transition, and
only consumption of a shared pool separates them". Several fields have solved this.

| Field | Method | Relevance |
|---|---|---|
| **Fisheries** | **Leslie–DeLury depletion estimators** — Leslie & Davis (1939); DeLury, *Biometrics* (1947); Seber, *Estimation of Animal Abundance*; R `FSA::depletion()` | Regress catch-per-unit-effort on **cumulative removals**; slope gives catchability, intercept the initial stock. Maps directly: `koff` is reversible (consumes nothing), `kdig` is a removal from the LPS pool. A closed-form, assumption-light first estimate of the split |
| **Epidemiology** | Fintzi, Cui, Wakefield & Minin, *JCGS* (2017); Touloupou et al. (2020) coupled HMM | `c(t)` is the susceptible pool, `kon·(N−k)·c(t)` is the force of infection. The **coupled-HMM** recipe — discretise and couple individual chains through an aggregate — is the most directly transferable |
| **Stochastic chemical kinetics** | Golightly & Wilkinson (2011); Golightly & Henderson, arXiv:1401.4369 | Particle MCMC for partially observed Markov jump processes; **delayed acceptance with a linear-noise-approximation surrogate** is the right way to make a global-`c(t)` particle filter affordable |
| **Point processes** | Hawkes with inhibition — Bonnet et al., arXiv:2205.04107; identifiability confounding, Kang arXiv:2603.05938 | Cautionary: the closest formal study of two mechanisms producing the same observable rate change, and of when they are *not* separable |
| **Interacting particles** | Sharrock, Kantas, Parpas & Pavliotis, arXiv:2106.13751 | Formal McKean–Vlasov template for trajectories coupled only through a population quantity. Note: assumes *non-consumptive* mean-field coupling, so the fisheries and epidemic analogues are the better transfers |

### 4.4 The missing count-estimation literature

| Method | Reference | Relevance |
|---|---|---|
| **Bayesian step counting at SNR ≈ 0.1** | Tsekouras, Custer, Jashnsaz, Walter & Pressé, *Mol Biol Cell* (2016) | Closest match in spirit: integer count, **noise modelled as growing with the count** so the high-count regime is not overfitted, ≥ 50 steps at SNR ≈ 0.1. That discipline is exactly what our 1/k-shrinking level spacing needs |
| Integer copy-number HMMs | HMMcopy (Shah et al., *Bioinformatics* 2006); `hsegHMM` | Genomics routinely recovers integer states through a **nonlinear compressive map** from integer to observable — our 1/k problem. Their stock tricks (strong near-diagonal transition priors, a jointly estimated global scale nuisance, robust *t* emissions) are a few lines each |
| Hidden birth–death count | arXiv:2303.00531 (2023) | Baum–Welch for a tridiagonal hidden birth–death chain; reports **numerical instability in standard HMM routines from the zeros in the transition matrix**. Read before debugging NaNs on our `k = 0..18` chain |
| Diffusive-state spectra from short tracks | Heckert et al., *eLife* 11:e70169 (2022) | Useful as a *diagnostic*: does the posterior `D` spectrum show 6 bumps or a smear? |

### 4.5 Four transplants worth betting on

Ranked by value × implementability.

1. **Augmented-generator matrix exponential for the time-aggregated emission.** Over one frame
   the displacement variance is `2∫₀^Δt D(k_u)du`, not `2D(k)Δt`. The joint transform of the end
   state and the integrated diffusivity is a single matrix exponential of the augmented generator
   `Q − s·diag(D)`. **Caveat I checked and the agent's summary glossed:** this gives the *Laplace
   transform* of the integrated variance, and the 2D Gaussian density is not itself a Laplace
   transform in `V`, so it is not a literal drop-in emission. Two honest routes: (a) take the
   first 2–3 moments of `V` from Van Loan augmentation and moment-match a small discrete scale
   mixture; or (b) simply refine the chain to `Δt/m` sub-steps and marginalise. Route (b) is
   15 minutes of work and exact to ~1 % at `m = 5`. **Do (b) for C11 first; (a) only if it pays.**
   The same augmentation gives the EM sufficient statistics for free, which *is* a clean win.
2. **Leslie–DeLury depletion regression**, applied to the aggregate bond-loss rate against
   cumulative digestion events. Closed-form, no simulator, an afternoon's work, and it gives both
   a sanity check and an initialisation for the expensive joint fit. Nobody in SPT uses it
   because nobody in SPT reads fisheries journals.
3. **Rao–Blackwellised particle filter / IMM from target tracking** — Blom & Bar-Shalom,
   *IEEE TAC* (1988); Doucet, Gordon & Krishnamurthy, *IEEE TSP* (2001). Our model *is* a jump
   Markov linear system: conditional on the discrete mode path the position dynamics are exactly
   linear-Gaussian, so the continuous part can be Kalman-filtered analytically and only the
   integer `k` particle-filtered. The variance reduction is precisely what an SNR < 1 problem
   needs, and the global `c(t)` composes as one extra shared dimension.
4. **Kim–Shephard–Chib mixture trick from econometrics** — Kim, Shephard & Chib,
   *Rev Econ Stud* 65:361–393 (1998); Omori et al., *J Econometrics* (2007). Take logs of squared
   per-frame displacements: the chi-square emission becomes *additive* log-chi-square noise,
   which a 7–10 component Gaussian mixture renders conditionally linear-Gaussian. The whole model
   then collapses to a conditionally Gaussian state-space model where forward-filtering
   backward-sampling over `k` is exact and fast, with importance reweighting to remove the
   approximation error. Cheap, and essentially unheard of in biophysics.

### 4.6 Recent SPT and virus-binding work the documents miss

| Item | Reference | Why it matters |
|---|---|---|
| **ExTrack** | Simon, Tinevez & van Teeffelen, *J Cell Biol* 222(5):e202208059 (2023) | **The strongest non-deep-learning baseline available, and absent from both reviews.** Multi-state Markovian diffusion MLE that *integrates over all state sequences* (not Viterbi) under explicit localisation noise, returning per-timepoint state probabilities. Python + TrackMate. Use it as the comparison point |
| **STEP** | Requena et al., *Biophys J* (2023), arXiv:2302.00410 | **Changes the neural design.** Regresses `D` as a *continuous* value at every timepoint, explicitly to avoid a pre-specified discrete state set. For us: regress `D(t)`, then quantise onto the integer ladder with a cheap 1D Viterbi. This sidesteps the "> 6 ordered classes" failure mode — a softmax has no notion of state order; our ladder is entirely ordinal |
| **Stochastic tethering HMM** | Federbush, Moscovich & Bar-Sinai, *Phys Rev E* 109:034129 (2024) | Our `k = 0 ↔ 1` case solved properly, with confinement area as an explicit parameter. **MIT-licensed code** at `github.com/ybs-lab/diffusion-with-tethering`. Their alternating-maximisation scheme is reported insensitive to initialisation — valuable, since multi-state diffusion HMMs are notoriously initialisation-dependent. Limitation to fix: 2 states, constant rates |
| **Adhesion-cluster master equation** | Erdmann & Schwarz, *J Chem Phys* 121:8997–9017 (2004) | Our latent process, already written down and analysed: birth–death on the number of closed bonds with `g_k ∝ (N−k)k_on`, `r_k = k·k_off`. **Nobody has inverted it from trajectory data.** Pairing it as the latent prior with a `D(k)` emission is a clean novelty claim |
| Two-state identifiability limits | Clarkson & Ambjörnsson, *J Phys A* (2025) | Analytic error bars for how close two `D` values can be before they are inseparable — the formal version of our finding A |
| Fast GMM segmentation | El Korde et al., bioRxiv 2025, doi 10.1101/2025.06.05.658053 | Optimised Gaussian filter + GMM; orders of magnitude cheaper than HMM. A good warm-start for the HMM, and its "optimal filter width" is exactly our bias/variance tradeoff |
| State-number selection | aTrack — Simon et al., *eLife* 13:RP99347 (2026) | Infers the most likely number of motion states across a set of tracks; reusable for the N = 6 vs 18 decision |
| Sim-to-real for SPT | Wang, Zhang & Huang, arXiv:2512.08510 (Dec 2025) | Wavelet-scalogram representation that learns from scarce *experimental* trajectories, beating simulation-trained baselines. The only concrete remedy found for the sim-to-real risk in our Day-2 plan |
| Multivalency ≠ monotone `D(k)` | Bartoš, Lund & Vácha, *Soft Matter* 21(2):179–185 (2025) | At fixed total affinity, higher valency can *increase* diffusion depending on ligand geometry. A caution against assuming the ladder a priori — though our data settles it empirically (0.34–1.29 % fit) |
| 2D burnt-bridge ratchets are diffusive | Korosec, Zuckermann & Forde, arXiv:1806.07993 | Polyvalent BBRs are near-ballistic on 1D tracks but **near-diffusive in 2D** — independent support for the documents' conclusion that no local ratchet operates here |
| Apparent superballistic artifacts | Korosec, Sivak & Forde, arXiv:2005.03839 (2020) | Time-varying detachment bias manufactures anomalous MSD exponents with no motor present. Relevant: `kdig` *does* make detachment drift over a track's lifetime |
| Our experimental source | Borges, Pace, Conca, Bröker, Chiantia, Bally & Barbirz, Viruses 2026 (conference abstract) | TIRF SPT of 9NA on LPS-SLBs — the people generating this data. Worth asking the organisers whether a fuller preprint exists |
| Prior-setting review | Bhatia et al., arXiv:2611.09696 (Nov 2026) | Tabulated binding constants and enzymatic activities for HA/NA, and argues receptor destruction breaks detailed balance so non-equilibrium treatment is mandatory. Three weeks old |

### 4.7 Where the problem genuinely looks novel

Four searches came back empty, which is itself the result:

1. **No one has fitted a cleavage rate to tracking data.** The receptor-destroying-virus field is
   theory-heavy and inference-light; the 2025 review (Liu, de Vries & de Haan, *npj Viruses*
   3(1):59) says so explicitly. This is the strongest claim available.
   ⚠ **Check before claiming it:** Agarwal, Oster, Veytsman, Huber & Fletcher, bioRxiv Sept 2026
   (doi 10.64898/2026.09.03.749308) combines theory, simulation and single-virus tracking on
   reconstituted glycan membranes. Read it and determine whether they *fit* a cleavage rate or
   only simulate one — our differentiator depends on the answer. Abstract-only so far.
2. **No published pipeline infers an integer bond count** besides Block/Zhdanov/Höök (2016), and
   that one only resolves the `D` histogram peaks *after discarding particles whose tether count
   changed during observation* — i.e. it sidesteps our central difficulty rather than solving it.
3. **No simulation-trained segmenter for a large, ordered state ladder** exists.
4. **No public benchmark** targets valency or bond-number inference from tracks. Releasing the
   simulator plus a labelled `k`-ladder benchmark would be the first, and is cheap given that the
   simulator is on the Day-1 critical path anyway.

Plus the two gaps from §4.5: combining an integrated-occupancy emission with the physical `D(k)`
law, and inference for particles coupled through a **depleting** shared resource (McKean–Vlasov
theory assumes non-consumptive coupling). The latter is exactly what the refuted route (B) hit.

> One correction to a claim that circulated during this review: the Erdmann–Schwarz structure is
> sometimes summarised as "`k` can only change by ±1 per frame". That is true of the *generator*,
> not of the *frame-to-frame* transition matrix — `exp(QΔt)` is dense. I measured `|Δk| ≥ 2` in
> 0.21 % of steps at Δt = 1 s, and it will be far more common at Δt = 5 s (C11). Forward–backward
> is therefore O(N²) per step, not O(N); with N ≤ 19 that is irrelevant to runtime, but assuming
> a tridiagonal transition matrix would be a real modelling error.
>
> A second check: both existing documents cite Müller et al. correctly as *Nano Lett.* 19(3):
> 1875–1882 (2019). A suggestion arose during review that this was miscited as *Angew. Chem.*
> 2025; it is not present in the repository, and no change is needed.


---

## 5. Revised plan and timeline

Two working days. The ordering principle: **secure the floor before chasing the ceiling.** Every
block below ends with a number from `score.py`, so there is always a submittable artefact.

| Block | Work | Done when |
|---|---|---|
| **Day 1, 09:00–10:30**<br>Floor | `io.py` (batched parquet → per-movie arrays), `features.py` (CVE `D̂`, σ̂_app, `share_cens`, landing histogram, post-landing valency curve). Submit the **31-frame rolling-variance MAP** for bonds and the **`D_body`-corrected `D_anchor`** for params, over all 150 movies. | A complete, valid submission exists on disk, scored. Expected ≈ 0.44 bonds, ≈ 0.07 `D_anchor`. |
| **Day 1, 10:30–14:00**<br>Core engine | Vectorised forward–backward: `D(k)` from the additive law, `expm(Q(c)Δt)`, landing prior, absorbing exit, right-censoring. **Decode by marginal posterior mean, rounded** — not Viterbi. EM for `kon`, `kloss`, `D_anchor` per movie, with the E-step sufficient statistics from the Van Loan augmented `expm` (§4.2). Read the `msm` likelihood write-up first — it is the same likelihood, already derived. | Beats the rolling baseline on `examples_bonds/`; target ≥ 0.50. `D_anchor` ≤ 0.05 on `examples_kinetics/`. |
| **Day 1, 14:00–16:00**<br>The real problem | `kdig` module, in this order: (i) **posterior-expected bond-gain rate per 600 s bin** (C) — `E[gains]/Σ(N−k)Δt` from the E-step, plus the `kloss`-is-flat check as a built-in model diagnostic; (ii) **Leslie–DeLury depletion regression** (§4.5.2) as a closed-form cross-check and initialisation; (iii) couple to `c(t)` with `M_LPS,0` calibrated on the three known movies; (iv) **binary `kdig ≈ 0` classifier**. **First validate that inferred gain counts reproduce the oracle ratios 0.831 / 0.903 / 0.999** — if hard-decoding noise swamps them, that is the finding. | Inferred `kon·c` decline tracks the oracle within ~0.05; C04/C09/C12 separated above chance. |
| **Day 1, 16:00–18:00**<br>Hidden metadata | `test/` regime ID: phage (`D_body` bimodality), N ∈ {6,18} (marginal likelihood), noise (σ̂_app), then soft-match to the 15 `data/` condition profiles. Validate by **LOMO-CV on `data/` with `condition_id` masked**. | Condition recovered well above chance; confusion matrix plotted. Full `data/` + `test/` submission regenerated. |
| **Day 1, evening** | Install CUDA PyTorch. Build the Gillespie simulator; check it reproduces `D(k)`, run-length distribution, transition-step share, excess kurtosis, censoring share. Skim the Agarwal/Fletcher bioRxiv (§4.7) to confirm the `kdig` novelty claim still stands. | Simulator matches `examples_bonds/` on all five diagnostics. |
| **Day 2, 09:00–12:00**<br>Refinements | Add `sᵢ` random effect (Gauss–Hermite) and Berglund lag-1 to the HMM. **Sub-step refinement (`Δt/5`) for C11 only** (§4.5.1 route b). Optional: MIL dead-time-corrected `Q` (Qin 1996) to debias rates. Ablation table: vanilla → +`D_body` → +boundaries → +`sᵢ` → +lag-1 → +sub-step. | Each ingredient's contribution measured, not assumed. |
| **Day 2, 12:00–15:00**<br>Parameters | Summary-statistic NPE on simulated movies to debias and put calibrated intervals on `(kon, koff, kdig, D_anchor)`; SBC check. Empirical-Bayes shrinkage of `kdig` toward the condition estimate. | Posteriors calibrated; `kdig = 0` shows as posterior mass at the floor. |
| **Day 2, 15:00–17:00**<br>Stretch | **STEP-style** net on simulated tracks: regress continuous `D(t)` per frame, then quantise onto the ladder by 1D Viterbi (§4.6) — not a per-frame softmax over `k`. Ensemble with the HMM. **Keep only if it beats the HMM on `examples_bonds/`.** | Measured head-to-head, or dropped without regret. |
| **Day 2, 17:00–19:00** | Freeze submission. Run-all script, README, slides. | Repo runs end to end from a clean checkout. |

**Hard rule:** the Day-1 16:00 submission is the fallback. Nothing after it may be merged
without a `score.py` number showing it is better.

### What to show in the presentation

1. **The ceiling plot.** Oracle-parameter HMM vs. rolling baseline vs. our pipeline, with the
   dwell-length-vs-separability argument explaining why ~0.5 is the physics, not a modelling
   failure. This is a stronger scientific result than a higher number with no error bars.
2. **The refuted identifiability route (B) and its replacement (C).** A negative result on
   ground truth, with the mechanism (surface accumulation aliasing LPS depletion) named, plus
   the working substitute: the bond-gain rate, where the same depletion shows up at ≈10σ while
   `kloss` stays flat exactly as the model demands. This is the most defensible original
   contribution available in two days.
3. **The `D_body` discovery** and the 13–25 % `D_anchor` bias it removes.
4. **Calibrated uncertainty** on `kdig`, showing honestly which conditions are unidentifiable.
5. **The cross-field framing**: this is a time-aggregated, missed-events problem (ion channels)
   with a consumed-resource identifiability problem (fisheries depletion / epidemic susceptible
   pools) layered on top. Naming the right literatures is itself a contribution, since none of
   it appears in the SPT work this challenge sits in.
6. **The novelty claims from §4.7**, stated carefully: no published pipeline infers an integer
   bond count without discarding the particles that change count; no one has fitted a cleavage
   rate to tracking data; no public benchmark for valency inference exists. Offering the
   calibrated simulator as that benchmark is a cheap, high-visibility closing slide.

---

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| **`kdig` noisy per movie** | **Moderate** — the oracle signal is strong (C), but it must survive ~0.5 bond accuracy and an `M_LPS,0` calibrated on 3 movies | Use posterior-expected counts, not hard decoding; validate against the oracle ratios first; shrink toward the condition estimate; lead with the binary call (D) |
| Over-investing in bond-model refinement | High, given the existing plan's emphasis | The ceiling experiment (A) is already run; ablations gate every addition |
| PyTorch not installed; 6 GB laptop GPU | Certain (H) | Install Day 1 evening; neural work is explicitly a stretch goal |
| Viterbi used by habit | Moderate | The metric is per-frame; marginal-MAP is correct. Noted in the engine block |
| `test/` condition misassignment shifting `kon` and N | Moderate | LOMO-CV on `data/` with `condition_id` masked, before trusting it |
| N = 18 (C01, C03) bonds barely resolvable | High | Expected; let the kinetic prior dominate and do not over-fit `D(k)` there |
| Track-end `D_anchor` heuristic biased on 60–85 % censored movies | Confirmed (E) | HMM-based estimate for C04, C08, C12 |
| Spending Day 2 on the CRF layer | Moderate | Dropped explicitly in §3 |

---


## Appendix: verification scripts

All in `scratch/`. Run with `py -3.13 -E <script> <path-to>/public` (Python 3.13 is the
interpreter here that has both pandas and pyarrow; 3.12 lacks pyarrow).

| Script | Produces |
|---|---|
| `ceiling_check.py` | Marginal `P(k)`, empirical `D(k)`, constant-`k` run-length distribution, per-step and rolling-window MAP baselines (finding A) |
| `ceiling_hmm.py` | Oracle-parameter forward–backward; the `share_exact` ceiling (finding A) |
| `check2.py` | Data volume, landing-rate decay with Poisson errors (finding B) |
| `check3.py` | Valency and dwell by landing time and by wall-clock time; exposes the censoring artifact |
| `check4.py` | Sub-frame transition shares (finding F); censoring-matched post-landing valency (finding C) |
| `check_depletion_oracle.py` | `kon·c(t)` and `kloss` per time bin from ground-truth bonds (finding C) |
| `check_danchor.py` | `D_body`-corrected `D_anchor`, scored as `score.py` scores it (finding G) |
| `check_within_condition.py` | Within-condition spread; `share_cens` as the C04/C09/C12 discriminator (findings D, E) |
| `check_percond_params.py` | Within-condition `D_anchor` spread (finding E) |

These are throwaway diagnostics, not pipeline code — they loop in Python where the real
pipeline must batch. Keep them for the slides; do not build on them.
