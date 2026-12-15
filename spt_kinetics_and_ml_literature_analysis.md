# Broad Literature Review & Machine Learning Analysis: Single-Particle Tracking, Multivalent Binding Kinetics, and Hybrid Physics–ML Inference (`hackathon13`)

**Prepared:** December 15, 2026  
**Companion to:** [hydrodynamics_literature_review_and_analysis.md](hydrodynamics_literature_review_and_analysis.md) and [2.11 Single-bond kinetics hackathon plan.md](2.11%20Single-bond%20kinetics%20hackathon%20plan.md)  
**Scope:** Broad scientific and methodological landscape spanning multivalent binding kinetics, statistical single-particle tracking (SPT) inference, modern deep learning & simulation-based inference (2019–2026), and a concrete prioritization framework for `hackathon13`.

---

## 1. Executive Overview: Where `hackathon13` Sits in the Research Landscape

Challenge **2.11 ("Single-bond kinetics from particle diffusion")** sits at the intersection of **three active research frontiers**:

1. **Multivalent binding mechanics & non-equilibrium receptor cleavage** — connecting discrete microscopic bond counts $k(t) \in \{1, \dots, N\}$ to macroscopic avidity, dwell-time survival statistics, and enzymatic receptor depletion;
2. **Statistical inverse problems in single-particle tracking (SPT)** — inferring latent diffusive states and transition rates from short, noisy trajectories corrupted by static localization error, tether wobble, and finite frame rates;
3. **Modern machine learning & simulation-based inference (SBI) for stochastic trajectories** — spearheaded by the **AnDi 1 & 2 Challenges** (*Nature Communications* 2021, 2025), **DeepSPT** (*Nature Methods* 2025), **Differentiable HMMs / Neural-CRFs**, and **Amortized Neural Posterior Estimation (BayesFlow)**.

### Why `hackathon13` Is Structurally Harder Than Standard SPT Benchmarks (e.g., AnDi 2)
Most SPT benchmarks assume 2–4 well-separated, arbitrary diffusive states (e.g., immobile vs. free) with identical particles and stationary transition rates. By contrast, our forensic analysis of `hackathon13` shows **four compounding difficulties** that dictate which literature methods succeed and which fail:

| Structural Feature in `hackathon13` | Empirical Magnitude | Consequence for Standard Methods |
|---|---|---|
| **Ordered physical ladder of $N$ states** | $N = 6$ or $N = 18$; $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ | Adjacent states compress rapidly ($\Delta D/D \sim (k+r)^{-1}$): $19\%$ at $k=5\leftrightarrow 6$, $<10\%$ for $k > 10$ ($N=18$) |
| **Per-particle random effects** | $\sigma_{\ln D} \approx 0.13\text{–}0.14$ (diffusivity) and $\pm 20\%$ (rates) | Unconstrained nonparametric HMMs (vbSPT, SMAUG) split real states into phantom states or misassign long tracks by $\pm 1\text{–}2$ bonds |
| **Population-level non-stationarity & hidden censoring** | Global $c(t)$ decays up to 37% (`C08`, `C13`); only `label_fraction` $\in [0.023, 1.0]$ visible | Single-track models **cannot** separate `kdig` from `koff`; movie-level (multi-trajectory) inference is mathematically mandatory |
| **Multi-regime domain shift (`test/`)** | $\Delta t \in \{0.2, 1.0, 5.0\}\text{ s}$; $\sigma_{\text{app}} \approx 20\text{ vs. }60\text{ nm}$; hidden $N$, phage, and LPS conc. | Pure black-box ML trained on fixed $\Delta t$/noise fails out-of-distribution unless physics-normalized or conditioned on movie context |

---

## 2. Pillar I: Multivalent Binding Kinetics, Avidity, & First-Passage Theory

### 2.1 Equilibrium & Kinetic Superselectivity
Multivalent attachment—where a virion or nanoparticle with $N$ ligands binds mobile surface receptors of density $c$—was formalized statistically by **Kitov & Bundle (2003, *JACS*)**, **Martinez-Veracoechea & Frenkel (2011, *PNAS* 108, 10963)**, and **Curk, Dobnikar & Frenkel (2017, *PNAS* 114, 7210)**:
- **Combinatorial entropy & avidity:** Because there are $\binom{N}{k}$ ways to arrange $k$ bonds among $N$ sites, the bound state distribution shifts sharply with receptor concentration $c$. Weak individual bonds prevent premature saturation at low $c$, creating **superselectivity** (an ultra-steep sigmoidal binding response to $c$).
- **Direct manifestation in `hackathon13`:** Comparing `C15` (`rel_lps_conc = 0.167`) vs. `C08` (`rel_lps_conc = 6.0`)—a $36\times$ increase in LPS density—causes the median surface dwell time of 9NA phages to jump **$31\times$** (from **63 s** to **1,960 s**) while mid-track diffusivity drops $3\times$ ($0.325 \to 0.110\ \mu\text{m}^2/\text{s}$).

### 2.2 Exact Birth–Death Kinetics & Analytical First-Passage Dwell Time
In `hackathon13`, each bound particle evolves as a continuous-time birth–death Markov chain on $k \in \{0, 1, \dots, N\}$ with absorbing detachment boundary at $k = 0$:

$$\lambda_k = k_{\text{on}}(N - k)\,c(t), \qquad \mu_k = (k_{\text{off}} + k_{\text{dig}})\,k \equiv k_{\text{loss}}\,k.$$

For quasi-constant $c$, defining the dimensionless single-site affinity ratio $\rho \equiv \frac{k_{\text{on}} c}{k_{\text{loss}}}$, classical birth–death first-passage theory (Van Kampen; Redner) gives two exact analytical benchmarks:

1. **Quasi-stationary bond distribution (conditioned on remaining bound, $k \ge 1$):**
   $$P_{\text{qs}}(k) = \frac{\binom{N}{k}\rho^k}{(1 + \rho)^N - 1}, \qquad k = 1, \dots, N.$$
2. **Exact Mean First-Passage (Dwell) Time from landing ($k = 1$) to detachment ($k = 0$):**
   $$\mathbb{E}[T_{\text{dwell}}] = \sum_{j=1}^N \frac{1}{\mu_j}\prod_{m=1}^{j-1}\frac{\lambda_m}{\mu_m} = \frac{(1 + \rho)^N - 1}{N\,\rho\,k_{\text{loss}}}.$$

**Why this closed-form result matters for our project:**
- It scales **exponentially with $N$** once $\rho \gtrsim 1$ (explaining why `C01` [$N=18$] has median dwell $948\text{ s}$ vs. $291\text{ s}$ for `C09` [$N=6$] at identical concentrations!).
- It provides a **zero-cost global constraint** linking observable dwell-time statistics (accounting for right-censoring at $t = 3600\text{ s}$) directly to $(\rho, k_{\text{loss}}, N)$—especially valuable in coarse-sampled movies (`C11`, $\Delta t = 5\text{ s}$) where frame-to-frame transitions are heavily aliased, and for discriminating $N = 6$ vs. $N = 18$ on `test/`.

### 2.3 Experimental Multivalent Virus–SLB Kinetics & Global Depletion
In experimental TIRFM studies of multivalent nanoparticles and viruses on SLBs (**Block, Zhdanov & Höök, 2016 *Nano Lett.***; **Peerboom et al., 2018 *ACS Nano***; **Müller, Lauster, Herrmann & Block, 2019 *Nano Lett.***; **Pace, Borges, Barbirz & Bally, 2026 *FEBS Lett.***), survival curves $S(t) = P(T_{\text{dwell}} > t)$ are strongly non-exponential (multi-exponential sums over eigenvalues of $\mathbf{Q}$). Critically, when receptors are enzymatically cleaved (`kdig > 0`) on a fluid SLB, fast lipid mixing converts local cleavage into a **mean-field global depletion ODE**:

$$\frac{dc}{dt} = -\frac{k_{\text{dig}}}{M_{\text{LPS},0}\,f_{\text{label}}} \sum_{i \in \text{visible}} k_i(t),$$

creating a **two-way coupling** between all trajectories in a movie: earlier tracks reduce $c(t)$, which simultaneously reduces the landing rate $\lambda_{\text{land}}(t) = \lambda_0 c(t)$ and shifts later tracks toward lower valency and shorter dwell times.

---

## 3. Pillar II: Classical & Bayesian Statistical Inference for Single-Particle Tracking

### 3.1 From Windowed MSD to Exact Noise-Aware Likelihoods
Early SPT analysis relied on sliding-window Mean-Square Displacement (MSD) fits, which suffer from severe variance-resolution trade-offs and systematic bias under localization error. The modern statistical foundation was established by:
- **Berglund (2010, *Phys. Rev. E* 82, 011917):** Derived the exact joint Gaussian likelihood for camera-based SPT increments under static localization error $\sigma_{\text{loc}}^2$ and exposure motion blur $R \in [0, 1/6]$, showing that increments form a **1-dependent tridiagonal Gaussian process** with negative lag-1 covariance $\operatorname{Cov}(\Delta X_t, \Delta X_{t+1}) = 2RD\Delta t - \sigma_{\text{loc}}^2$.
- **Vestergaard, Blainey & Flyvbjerg (2014, *Phys. Rev. E* 89, 022726):** Derived the asymptotically optimal **Covariance-Based Estimator (CVE)** $\hat{D}_{\text{CVE}} = (\operatorname{Var}(\Delta X) + 2\operatorname{Cov}(\Delta X_t, \Delta X_{t+1}))/(2\Delta t)$, which we used to uncover the exact additive body+anchor law and measure $\sigma_{\text{app}}$ across `C01`–`C15`.

### 3.2 Variational & Bayesian Hidden Markov Models (HMMs)
To resolve state switching along trajectories without arbitrary sliding windows, biophysics adopted latent-state HMMs:
- **vbSPT — Persson, Lindén, Unoson & Elf (2013, *Nature Methods* 10, 265):** Variational Bayesian EM for multistate diffusive HMMs, combining information across many short trajectories and using the variational lower bound (ELBO) to select the number of diffusive states. *Limitation:* assumes zero localization noise and homogeneous particles.
- **Noisy Variational HMM — Lindén, Cisse & Elf (2018, *Biophys. J.* 115, 305):** Extended vbSPT using variational message passing over latent true positions $\mathbf{R}_t$ to handle localization error and motion blur exactly—mathematically equivalent to a **Switching Linear Dynamical System (SLDS)** / Kalman-HMM.
- **Confinement & Wobble HMMs — Slator, Cairo & Burroughs (2015, *PLoS ONE*; 2018, *Biophys. J.*):** Incorporated harmonic tethering / confinement potentials into diffusive HMMs, directly mirroring our phage tether-wobble physics at $k = 1$.
- **Bayesian Nonparametrics — SMAUG (Karslake et al., 2021, *Methods*) & BNP-Track (Sgouralis & Pressé, 2017, *Biophys. J.*; Pressé group, 2023):** Use sticky Hierarchical Dirichlet Process HMMs (HDP-HMMs) and Gibbs/HMC sampling to infer an unknown number of states and full posteriors.
- **State Arrays — saSPT (Heckert, Dahal, Tjian & Darzacq, 2022, *eLife* 11, e70169):** Replaces discrete state selection with a regularized grid ("state array") over $(D, \sigma_{\text{loc}})$ to recover continuous diffusivity spectra from short trajectories.

### 3.3 Why Unconstrained Bayesian Nonparametrics Fail on `hackathon13`
A critical lesson from combining this literature with our empirical data audit: **unconstrained state-discovery tools (`vbSPT`, `SMAUG`, `saSPT`) are ill-suited to `hackathon13`** for two reasons:
1. **Static heterogeneity creates "phantom states":** Because each particle carries an intrinsic mobility multiplier $s_i$ ($\text{CV} \approx 13\text{–}14\%$) and rate multiplier ($\pm 20\%$), an unconstrained HMM trying to fit pooled trajectories invents extra artificial states to absorb particle-to-particle variance rather than tracking integer bonds $k = 1, \dots, N$.
2. **Unconstrained $D_1, \dots, D_N$ ignores exact hydrodynamic structure:** Fitting $N$ free diffusivities (especially for $N = 18$) is severely underdetermined. By contrast, a **Physics-Constrained Random-Effect Continuous-Time HMM (RE-CTHMM)**—which locks $D_i(k) = s_i (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$, marginalizes $s_i$ per track via Gauss–Hermite quadrature, uses $\mathbf{P}(t) = \exp(\mathbf{Q}(c(t))\Delta t)$, and enforces Berglund lag-1 correlation—cuts the emission parameter count from $N$ down to **2 physical constants** while explicitly modeling particle heterogeneity.

---

## 4. Pillar III: Machine Learning & Deep Learning Approaches for SPT & Kinetics (2019–2026)

Over the past six years, deep learning has reshaped SPT trajectory analysis—most clearly documented by the **1st AnDi Challenge (Muñoz-Gil et al., 2021, *Nature Communications*)** and especially the **2nd AnDi Challenge (Muñoz-Gil et al., 2025, *Nature Communications* 16, 6749)**, which specifically benchmarked **changepoint detection and diffusive state-switching kinetics**.

### 4.1 Headline Lessons from the AnDi 2 Challenge (*Nature Communications*, 2025)
1. **Deep sequence models decisively beat hand-engineered classical ML:** Across changepoint localization and state-parameter estimation, deep neural networks consistently outperformed gradient-boosted trees (XGBoost/Random Forests) fed sliding-window MSD features.
2. **Multi-scale local + global hybrid backbones win:** Top architectures—including **U-LFormer** (U-Net + Transformer hybrid), **AnomalousNet**, **CINNAMON**, and **DeepSPT** (**Kæstel-Hansen et al., 2025, *Nature Methods***: 1D U-Net + physical feature extraction mapping motion directly to biological state)—combine **local multi-scale convolutional encoders** (which act as learned, adaptive optimal variance estimators across multiple timescales) with **bidirectional recurrent or attention layers** (which integrate full-track context).
3. **Ensemble / multi-trajectory context is a step-change multiplier:** One of the biggest wins in AnDi 2 (e.g., ensemble-refinement modules like *ReLink*) came from **pooling information across all trajectories in a movie** rather than predicting on each trajectory in isolation—directly validating our movie-level conditioning strategy for `hackathon13`!

### 4.2 Taxonomy of Applicable ML & Hybrid Physics–ML Techniques

Below is a technical breakdown of **seven concrete ML paradigms** that could be applied to `hackathon13`, detailing what each solves and where its pitfalls lie.

#### Technique A: Multi-Scale 1D Dilated ResNet / 1D U-Net + BiGRU (Per-Frame Bond Segmenter)
- **Literature lineage:** **Granik et al. (2019, *Biophys. J.*)** (1D CNNs), **Bo et al. (2019, *PRL*) / Argun et al. (2021, *Appl. Phys. Rev.*, `RANDI`)** (BiLSTMs), **DeepSPT (2025, *Nat. Methods*)** (1D U-Net).
- **How it works for `hackathon13`:**
  - Input per frame $t$ along a track of length $T$: scale-invariant / physics-informed kinematic channels—e.g., $\log(\Delta r_t^2 / \Delta t + \epsilon)$, $\Delta x_t \Delta x_{t-1} + \Delta y_t \Delta y_{t-1}$ (captures Berglund noise/wobble directly!), $\log(\Delta r_t^2 / \bar{r}^2_{\text{track}})$ (track-normalized relative mobility—makes the network invariant to global `D_anchor` AND helps implicitly cancel per-track $s_i$!), forward/backward distance from track boundaries ($\log(t+1)$, $\log(T-t+1)$), right-censoring flag, movie-level context ($\Delta t$, $\hat{\sigma}_{\text{app}}$, movie timestamp $t_{\text{abs}}/3600$), and optionally RE-CTHMM log-posteriors!
  - Backbone: **Dilated 1D ResNet / 1D U-Net** (receptive field spanning 1 to 256 frames in $O(T)$ time—crucial because `C10` tracks reach **18,000 frames**, where vanilla $O(T^2)$ Transformer attention blows up!) followed by a 2-layer **BiGRU**.
  - Output: Per-frame categorical distribution $p_\theta(k_t \mid \text{track})$ (trained with composite cross-entropy + expected L1/Earth-Mover loss, directly targeting both `share_exact` and `mean_abs_err` in `score.py`!).
- **Key strengths:** Naturally learns **sub-frame Gillespie transition mixtures** (where step variance sits halfway between $D(k)$ and $D(k\pm 1)$), **state-dependent wobble**, and **implicit per-track $s_i$ adaptation**; fast to train on GPU (~15–20 min on calibrated Gillespie simulations).
- **Pitfall:** Needs careful simulator calibration + domain randomization across $(k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}}, D_{\text{body}}, \sigma_{\text{loc}}, \Delta t, N)$ to avoid sim-to-real shift.

#### Technique B: Differentiable Continuous-Time HMM / Neural-Emission CRF (*Highest-Ceiling Hybrid*)
- **Literature lineage:** Structured prediction / Neural CRFs; Differentiable HMMs; **Linderman et al. (2017)** rSLDS; end-to-end differentiable Forward–Backward in PyTorch.
- **How it works for `hackathon13`:**
  - Instead of letting a neural network predict frame labels independently (which can produce unphysical jumps like $k = 2 \to 5 \to 2$ in two frames), place an **exact differentiable Forward–Backward / Viterbi CRF layer** on top of the 1D ResNet/BiGRU encoder:
    $$\log p(k_{1:T} \mid \mathbf{X}_{1:T}) \propto \sum_{t=1}^T \underbrace{\psi_\theta(t, k_t)}_{\text{neural emission}} + \sum_{t=1}^{T-1} \underbrace{\log \left[\exp(\mathbf{Q}(c(t))\Delta t)\right]_{k_t, k_{t+1}}}_{\text{exact birth–death transition}} + \underbrace{\log \pi_0(k_1) + \log \pi_{\text{end}}(k_T)}_{\text{landing & absorbing exit}}.$$
- **Key strengths:** Combines **neural flexibility** (sub-frame transitions, wobble, implicit track heterogeneity) with **hard physical constraints** (exact continuous-time birth–death ladder, time-varying $c(t)$, exact landing/detachment boundaries). Even better: at test time, you can plug the movie's own fitted $(\hat{k}_{\text{on}} c(t), \hat{k}_{\text{loss}})$ into the CRF transition layer (**zero-shot test-time physical adaptation**)!
- **Pitfall:** Slightly more engineering than a standalone BiGRU + post-hoc RE-CTHMM ensemble (though Forward–Backward over $N \le 18$ states in PyTorch is only ~40 lines of vectorized log-space code).

#### Technique C: CNN–Transformer / Conformer / U-LFormer Backbones
- **Literature lineage:** **U-LFormer** (AnDi 2 top performer, 2025); Conformer (Gulati et al., 2020).
- **How it works:** Uses a strided 1D CNN stem (downsampling long `C10` tracks or patching frames) before applying Multi-Head Self-Attention so every frame can attend directly to the track's fast start/end frames ($k=1$) to self-calibrate $s_i$ and $D(1)$!
- **Key strengths:** Direct global attention between any slow mid-track segment and the track's $k=1$ landing/detachment anchors is conceptually ideal for canceling per-track $s_i$.
- **Pitfall:** On variable-length tracks up to 18,000 frames (`C10`), naive self-attention has $O(T^2)$ memory/compute cost; requires patching/striding (U-LFormer style) or linear/chunked attention, whereas a 1D Dilated ResNet + BiGRU already achieves global receptive field in $O(T)$ time with far fewer tuning headaches in a 48-hour hackathon.

#### Technique D: Population-Level Set Networks (DeepSets & Set Transformers) for Movie Parameters
- **Literature lineage:** **Zaheer et al. (2017, *NeurIPS*, DeepSets)**; **Lee et al. (2019, *ICML*, Set Transformer)**; hierarchical multi-instance SBI (**BayesFlow**).
- **How it works for `hackathon13`:**
  - A movie is an **unordered set** of $M \in [130, 1550]$ tracks $\{\mathcal{T}_1, \dots, \mathcal{T}_M\}$, each with timestamps $(t_{i,0}, t_{i,1})$ and length $L_i$, plus global metadata $(\Delta t, f_{\text{label}})$.
  - A shared track encoder maps each track $\mathcal{T}_i \mapsto \mathbf{h}_i \in \mathbb{R}^d$; a **Set Transformer** (with inducing points for $O(M)$ complexity) aggregates $\{\mathbf{h}_i\}_{i=1}^M$ permutation-invariantly into a movie embedding $\mathbf{z}_{\text{movie}}$ that predicts $(k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}})$ and classifies hidden `test/` attributes ($N$, phage type, noise).
- **Key strengths:** Naturally sees **cross-track temporal depletion** (comparing early-landing vs. late-landing tracks in the same movie!) and handles variable track counts $M$ cleanly.
- **Pitfall:** Simulating *entire movies* (thousands of movies × hundreds of tracks each) for end-to-end training is much heavier than simulating individual tracks, unless the track encoder summarizes tracks into compact statistics first.

#### Technique E: Amortized Simulation-Based Inference (SBI) / Neural Posterior Estimation (NPE, BayesFlow)
- **Literature lineage:** **Cranmer, Brehmer & Louppe (2020, *PNAS*)**; **Radev et al. (2020, 2023, *IEEE TNNLS*, BayesFlow)**; **Seckler & Metzler (2022, *Nature Communications*)** (Bayesian deep learning / SWAG uncertainty for SPT).
- **How it works for `hackathon13`:**
  - Rather than outputting only point estimates, train a **Conditional Normalizing Flow** (e.g., Neural Spline Flow / RealNVP) or **Conditional Flow Matching** network $q_\phi(\boldsymbol{\theta} \mid \mathbf{s}_{\text{movie}})$ on simulated movies drawn from wide log-uniform priors over $\boldsymbol{\theta} = (\log k_{\text{on}}, \log k_{\text{off}}, \log k_{\text{dig}}, \log D_{\text{anchor}})$.
  - **Smart hybrid shortcut (2-day friendly!):** Instead of feeding raw coordinates of 1,000 tracks into a giant Set Transformer, feed a **compact vector of rich movie-level physical + RE-CTHMM summary statistics** $\mathbf{s}_{\text{movie}}$ (e.g., RE-CTHMM point estimates, dwell-time quantiles, landing-rate decay curve in 8 time bins, $D(t)$ across quarters, CVE $\sigma_{\text{app}}$, step kurtosis, `label_fraction`, `dt_s`) into a lightweight NPE flow!
- **Key strengths:**
  - Automatically corrects any subtle finite-sample or approximation bias in the RE-CTHMM estimator (acting as a **learned Bayesian debiaser**)!
  - Produces **full joint posteriors and credible intervals** (e.g., cleanly showing posterior mass at $k_{\text{dig}} \approx 0$ vs. active cleavage, and quantifying wide uncertainty in low-depletion regimes like `C07`/`C14`/`C15`)—huge scientific & presentation value!
  - Directly verifiable via **Simulation-Based Calibration (SBC; Talts et al., 2018)** and **Posterior Predictive Checks (PPCs)** on `examples_kinetics/` and `data/`.
- **Pitfall:** Vulnerable to simulator misspecification (Schmitt et al., 2023) if any real/test movie falls outside the simulated prior/physics; always cross-check against direct RE-CTHMM MLE and PPCs!

#### Technique F: Classical Tabular ML (LightGBM / XGBoost / CatBoost) for Movie-Level Meta-Inference
- **How it works:** Train gradient-boosted trees on ~30–50 physics-derived movie summary features (RE-CTHMM estimates, CVE $\sigma_{\text{app}}$, `Q1–Q4` landing/gain ratios, dwell survival quantiles, $D_{\text{start}}/D_{\text{mid}}/D_{\text{end}}$) to:
  1. Classify hidden `test/` regimes (`N=6` vs. `18`, `9NA` vs. `P22`, `standard` vs. `high` noise, and soft similarity to the 15 `data/` conditions—validated via **leave-one-movie-out CV on `data/`**!);
  2. Serve as a rock-solid tabular baseline against NPE for movie-level parameter debiasing.
- **Key strengths:** Extremely fast (seconds to train), zero hyperparameter fragility, interpretable feature importances, and virtually immune to overfitting with proper LOMO-CV.

#### Technique G: Geometric / Graph Neural Networks (`MAGIK`) & Raw-Video Trackers
- **Literature lineage:** **Pineda et al. (2023, *Nature Machine Intelligence*, MAGIK)**.
- **Assessment for `hackathon13`:** **Skip.** MAGIK excels at *linking detections into tracks* and capturing *pairwise spatial interactions* between neighboring particles. In `hackathon13`, tracks are already linked in `.parquet` files and fluid-SLB LPS diffusion heals local depletion wakes in $\sim 10^{-4}\text{ s}$ ($\mathrm{Da}_{\text{wake}} \sim 10^{-6}$), so particles do not interact locally in $(x, y)$—only globally through $c(t)$.

---

## 5. Strategic Decision Matrix: What Should We Focus On?

Evaluating all candidate statistical and ML approaches specifically against our **48-hour solo hackathon constraints**, **`score.py` evaluation metrics**, **Theia Scientific ML prize eligibility**, and **scientific rigor**:

| Method | Bond Accuracy (`share_exact` / `MAE`) | Param Accuracy (`kon/koff/kdig/D`) | Handles `C05`/`C11`/`N=18`/`test/` | Uncertainty Quantification | 2-Day Solo Feasibility | Verdict for `hackathon13` |
|---|---|---|---|---|---|---|
| **Vanilla HMM** (free $D_k$ or $D_1/k$) | Medium (biased by $s_i$ & $D_{\text{body}}$) | Poor (`D_anchor` −20%, no `kdig`) | Poor | Low | Very High | **Baseline only** (to show improvement in slides) |
| **Unconstrained BNP (`vbSPT`/`SMAUG`)** | Poor–Medium (phantom states from $s_i$) | Poor | Poor | High | Low–Medium | **Skip** (wrong inductive bias for heterogeneous integer ladder) |
| **RE-CTHMM + Coupled Mass-Balance ODE** | **Very High** | **Very High** | **Very High** | Medium–High (Laplace/Profile) | **High (Day 1)** | **CORE ENGINE (Must Build)** |
| **1D Dilated ResNet + BiGRU** (on Gillespie sims) | **Very High** (excels on sub-frame steps) | N/A (bonds only) | **High** (with physics features) | Softmax / Ensemble | **High (Day 2)** | **CORE ML DELIVERABLE (Must Build)** |
| **Neural-Emission Differentiable CRF** | **Highest Potential** | Coupled with ODE | **Very High** | Exact marginal posteriors | Medium–High (Day 2) | **HIGH-VALUE UPGRADE** (natural extension of ResNet+BiGRU + RE-CTHMM!) |
| **Summary-Stat NPE / SBI (Flow or Ensemble)** | N/A (params only) | **Very High** (debiases + calibrates) | **High** (if sims span all regimes) | **Best** (full joint posterior + SBC) | **High (Day 2)** | **HIGH-VALUE ADD-ON** (fast, strong scientific + ML story) |
| **Tabular ML (`test/` Regime Classifier)** | Indirect (picks right $N, D_{\text{body}}$) | **High** (stabilizes `test/` params) | **Critical for `test/`** | Class probabilities | **Very High** | **MUST-BUILD UTILITY** (validate via LOMO-CV on `data/`) |
| **Full-Attention Transformer (`O(T^2)`)** | High (if patched) | N/A | Struggles on 18k-step `C10` | Softmax | Low–Medium | **Skip** (Dilated ResNet + BiGRU matches it in $O(T)$) |
| **GNN (`MAGIK`) / NGSolve 2D Brinkman FEM** | No gain / hurts | No gain / hurts | N/A | N/A | Low | **Skip** (mismatched to dataset physics) |

---

## 6. Recommended Focus & Integrated Architecture Blueprint

Rather than choosing "pure physics" *or* "pure deep learning," the literature (especially AnDi 2, DeepSPT, Lindén & Elf 2018, and BayesFlow) points clearly to a **three-stage Physics–ML closed loop** that is completely buildable solo in 2 days, directly maximizes `score.py`, and tells a coherent research story:

```mermaid
flowchart TD
    Data["Raw Movie Tracks (x, y, t) + dt_s, label_fraction"] --> Pre["1. Diagnostics & Regime ID<br/>CVE sigma_app, Dwell MFPT, Q1-Q4 Landing Decay<br/>(LOMO-CV Classifier for test/: N, Phage, Noise)"]
    Pre --> HMM["2. Vectorized RE-CTHMM + Mass-Balance ODE<br/>D_i(k) = s_i / (1/D_body + k/D_anchor)<br/>Gauss-Hermite s_i grid + Berglund lag-1 + exp(Q(c(t)) dt)"]
    HMM --> Params1["MLE Movie Params:<br/>kon, koff, kdig, D_anchor + c(t)"]
    HMM --> Post1["RE-CTHMM Frame Posteriors<br/>p_HMM(k_t | track, movie)"]

    Sim["Exact Calibrated Gillespie Simulator<br/>(verified on examples_bonds & examples_kinetics)"] --> Neural["3A. Physics-Guided 1D Dilated ResNet + BiGRU<br/>(+ Optional Differentiable Birth-Death CRF Layer)"]
    Sim --> NPE["3B. Amortized NPE / Debiasing Posterior Head<br/>(conditioned on RE-CTHMM + Movie Summary Stats)"]

    Data --> Neural
    Post1 --> Neural
    Params1 --> NPE
    Pre --> NPE

    Neural --> BondsOut["Final Bond Predictions (bonds/*.csv)<br/>Ensembled/CRF Posteriors benchmarked on examples_bonds"]
    NPE --> ParamsOut["Final Movie Params + Calibrated Uncertainty<br/>(params_data.csv, params_test.csv) benchmarked on examples_kinetics"]
```

### Concrete Prioritization Checklist (What to Focus On First)
1. **Priority 1 — Nail the Forward Physics & Identifiability (`kdig` vs. `koff`):** Before writing any neural network, calibrate $M_{\text{LPS},0}$ on `examples_kinetics/` (`SAUJ7P`, `FZKVZK`, `X6BIQ3`) and verify our exact Gillespie forward simulator reproduces *every* empirical diagnostic of `examples_bonds/` (exact $D(k)$, excess kurtosis $+0.06$, lag-1 wobble/noise covariance, transition-step variance, dwell-time MFPT, and `Q4/Q1` depletion). *Everything downstream—both RE-CTHMM and simulation-trained ML—stands on this foundation.*
2. **Priority 2 — Build the Vectorized RE-CTHMM + Mass-Balance ODE:** Immediately benchmark on `examples_bonds/` and `examples_kinetics/` with `score.py` so we have a hard, quantitative leaderboard baseline by end of Day 1—and run ablations (vanilla HMM vs. $+D_{\text{body}}$ vs. $+s_i$ random effect vs. +Berglund noise/wobble) to prove *which* physical ingredients drive the accuracy gains!
3. **Priority 3 — Close the `test/` Hidden-Metadata Gap:** Validate our unsupervised regime selector ($N \in \{6, 18\}$, phage `9NA` vs. `P22`, noise level, and Empirical-Bayes shrinkage) via leave-one-movie-out CV on the 75 `data/` movies with `condition_id` masked.
4. **Priority 4 — Train the GPU Physics-Guided Segmenter (+ Optional Differentiable CRF & NPE Uncertainty):** Train a fast $O(T)$ **1D Dilated ResNet + BiGRU** (optionally topped with a differentiable birth–death CRF layer) on calibrated simulations, feeding both physics-normalized kinematics and RE-CTHMM context. Compare head-to-head and ensemble with RE-CTHMM on `examples_bonds/` via `score.py`; add a lightweight summary-statistic NPE/SBC check for posterior uncertainty on `params`.

---

## 7. Key References

### Multivalent Binding Kinetics & First-Passage Theory
1. **Kitov, P. I. & Bundle, D. R.** (2003). On the nature of the multivalency effect: A thermodynamic model. *J. Am. Chem. Soc.*, 125(52), 16271–16284.
2. **Martinez-Veracoechea, F. J. & Frenkel, D.** (2011). Designing super selectivity in multivalent nano-particle binding. *PNAS*, 108(27), 10963–10968.
3. **Block, S., Zhdanov, V. P. & Höök, F.** (2016). Quantification of multivalent interactions by tracking single biological nanoparticle mobility on a lipid membrane. *Nano Lett.*, 16(7), 4382–4390.
4. **Curk, T., Dobnikar, J. & Frenkel, D.** (2017). Optimal multivalent targeting of membranes with many distinct receptors. *PNAS*, 114(28), 7210–7215.
5. **Müller, M., Lauster, D., Wildenauer, H. H. K., Herrmann, A. & Block, S.** (2019). Mobility-based quantification of multivalent virus–receptor interactions: New insights into influenza A virus binding mode. *Nano Lett.*, 19(3), 1875–1882.
6. **Pace, H. P., Borges, A., Arnaud, C., Karlsson, T., Broeker, N. K., Barbirz, S. & Bally, M.** (2026). *Salmonella* lipopolysaccharide-containing supported lipid bilayers as platforms to study bacteriophage interactions. *FEBS Letters*.

### Statistical SPT Inference, HMMs & Bayesian Nonparametrics
7. **Berglund, A. J.** (2010). Statistics of camera-based single-particle tracking. *Phys. Rev. E*, 82, 011917.
8. **Persson, F., Lindén, M., Unoson, C. & Elf, J.** (2013). Extracting intracellular diffusive states and transition rates from single-molecule tracking data (vbSPT). *Nature Methods*, 10, 265–269.
9. **Vestergaard, C. L., Blainey, P. C. & Flyvbjerg, H.** (2014). Optimal estimation of diffusion coefficients from single-particle trajectories. *Phys. Rev. E*, 89, 022726.
10. **Slator, P. J., Cairo, C. W. & Burroughs, N. J.** (2015). Detection of diffusion heterogeneity in single particle tracking trajectories using a hidden Markov model with measurement noise propagation. *PLoS ONE*, 10(10), e0140759.
11. **Sgouralis, I. & Pressé, S.** (2017). An introduction to infinite HMMs for single-molecule data analysis. *Biophys. J.*, 112(10), 2021–2029.
12. **Lindén, M., Cisse, I. & Elf, J.** (2018). Variational algorithms for analyzing noisy multistate diffusion trajectories. *Biophys. J.*, 115(2), 305–314.
13. **Karslake, J. D., Donarski, E. D., Shelby, S. A., Demey, L. M., DiRita, V. J., Veatch, S. L. & Biteen, J. S.** (2021). SMAUG: Analyzing single-molecule tracks with nonparametric Bayesian statistics. *Methods*, 193, 16–26.
14. **Heckert, A., Dahal, L., Tjian, R. & Darzacq, X.** (2022). Recovering mixtures of fast-diffusing states from short single-particle trajectories (`saspt`). *eLife*, 11, e70169.

### Machine Learning, Deep Learning & Simulation-Based Inference for SPT
15. **Zaheer, M., Kottur, S., Ravanbakhsh, S., Poczos, B., Salakhutdinov, R. & Smola, A.** (2017). Deep Sets. *NeurIPS*.
16. **Linderman, S. W., Johnson, M. J., Miller, A. C., Adams, R. P., Blei, D. M. & Paninski, L.** (2017). Bayesian learning and inference in recurrent switching linear dynamical systems. *AISTATS*.
17. **Granik, N., Weiss, L. E., Nehme, E., Levin, M., Chein, M., Perlson, E., Roichman, Y. & Shechtman, Y.** (2019). Single-particle diffusion characterization by deep learning. *Biophys. J.*, 117(2), 185–192.
18. **Bo, S., Schmidt, F., Eichhorn, R. & Volpe, G.** (2019). Measurement of anomalous diffusion using recurrent neural networks. *Phys. Rev. E*, 100, 010102(R).
19. **Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S. & Teh, Y. W.** (2019). Set Transformer: A framework for attention-based permutation-invariant neural networks. *ICML*.
20. **Cranmer, K., Brehmer, J. & Louppe, G.** (2020). The frontier of simulation-based inference. *PNAS*, 117(48), 30055–30062.
21. **Radev, S. T., Mertens, U. K., Voss, A., Ardizzone, L. & Köthe, U.** (2020/2023). BayesFlow: Learning complex stochastic models with invertible neural networks. *IEEE Trans. Neural Netw. Learn. Syst.*, 33(4), 1452–1466.
22. **Muñoz-Gil, G., Volpe, G., Garcia-March, M. A., Aghion, E., Argun, A., et al.** (2021). Objective comparison of methods to decode anomalous diffusion (AnDi Challenge 1). *Nature Communications*, 12, 6253.
23. **Argun, A., Volpe, G. & Bo, S.** (2021). Classification, inference and segmentation of anomalous diffusion with recurrent neural networks (`RANDI`). *J. Phys. A / Appl. Phys. Rev.*
24. **Seckler, H. & Metzler, R.** (2022). Bayesian deep learning for error estimation in the analysis of anomalous diffusion. *Nature Communications*, 13, 6717.
25. **Pineda, J., Midtvedt, B., Bachimanchi, H., Noé, S., Midtvedt, D., Volpe, G. & Manzo, C.** (2023). Geometric deep learning reveals the spatiotemporal features of microscopic motion (`MAGIK`). *Nature Machine Intelligence*, 5, 71–82.
26. **Kæstel-Hansen, J., et al.** (2025). Deep learning-assisted analysis of single-particle tracking for automated correlation between diffusion and function (`DeepSPT`). *Nature Methods*.
27. **Muñoz-Gil, G., Bachimanchi, H., Pineda, J., Midtvedt, B., Lewenstein, M., Metzler, R., Krapf, D., Volpe, G. & Manzo, C.** (2025). Quantitative evaluation of methods to analyze motion changes in single-particle experiments (AnDi Challenge 2). *Nature Communications*, 16, 6749.
