# Literature Review & Physical Analysis — 2.11 Single-Bond Kinetics from Particle Diffusion

**Date:** 15 Dec 2026 · **Companion to:** [HANDOVER.md](HANDOVER.md) · [WORKPLAN.md](WORKPLAN.md) · [PROJECT_PLAN.md](PROJECT_PLAN.md) · [TASK_2.11.md](TASK_2.11.md)

This document consolidates the biophysical, hydrodynamic, statistical, cross-field, and machine-learning literature for Challenge 2.11, reconciled with all nine ground-truth verification experiments documented in [PROJECT_PLAN.md](PROJECT_PLAN.md) (§1, Findings A–I).

> [!NOTE]
> **Historical document (17 Dec).** The project is finished: the submission is Exodia-Max and the
> current state is in [README.md](../README.md) and [HANDOVER.md](HANDOVER.md). The literature and physical analysis below still hold; the implementation notes are as of 16 Dec.

> [!NOTE]
> **16 Dec implementation follow-up:** The physical model and statistical architecture below are now implemented and tested in `src/` (13/13 `pytest` passing; see [HANDOVER.md](HANDOVER.md)). Two empirical refinements from implementation complement §1 below: (i) marginalizing per-track diffusion heterogeneity ($\sigma_{\ln D} = 0.14$) + L-BFGS likelihood polish lifts `examples_bonds` `share_exact` from the fixed-scale oracle (`0.468–0.544`) to **`0.5067–0.5830`** (`0.5577` weighted), and (ii) post-hoc count regression on HMM posteriors is attenuated by a constant-$k_{\text{on}}$ prior, so `src/kdig.py` tests $k_{\text{on}}(t)$ depletion directly inside the HMM likelihood (`8PXAOX` $z = 6.54$, `C12` null) alongside condition/regime `C12` zero-calling and an empirical `0.64 * kloss` active split.

---

## 1. Executive Summary & Verified Physical Picture

Challenge 2.11 asks for an inference pipeline that reconstructs the instantaneous multivalent bond count $k(t) \in \{1, \dots, N\}$ and per-movie kinetic/transport parameters $(k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}})$ from 2D single-particle tracking (SPT) trajectories of **bacteriophages P22 and 9NA** diffusing on **lipopolysaccharide-containing supported lipid bilayers (LPS-SLBs)**.

Synthesizing the literature with direct empirical inspection of `Phage_tracking_kinetics_hackaton/public/` (`examples_bonds/`, `examples_kinetics/`, and all 15 conditions `C01`–`C15`) establishes six load-bearing facts:

1. **Additive 3D-Body + Free-Draining 2D-Anchor Drag Law (Verified, Finding G):**
   - Constant-$k$ segments across all three bond-labeled movies (`8PXAOX`, `BWPU3Z`, `9HV39E`) rule out both pure free-draining $D(k) = D_{\text{anchor}}/k$ (5.5%–7.8% RMS error) and pure 2D Brinkman multi-anchor hydrodynamic shielding (wrong curvature in $k\,D(k)/D(1)$).
   - Instead, mobility obeys the additive friction law to **0.34%–1.29% RMS**:
     $$\zeta_{\text{total}}(k) = \zeta_{\text{body}} + k\,\zeta_{\text{anchor}} \quad \Longleftrightarrow \quad D(k) = \left(\frac{1}{D_{\text{body}}} + \frac{k}{D_{\text{anchor}}}\right)^{-1}.$$
   - The inferred 3D body diffusivity separates phage morphology cleanly: **$D_{\text{body}} \approx 2.09\text{–}2.17\ \mu\text{m}^2/\text{s}$** for siphovirus **9NA** (~67 nm head + ~150 nm tail) vs. **$3.09\ \mu\text{m}^2/\text{s}$** for podovirus **P22** (~60 nm head + ~20 nm short tail). Accounting for $D_{\text{body}}$ halves `D_anchor` mean abs $\log_{10}$ error on `examples_kinetics/` (**0.134 → 0.065**).

2. **Dipolar Trace Cancellation Settles 2D Membrane Coupling Analytically (NGSolve Dropped):**
   - Although the 2D incompressible Brinkman–Oseen tensor (Oppenheimer & Diamant, 2010) decays algebraically as $\pm(2\pi b_s r^2)^{-1}$ at large $r$, its isotropic trace cancels all $1/r^2$ terms identically:
     $$\operatorname{Tr}\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{1}{2\pi\eta_m}\,K_0\!\left(\frac{r}{\ell_B}\right).$$
   - Symmetric tailspike rings therefore recover free-draining $1/k$ anchor friction rapidly once spacing $d \gtrsim 2\ell_B$—verified both analytically and against a 2D Taylor–Hood FEM benchmark—so a 2D Brinkman FEM pipeline is unnecessary and would degrade accuracy if substituted for the 3D-body + free-draining law.

3. **Information-Limited Bond Ceiling (~0.5 `share_exact`, Findings A & I):**
   - Separating adjacent states $k$ and $k+1$ requires $\sim 8(k+r)^2$ frames inside a constant-$k$ dwell (~80 frames for $k=3\leftrightarrow 4$, ~220 for $k=5\leftrightarrow 6$), whereas empirical median constant-$k$ runs are only **7, 27, and 11 frames**.
   - An oracle-parameter HMM reaches `share_exact` **0.468 / 0.500 / 0.544**, and replacing the naive emission with the **exact** Fourier/Feynman–Kac time-aggregated transition–emission kernel adds only **+0.001** (Finding I). Bond accuracy is information-limited, making marginal-MAP decoding (not Viterbi), exact boundaries, and kinetic priors the primary levers.

4. **Per-Particle & Per-Movie Heterogeneity (Finding E):**
   - Within tracks, $\operatorname{corr}(D_3, D_4) = 0.74\text{–}0.80$ with intrinsic $\sigma_{\ln D} \approx 0.13\text{–}0.14$ (matching step excess kurtosis $+0.05\text{ to }+0.08 \approx 3\,\text{CV}_D^2$), alongside $\pm 20\%$ per-particle rate variation. Across movies within the same condition, `D_anchor` spans **1.6–2.1×**—so `D_anchor` must be estimated **per movie**, not pooled by condition, and unconstrained nonparametric HMMs (vbSPT, SMAUG) invent phantom states.

5. **Wobble, Noise, and Absence of Local Burnt-Bridge Motility:**
   - Lag-1 step covariances give $\sigma_{\text{app}} \approx 19\text{–}32\text{ nm}$ (`standard`), $57\text{–}64\text{ nm}$ (`C05`, `high`), and elevated tether wobble ($\sim 95\text{ nm}$) at $k=1$, with zero lag-$\ge 2$ covariance across all $\Delta t \in \{0.2, 1.0, 5.0\}\text{ s}$.
   - On a fluid SLB, LPS lateral diffusion heals a 12 nm cleavage footprint in $\tau_{\text{heal}} \sim 10^{-4}\text{ s} \ll k_{\text{dig}}^{-1} \sim 10^2\text{ s}$ ($\mathrm{Da}_{\text{wake}} \sim 10^{-6}$), ruling out local burnt-bridge ratchets; enzymatic cleavage acts purely through global mean-field LPS depletion $c(t)$.

6. **`kdig` vs. `koff` Identifiability Comes from the Bond-Gain Rate, Not Landing Rates (Findings B, C, D):**
   - **Landing-rate decay is refuted:** in `examples_kinetics/`, the inactive mutant (`FZKVZK`, `kdig = 0`) shows the steepest landing decay (`Q4/Q1 = 0.608`) because long-dwelling particles deplete the bulk solution and accumulate on the surface, aliasing receptor cleavage.
   - **The valid depletion observable is the posterior-expected per-site bond-gain rate $k_{\text{on}} c(t)$**, which shows a clean ~10σ decline (0.831 in `8PXAOX`) while $k_{\text{loss}}$ stays flat to within 1–6% as a built-in control. Because `score.py` uses $\log_{10}$ error with `EPS = 1e-4`, distinguishing `kdig = 0` from `kdig > 0` is a binary call worth **1.9 log-units** (6.4× a 2× rate error).

---

## 2. Part I — Virion Architecture & Supported-Membrane Hydrodynamics

### 2.1 Bacteriophages P22 and 9NA on LPS-SLBs

Both **P22** (podovirus) and **9NA** (siphovirus) infect *Salmonella enterica* using six homotrimeric **tailspike proteins (TSPs)** with endorhamnosidase activity that bind and hydrolyze O-antigen polysaccharide repeats of outer-membrane **LPS** (Andres et al., 2010, 2012; Broeker & Barbirz, 2017; Broeker et al., 2018). The experimental biomimetic platform—*Salmonella* LPS-containing supported lipid bilayers (LPS-SLBs) interrogated by QCM-D and TIRFM SPT—was established by **Pace, Borges, Arnaud, Karlsson, Broeker, Barbirz & Bally (*FEBS Letters*, 2026)** and **Borges et al. (Viruses 2026)**, building on SLB multivalent tracking platforms of **Knight et al. (2010)**, **Ziemba & Falke (2013)**, **Block, Zhdanov & Höök (2016)**, **Peerboom et al. (2018)**, and **Müller et al. (2019)**.

| Structural Property | **P22** (Podovirus) | **9NA** (Siphovirus) | Hydrodynamic Consequence |
|---|---|---|---|
| **Capsid** | $T=7$ *laevo* icosahedron, $d \approx 56\text{–}60\text{ nm}$ ($R_c \approx 28\text{–}30\text{ nm}$) | Isometric head, $d \approx 67\text{ nm}$ ($R_c \approx 33.5\text{ nm}$) | Larger head drag for 9NA |
| **Tail** | Short rigid tail machine (~20 nm, gp10/gp26) | Long flexible non-contractile tail ($L \approx 150\text{–}156\text{ nm}$) | **~1.45× larger 3D bulk drag for 9NA** ($D_{\text{body}} \approx 2.13$ vs. $3.09\ \mu\text{m}^2/\text{s}$) |
| **Tailspike ring** | 6 trimeric gp9 TSPs (~21 nm $\beta$-helix), $R_{\text{ring}} \approx 12\text{–}15\text{ nm}$ | 6 homologous trimeric TSPs at baseplate, $R_{\text{ring}} \approx 12\text{–}15\text{ nm}$ | Hexagonal anchor ring; flexible PBD–RBD linker |
| **Valency pictures** | $N = 6$ (1 per trimer) or $N = 18$ (3 grooves per trimer) | $N = 6$ or $N = 18$ | Both tested in `conditions.csv` (`C01`, `C03` use $N=18$) |
| **LPS anchor** | Lipid A (6–7 acyl chains, $a \approx 0.7\text{–}1.0\text{ nm}$) in **distal leaflet** + 10–40 nm O-antigen brush | Same | Monolayer-spanning anchor; compliant glycan tether |

### 2.2 Free-Standing vs. Supported Bilayer Hydrodynamics

- **Free-standing membranes — Saffman–Delbrück (1975) & Hughes–Pailthorpe–White (1981):**  
  Momentum transfer from a 2D membrane (surface viscosity $\eta_m \approx 10^{-10}\text{–}10^{-9}\text{ Pa}\cdot\text{s}\cdot\text{m}$) to 3D water ($\eta_w \approx 10^{-3}\text{ Pa}\cdot\text{s}$) resolves 2D Stokes' paradox at the Saffman–Delbrück length $\ell_{\text{SD}} = \eta_m / (2\eta_w) \approx 0.05\text{–}5\ \mu\text{m}$, giving weak logarithmic drag $\zeta_{\text{SD}}(a) = \frac{4\pi\eta_m}{\ln(\ell_{\text{SD}}/a) - \gamma_E}$ for $a \ll \ell_{\text{SD}}$ and bulk-dominated $16\eta_w a$ scaling for $a \gg \ell_{\text{SD}}$ (Petrov & Schwille, 2008).

- **Supported lipid bilayers — Evans–Sackmann (1988) & Stone–Ajdari (1998):**  
  A solid substrate across a hydration gap $h_w \approx 1\text{–}2\text{ nm}$ adds linear Brinkman friction $b_s \approx \eta_w / h_w \sim 5\times 10^5\text{–}10^7\text{ Pa}\cdot\text{s}/\text{m}$:
  $$\eta_m \nabla^2 \mathbf{v} - \nabla p - b_s \mathbf{v} = -\mathbf{f}(\mathbf{r}), \qquad \nabla \cdot \mathbf{v} = 0, \qquad \ell_B = \sqrt{\frac{\eta_m}{b_s}} \approx 5\text{–}100\text{ nm}.$$
  Validated for finite subphase depth by **Stone & Ajdari (1998)**, **Lubensky & Goldstein (1996)**, **Seki, Ramachandran & Komura (2014)**, and reviewed by **Block (2018)**. For a single disk of radius $a$ ($\epsilon = a/\ell_B$), Evans & Sackmann (1988) derived:
  $$\zeta_{\text{ES}}(\epsilon) = 4\pi \eta_m \left[\frac{\epsilon^2}{4} + \frac{\epsilon K_1(\epsilon)}{K_0(\epsilon)}\right],$$
  where $4\pi\eta_m (\epsilon^2/4) = \pi a^2 b_s$ is the direct substrate friction beneath the disk (shifting scaling from logarithmic at $\epsilon \ll 1$ to $D \propto 1/a^2$ at $\epsilon \gg 1$).

- **Distal-leaflet asymmetry & interleaflet friction:**  
  Because Lipid A spans only the **distal monolayer**, two-leaflet hydrodynamics (**Merkel, Sackmann & Evans, 1989**; **Evans & Yeung, 1994**; **Camley & Brown, 2013**) couples distal ($\mathbf{v}_+$) and proximal ($\mathbf{v}_-$) leaflets through interleaflet friction $b_{\text{IL}} \sim 10^7\text{–}10^9\text{ Pa}\cdot\text{s}/\text{m}$, exciting a symmetric mode screened at $\ell_B$ and a slip mode screened at $\ell_- \approx \sqrt{\eta_{\text{mono}}/(2b_{\text{IL}} + b_s)} \sim 1\text{–}10\text{ nm}$. When glass pins the proximal leaflet, distal LPS anchors experience effective series friction $b_{\text{eff}} \approx (b_{\text{IL}}^{-1} + b_s^{-1})^{-1}$, yielding $D_{\text{anchor}} \approx 0.4\text{–}0.7\ \mu\text{m}^2/\text{s}$.

### 2.3 Multi-Anchor Ring Coupling: Exact Brinkman–Oseen Theory & FEM Check

For point forces in a 2D incompressible Brinkman sheet, **Oppenheimer & Diamant (2010)** and **Seki et al. (2014)** derived the exact mobility tensor ($z = r/\ell_B$):

$$\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{1}{2\pi \eta_m}\left[A(z)\mathbf{I} + B(z)\hat{\mathbf{r}}\hat{\mathbf{r}}\right], \quad A(z) = K_0(z) + \frac{K_1(z)}{z} - \frac{1}{z^2}, \quad B(z) = \frac{2}{z^2} - K_2(z).$$

At $r \gg \ell_B$, $G_\parallel \sim +(2\pi b_s r^2)^{-1}$ and $G_\perp \sim -(2\pi b_s r^2)^{-1}$, yet the **isotropic trace cancels all algebraic $1/z^2$ terms identically**:

$$\operatorname{Tr}\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{2A(z) + B(z)}{2\pi\eta_m} = \frac{1}{2\pi\eta_m} K_0\!\left(\frac{r}{\ell_B}\right).$$

Computing torque-free rigid-body translation across all $\binom{6}{k}$ subsets of a 6-site hexagonal ring ($R_{\text{ring}} = 12\text{ nm}$, $a = 0.8\text{ nm}$; Sokolov & Diamant, 2018, 2019; Noruzifar, Camley & Brown, 2014) and verifying against a 2D Taylor–Hood ($\mathbb{P}_2\text{–}\mathbb{P}_1$) Brinkman FEM (~2,500 curved elements, including disk-underside friction $k\pi a^2 b_s$):

| $\ell_B$ (nm) | $d/\ell_B$ | $k=1$ | $2\frac{D(2)}{D(1)}$ | $3\frac{D(3)}{D(1)}$ | $4\frac{D(4)}{D(1)}$ | $5\frac{D(5)}{D(1)}$ | $6\frac{D(6)}{D(1)}$ (Analytic) | $6\frac{D(6)}{D(1)}$ (FEM) | Regime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2.0** | 6.00 | 1.000 | 1.000 | 1.000 | 1.001 | 1.001 | **1.002** | — | Strict free-draining ($1/k$) |
| **5.0** | 2.40 | 1.000 | 1.016 | 1.030 | 1.045 | 1.062 | **1.081** | **1.073** | Weakly coupled free-draining |
| **10.0** | 1.20 | 1.000 | 1.069 | 1.131 | 1.197 | 1.267 | **1.342** | **1.313** | Crossover ($d \approx \ell_B$) |
| **20.0** | 0.60 | 1.000 | 1.160 | 1.310 | 1.464 | 1.624 | **1.789** | **1.745** | Semi-permeable shielding ring |
| **50.0** | 0.24 | 1.000 | 1.295 | 1.580 | 1.868 | 2.161 | **2.460** | **2.426** | Sokolov–Diamant (2019) fluid trapping |
| **100.0** | 0.12 | 1.000 | 1.385 | 1.759 | 2.137 | 2.518 | **2.905** | — | Near-Saffman–Delbrück collective disk |

**Diagnostic contrast:** Pure 2D Brinkman shielding makes $k\,D(k)/D(1)$ grow **linearly to convexly** with $k$. By contrast, **3D near-wall body drag + free-draining anchors** makes $k\,D(k)/D(1) = \frac{k(1+r)}{k+r}$ ($r = \zeta_{\text{body}}/\zeta_{\text{anchor}}$) **strictly concave and saturating** toward $1+r$.

### 2.4 3D Near-Wall Body Drag, Wobble, & Reaction–Diffusion Healing

- **3D near-wall Stokes drag (Faxén, 1923; Goldman, Cox & Brenner, 1967):**  
  Parallel translation of a sphere of radius $R$ at center-to-wall height $z = R + h$ amplifies Stokes drag $6\pi\eta_w R$ by $f_\parallel(R/z) \approx \left[1 - \frac{9}{16}(R/z) + \frac{1}{8}(R/z)^3 - \dots\right]^{-1}$ (lubrication limit $\frac{8}{15}\ln(R/h) + 0.9588$). For **P22** ($R \approx 30\text{ nm}$, gap $h \approx 5\text{–}15\text{ nm}$, $f_\parallel \approx 1.7\text{–}2.4$), this predicts $D_{\text{body}} \approx 3.0\text{–}3.5\ \mu\text{m}^2/\text{s}$; for **9NA** (33.5 nm head + 150 nm tail near the wall), slender-body + head drag gives $D_{\text{body}} \approx 2.0\text{–}2.3\ \mu\text{m}^2/\text{s}$—matching the empirical dataset intercepts directly. *(Note: Bartoš, Lund & Vácha, 2025 *Soft Matter* caution that multivalent $D(k)$ need not be monotone in general receptor geometries, making our empirical check essential.)*

- **Tether wobble & camera-based SPT errors (Berglund, 2010; Vestergaard et al., 2014):**  
  Observed capsid coordinates $\mathbf{X}_t = \mathbf{R}_{\text{anchor}}(t) + \mathbf{w}_k(t) + \boldsymbol{\eta}_t$ yield 1-dependent increments with $\operatorname{Var}(\Delta X_t) = 2D(k)\Delta t(1 - 2R) + 2\sigma_{\text{app}}^2(k)$ and $\operatorname{Cov}(\Delta X_t, \Delta X_{t+1}) = 2RD(k)\Delta t - \sigma_{\text{app}}^2(k)$ ($\sigma_{\text{app}}^2 = \sigma_{\text{loc}}^2 + \sigma_w^2(k)$). The Covariance-Based Estimator $\hat{D}_{\text{CVE}} = (\operatorname{Var} + 2\operatorname{Cov}_1)/(2\Delta t)$ is unbiased for arbitrary static noise, fast wobble, and motion blur.

- **No local burnt-bridge ratchet on fluid SLBs:**  
  Unlike immobilized glycan lawns where enzymatic cleavage drives burnt-bridge Brownian ratchets (Sakai et al., 2017; Vahey & Fletcher, 2019; Ziebert & Kulić, 2021; Bhatia et al., 2026), fluid LPS diffuses at $D_{\text{LPS}} \approx 0.5\ \mu\text{m}^2/\text{s}$, refilling a 12 nm footprint in $\tau_{\text{heal}} \sim R_{\text{ring}}^2/(4D_{\text{LPS}}) \approx 7\times 10^{-5}\text{ s}$ vs. cleavage interval $\tau_{\text{dig}} \sim 15\text{–}100\text{ s}$ ($\mathrm{Da}_{\text{wake}} \sim 10^{-6} \ll 1$). Independently, **Korosec, Zuckermann & Forde (2018)** showed that even on immobilized 2D tracks, polyvalent burnt-bridge ratchets remain near-diffusive in 2D, while **Korosec, Sivak & Forde (2020)** warned that time-varying detachment bias can manufacture apparent anomalous MSD exponents without any motor.

### 2.5 Empirical Verification Summary on `hackathon13`

From strictly contiguous constant-$k$ segments in `examples_bonds/` (>1.05M steps):

| Candidate Model | `8PXAOX` (9NA) RMS | `BWPU3Z` (9NA) RMS | `9HV39E` (P22) RMS | Fitted Constants |
|---|---:|---:|---:|---|
| Pure free-draining $D_{\text{anchor}}/k$ | 7.75% | 6.61% | 5.54% | Systematic bias across $k$ |
| Power law $D_1 k^{-\alpha}$ | 2.62% | 1.59% | 2.62% | $\alpha \approx 0.90\text{–}0.92$, $S$-shaped residuals |
| Pure 2D Brinkman ring | >4% | >4% | >4% | Wrong curvature ($kD(k)/D(1)$ grows convexly) |
| **$(D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$** | **1.29%** | **0.34%** | **1.28%** (0.2% on $k\le 5$) | **9NA:** $D_{\text{body}} = 2.09\text{–}2.17$; **P22:** $3.09\ \mu\text{m}^2/\text{s}$ |

Across all 15 conditions (`C01`–`C15`, 75 movies in `data/`): every condition shows the fast–slow–fast pattern ($D_{\text{start}} > D_{\text{mid}} < D_{\text{end}}$); median dwell spans **63 s** (`C15`, low LPS) to **1,960 s** (`C08`, high LPS); right-censoring reaches **64–85%** in `C04`, `C08`, `C12` (separating the nominally identical `C04`/`C09`/`C12` trio cleanly via `share_cens` = 0.641 / 0.203 / 0.783); and `D_anchor` varies **1.6–2.1× within every condition** (Finding E).

---

## 3. Part II — Multivalent Kinetics, SPT Inference & Cross-Field Statistical Literature

### 3.1 Multivalent Binding, Avidity, & Birth–Death Master Equation

- **Superselectivity & avidity:** **Kitov & Bundle (2003)**, **Martinez-Veracoechea & Frenkel (2011)**, and **Curk, Dobnikar & Frenkel (2017)** showed how combinatorial entropy across $\binom{N}{k}$ binding configurations turns weak individual bonds into sharp threshold binding responses to receptor density $c$ (explaining the 31× jump in median dwell time between `C15` and `C08`).
- **Adhesion-cluster master equation:** **Erdmann & Schwarz (2004, *J. Chem. Phys.* 121, 8997)** wrote down the exact birth–death master equation on $k \in \{0, \dots, N\}$ with $\lambda_k = k_{\text{on}}(N-k)c$, $\mu_k = k_{\text{loss}} k$ ($k_{\text{loss}} = k_{\text{off}} + k_{\text{dig}}$), and absorbing exit $k = 0$. Defining $\rho = k_{\text{on}} c / k_{\text{loss}}$, the quasi-stationary distribution ($k \ge 1$) and exact mean first-passage dwell time from $k = 1 \to 0$ are:
  $$P_{\text{qs}}(k) = \frac{\binom{N}{k}\rho^k}{(1+\rho)^N - 1}, \qquad \mathbb{E}[T_{\text{dwell}}] = \frac{(1+\rho)^N - 1}{N\,\rho\,k_{\text{loss}}}.$$
  *(Note: the generator $\mathbf{Q}$ is tridiagonal, but the frame-to-frame transition matrix $\exp(\mathbf{Q}\Delta t)$ is dense; $|\Delta k| \ge 2$ occurs in 0.21% of 1 s steps and far more at $\Delta t = 5\text{ s}$.)*

### 3.2 Classical & Bayesian SPT Inference (and Why Unconstrained BNP Fails Here)

| Framework | Key References | Mechanism & Fit to `hackathon13` |
|---|---|---|
| **CVE & exact Gaussian SPT MLE** | Berglund (2010); Vestergaard et al. (2014) | Exact 1-dependent likelihood under static error & blur; foundational for $\sigma_{\text{app}}$ and unbiased $D$ |
| **vbSPT & Noisy Variational HMM** | Persson et al. (2013, *Nat. Methods*); Lindén, Cisse & Elf (2018, *Biophys. J.*) | Variational EM for multistate diffusion; Lindén 2018 handles localization noise/blur via Kalman message passing |
| **Tethering / Confinement HMMs** | Slator et al. (2015, 2018); **Federbush, Moscovich & Bar-Sinai (2024, *PRE* 109, 034129)** | Models diffusive-to-tethered switching with confinement area explicitly; Federbush provides MIT-licensed initialization-insensitive alternating-maximization code for $k=0\leftrightarrow 1$ |
| **ExTrack** | **Simon, Tinevez & van Teeffelen (2023, *J. Cell Biol.* 222)** | **Strongest published non-DL baseline:** noisy multi-state Markovian diffusion MLE integrating over all state sequences (marginal posteriors, not Viterbi) |
| **aTrack / El Korde GMM** | Simon et al. (2026, *eLife*); El Korde et al. (2025, bioRxiv) | Track-set state-number selection (`aTrack`, reusable for $N=6$ vs. 18) and fast Gaussian-filter + GMM warm starts |
| **Unconstrained BNP (`SMAUG`, `BNP-Track`, `saSPT`)** | Sgouralis & Pressé (2017); Karslake et al. (2021); Heckert et al. (2022, *eLife*) | **Mismatch for inference here** (`saSPT` useful as a spectrum diagnostic only): particle heterogeneity ($\sigma_{\ln D} \approx 0.14$) smears discrete states into overlapping spectra, causing unconstrained iHMMs to spawn phantom states |
| **Two-state identifiability limits** | **Clarkson & Ambjörnsson (2025, *J. Phys. A*)** | Formal analytic error bounds on when two closely spaced $D$ values become statistically inseparable—the theoretical counterpart of Finding A |

### 3.3 Cross-Field Statistical Literature (Beyond Biophysics)

Four adjacent fields have solved the exact structural bottlenecks of `hackathon13`:

1. **Ion-channel kinetics & missed events (time-interval omission):**  
   Dwells of 7–27 frames with 2–9% transition-straddling steps mirror single-channel electrophysiology: **Colquhoun & Hawkes (1982)** / **Hawkes, Jalali & Colquhoun (1990)** (exact dead-time dwell densities), **Blatz & Magleby (1986)** (first-order correction), **Qin, Auerbach & Sachs (1996, *Biophys. J.* 70, 264; 2000)** (MIL dead-time-corrected rate matrix & low-SNR correlated-noise HMM optimization), and **Epstein et al. (2016, *Biophys. J.*)** (Bayesian missed-events posteriors).

2. **Intermittently observed CTMCs & panel multi-state models:**  
   - **Augmented-generator `expm`** (**Van Loan, 1978 *IEEE TAC***; **Minin & Suchard, 2008 *J. Math. Biol.***; **Hobolth & Jensen, 2011**): computes exact EM sufficient statistics (expected occupation times and expected jump counts per interval) via a single augmented matrix exponential—directly feeding our posterior-expected bond-gain `kdig` estimator!
   - **Panel multi-state models (`msm`)** (**Jackson et al., 2003; Jackson, 2011 *J. Stat. Softw.***): canonical likelihood for intermittent observation combined with **exact absorption times** and **right-censored tracks**.
   - **Continuous-time path sampling & variational switching diffusions:** **Rao & Teh (2013, *JMLR*)** uniformization MCMC; **Blackwell (2018)** integrated continuous-time HMMs; **Opper et al. (2010)** / **Köhs et al. (2021)** / **Stumpf-Fétizon et al. (2025)**; **ebFRET** (**van de Meent et al., 2014 *Biophys. J.***) for Empirical-Bayes rate pooling across trace ensembles.

3. **Depletion of a shared resource (`koff` vs. `kdig` identifiability):**  
   - **Fisheries depletion (`Leslie–DeLury`):** **Leslie & Davis (1939)** and **DeLury (1947, *Biometrics*)** regress catch-per-unit-effort on cumulative removals; here `koff` is non-consumptive while `kdig` removes from the LPS pool, giving a closed-form sanity check and initializer on posterior-expected bond-gain rates!
   - **Epidemiology & stochastic chemical kinetics:** **Fintzi et al. (2017)** / **Touloupou et al. (2020)** coupled HMMs ($c(t)$ = susceptible pool, $k_{\text{on}}(N-k)c(t)$ = force of infection); **Golightly & Wilkinson (2011)** particle MCMC with LNA delayed acceptance; **Bonnet et al. (2022)** & **Kang (2026)** on Hawkes inhibition and confounding; **Sharrock et al. (2021)** McKean–Vlasov interacting particles (non-consumptive).

4. **Low-SNR integer counting & state-space filtering:**  
   - **Tsekouras, Custer, Jashnsaz, Walter & Pressé (2016, *Mol. Biol. Cell*)**: Bayesian step counting at $\text{SNR} \approx 0.1$ with count-dependent noise regularization.
   - **Genomic copy-number HMMs (`HMMcopy`, Shah et al., 2006)**: integer recovery through nonlinear compressive maps ($1/k$ spacing) using near-diagonal transition priors, global scale nuisances, and robust emissions; **arXiv:2303.00531 (2023)** warns of numerical underflow from transition-matrix zeros in hidden birth–death Baum–Welch.
   - **Jump-Markov linear filtering & econometric mixtures:** **Rao–Blackwellised Particle Filtering / IMM** (**Blom & Bar-Shalom, 1988**; **Doucet et al., 2001**) analytically Kalman-filters continuous positions conditional on discrete $k$ while coupling global $c(t)$; **Kim, Shephard & Chib (1998)** / **Omori et al. (2007)** approximate $\log(\chi_2^2)$ step emissions via a 7–10 component Gaussian mixture to turn log-squared displacements into a conditionally linear-Gaussian state-space model.

### 3.4 Measured Negative Result: Exact Fourier / Feynman–Kac Sub-Frame Emission Kernel

Using Feynman–Kac for Markov chains, the **exact** joint transition–emission kernel marginalizing over *all* continuous-time sub-frame paths $k_u$ ($u \in [0, \Delta t]$) with localization error $\sigma$ is a single Fourier-space matrix exponential + Hankel transform:

$$M_{ij}(q) = \left[\exp\!\left((\mathbf{Q} - q^2\operatorname{diag}(\mathbf{D}))\Delta t\right)\right]_{ij} e^{-q^2\sigma^2}, \qquad K_{ij}(r) = \frac{1}{2\pi}\int_0^\infty q\,J_0(qr)\,M_{ij}(q)\,dq.$$

Implemented in `scratch/fourier_kernel.py` (with analytic Gaussian subtraction for the non-jumping diagonal to reach $1.3 \times 10^{-16}$ accuracy) and benchmarked against the naive Gaussian-emission oracle HMM (`scratch/compare_kernel.py`), it improves `share_exact` by only **+0.0003 to +0.0008 at $\Delta t = 1\text{ s}$** and **+0.0000 to +0.0018 at $\Delta t = 5\text{ s}$** (Finding I in [PROJECT_PLAN.md](PROJECT_PLAN.md)). This settles the sub-frame emission question definitively: `expm(QΔt)` is required for *transitions*, but sub-frame *emission* mixing is negligible and dropped from the pipeline.

---

## 4. Part III — Machine Learning & Simulation-Based Inference for SPT (2019–2026)

### 4.1 Lessons from AnDi 1 (2021), AnDi 2 (2025), & DeepSPT (2025)

- **AnDi Challenge 1 (Muñoz-Gil et al., 2021, *Nat. Comm.*)** & **AnDi Challenge 2 (Muñoz-Gil et al., 2025, *Nat. Comm.* 16, 6749)**: Across changepoint localization and diffusive state-switching, deep sequence models—such as **U-LFormer** (U-Net + Transformer), **AnomalousNet**, **CINNAMON**, **DeepSPT** (**Kæstel-Hansen et al., 2025, *Nat. Methods***), **RANDI** (**Argun et al., 2021**), and **Granik et al. (2019)**—decisively outperformed classical feature-engineered ML on per-frame segmentation.
- **Multi-trajectory context (`ReLink`)**: Pooling movie-level context across tracks was a primary performance multiplier in AnDi 2.
- **Sim-to-real caution:** **Wang, Zhang & Huang (Dec 2025, arXiv:2512.08510)** showed wavelet-scalogram representations trained on scarce experimental data can beat pure simulation-trained networks when simulator mismatch exists.

### 4.2 Assessment of ML Techniques Under the Verified ~0.5 Ceiling

Reconciling the ML literature with the empirical ~0.5 information ceiling (Finding A), the +0.001 exact-kernel bound (Finding I), and the 1.9-log-unit `kdig` binary penalty (Finding D) yields a crisp prioritization:

| ML Technique | Literature Anchor | Role in `hackathon13` | Verdict |
|---|---|---|---|
| **STEP-style continuous $D(t)$ regressor + 1D Viterbi/MAP** | **Requena et al. (2023, *Biophys. J.*, STEP)**; DeepSPT (2025) | Regress continuous $\log D(t)$ with a lightweight $O(T)$ 1D Dilated ResNet / BiGRU, then quantize onto the ordered $D(k)$ ladder—strictly better inductive bias than an unordered $N$-class softmax | **Wave-3 Stretch** (only keep if it beats RE-CTHMM on `examples_bonds/`) |
| **Summary-Statistic NPE / SBI** | **Cranmer et al. (2020, *PNAS*)**; **Radev et al. (2020, 2023, BayesFlow)**; **Seckler & Metzler (2022, *Nat. Comm.*)** | Train a lightweight conditional flow / heteroscedastic ensemble on simulated movie summaries (HMM posterior-expected bond-gain slopes, `kloss`, `share_cens`, dwell quantiles, `D_anchor`) to debias `kdig` and output SBC-calibrated posteriors | **Keep — Promoted for `kdig`** (Wave 3) |
| **Tabular ML (`test/` Regime Classifier)** | Standard GBDT / logistic / EB shrinkage | Classify hidden `test/` attributes (`N=6` vs. `18`, phage type, noise, and the critical `C04`/`C09`/`C12` `kdig = 0` split via `share_cens` + CVE $\sigma_{\text{app}}$), validated via LOMO-CV on `data/` | **Core Utility** (Wave 2) |
| **Differentiable Birth–Death CRF** | Neural CRFs; Linderman et al. (2017) rSLDS | High engineering cost for at most +0.01–0.03 above the ~0.50 HMM ceiling | **Dropped** for this hackathon |
| **Set Transformers / DeepSets** | Zaheer et al. (2017); Lee et al. (2019) | Over-parameterized for 150 movies; explicit movie sufficient statistics capture global depletion far more cleanly | **Dropped** |
| **Full-Attention Transformers ($O(T^2)$)** | U-LFormer (2025) | $O(T^2)$ blowup on 18,000-frame `C10` tracks; $O(T)$ dilated 1D CNN + BiGRU is sufficient | **Dropped** |
| **Graph Neural Networks (`MAGIK`)** | Pineda et al. (2023, *Nat. Mach. Intell.*) | Built for particle linking & local spatial interactions; tracks here are pre-linked and coupling is purely global mean-field $c(t)$ | **Dropped** |

---

## 5. Verified Research Gaps & Genuine Novelty Claims

Cross-checking the literature reveals four areas where `hackathon13` touches genuine open gaps (detailed operationally in [PROJECT_PLAN.md](PROJECT_PLAN.md) §4.7):

1. **Inferring an enzymatic cleavage rate (`kdig`) from single-particle trajectories:** Recent receptor-destroying virus reviews (**Liu, de Vries & de Haan, 2025 *npj Viruses* 3:59**) note the field is theory-heavy and inference-light. *(Action item before claiming uniqueness: verify whether **Agarwal, Oster, Veytsman, Huber & Fletcher, bioRxiv Sept 2026**, doi `10.64898/2026.09.03.749308`, fits a cleavage rate or only simulates it.)*
2. **Dynamic integer bond-count inference without discarding switching particles:** Block, Zhdanov & Höök (2016) resolved discrete $D \propto 1/N$ peaks only after discarding trajectories whose tether count changed during observation. Inverting the Erdmann–Schwarz birth–death cluster master equation from switching trajectories via posterior-expected counts is genuinely novel.
3. **Inference for particles coupled via a *consumptive* depleting shared pool:** Standard McKean–Vlasov particle inference assumes non-consumptive coupling; combining HMM posterior-expected bond-gain counts with Leslie–DeLury / mass-balance depletion bridges SPT and resource-depletion statistics.
4. **Public integer-ladder benchmark:** No standard SPT benchmark targets ordered multivalent bond-count inference; releasing our calibrated Gillespie forward simulator alongside the golden-number verification suite establishes a clean baseline.

---

## 6. Consolidated Bibliography

### Membrane & Near-Wall Hydrodynamics, Phage P22 / 9NA & Multivalent SLBs
1. **Goldman, A. J., Cox, R. G. & Brenner, H.** (1967). Slow viscous motion of a sphere parallel to a plane wall—I. *Chem. Eng. Sci.*, 22(4), 637–651.
2. **Saffman, P. G. & Delbrück, M.** (1975). Brownian motion in biological membranes. *PNAS*, 72(8), 3111–3113.
3. **Hughes, B. D., Pailthorpe, B. A. & White, L. R.** (1981). The translational and rotational drag on a cylinder moving in a membrane. *J. Fluid Mech.*, 110, 349–372.
4. **Evans, E. & Sackmann, E.** (1988). Translational and rotational drag coefficients for a disk moving in a liquid membrane associated with a rigid substrate. *J. Fluid Mech.*, 194, 553–561.
5. **Merkel, R., Sackmann, E. & Evans, E.** (1989). Molecular friction and epitactic coupling between monolayers in supported bilayers. *J. Phys. France*, 50, 1535–1555.
6. **Evans, E. & Yeung, A.** (1994). Hidden dynamics in rapid changes of bilayer shape. *Chem. Phys. Lipids*, 73, 39–56.
7. **Lubensky, D. K. & Goldstein, R. E.** (1996). Hydrodynamics of monolayer domains at the air–water interface. *Phys. Fluids*, 8(4), 843–854.
8. **Stone, H. A. & Ajdari, A.** (1998). Hydrodynamics of particles embedded in a flat surfactant layer overlying a subphase of finite depth. *J. Fluid Mech.*, 369, 151–173.
9. **Kitov, P. I. & Bundle, D. R.** (2003). On the nature of the multivalency effect: A thermodynamic model. *J. Am. Chem. Soc.*, 125(52), 16271–16284.
10. **Erdmann, T. & Schwarz, U. S.** (2004). Stochastic dynamics of adhesion clusters under shared constant force and with rebinding. *J. Chem. Phys.*, 121, 8997–9017.
11. **Oppenheimer, N. & Diamant, H.** (2009). Correlated diffusion of membrane proteins and their effect on membrane viscosity. *Biophys. J.*, 96(8), 3041–3049.
12. **Oppenheimer, N. & Diamant, H.** (2010). Correlated dynamics of inclusions in a supported membrane. *Phys. Rev. E*, 82, 041912.
13. **Knight, J. D., Lerner, M. G., Marcano-Velázquez, J. G., Pastor, R. W. & Falke, J. J.** (2010). Single molecule diffusion of membrane-bound proteins. *Biophys. J.*, 99(9), 2879–2887.
14. **Andres, D., Baxa, U., Hanke, C., Seckler, R. & Barbirz, S.** (2010/2012). Tailspike-mediated LPS recognition and DNA ejection kinetics of bacteriophages P22 and 9NA. *J. Biol. Chem.* / *Mol. Microbiol.*
15. **Martinez-Veracoechea, F. J. & Frenkel, D.** (2011). Designing super selectivity in multivalent nano-particle binding. *PNAS*, 108(27), 10963–10968.
16. **Camley, B. A. & Brown, F. L. H.** (2013). Diffusion of complex objects embedded in free and supported lipid bilayer membranes. *Soft Matter*, 9, 4767–4779.
17. **Ziemba, B. P. & Falke, J. J.** (2013). Lateral diffusion of peripheral membrane proteins on supported lipid bilayers is controlled by additive frictional drags. *Chem. Phys. Lipids*, 172–173, 67–77.
18. **Noruzifar, E., Camley, B. A. & Brown, F. L. H.** (2014). Calculating hydrodynamic interactions for membrane-embedded objects. *J. Chem. Phys.*, 141, 124711.
19. **Seki, K., Ramachandran, S. & Komura, S.** (2014). Diffusion coefficient of an inclusion in a liquid membrane supported by a solvent of arbitrary thickness. *Phys. Rev. E*.
20. **Block, S., Zhdanov, V. P. & Höök, F.** (2016). Quantification of multivalent interactions by tracking single biological nanoparticle mobility on a lipid membrane. *Nano Lett.*, 16(7), 4382–4390.
21. **Curk, T., Dobnikar, J. & Frenkel, D.** (2017). Optimal multivalent targeting of membranes with many distinct receptors. *PNAS*, 114(28), 7210–7215.
22. **Sakai, T., Nishimura, S. I., Naito, T. & Saito, M.** (2017). Influenza A virus hemagglutinin and neuraminidase act as novel motile machinery. *Sci. Rep.*
23. **Block, S.** (2018). Brownian motion at lipid membranes: A comparison of hydrodynamic models and experiments. *Biomolecules*, 8(2), 30.
24. **Sokolov, Y. & Diamant, H.** (2018). Many-particle mobility and diffusion tensors for objects in viscous sheets. *J. Chem. Phys.*, 149, 034901.
25. **Sokolov, Y. & Diamant, H.** (2019). Permeability of immobile rings of membrane inclusions to in-plane flow. *J. Chem. Phys.*, 150, 154901.
26. **Korosec, C. S., Zuckermann, M. J. & Forde, N. R.** (2018). Dimensionality-dependent crossover in burnt-bridge Brownian ratchets. *arXiv:1806.07993*; **Korosec, Sivak & Forde** (2020), *arXiv:2005.03839*.
27. **Vahey, M. D. & Fletcher, D. A.** (2019). Influenza A virus surface proteins are organized to help penetrate host mucus. *eLife*, 8, e43764.
28. **Müller, M., Lauster, D., Wildenauer, H. H. K., Herrmann, A. & Block, S.** (2019). Mobility-based quantification of multivalent virus–receptor interactions: New insights into influenza A virus binding mode. *Nano Lett.*, 19(3), 1875–1882.
29. **Ziebert, F. & Kulić, I. M.** (2021). How influenza's spike motor works. *Phys. Rev. Lett.*, 126, 218101.
30. **Bartoš, L., Lund, M. & Vácha, R.** (2025). Multivalent diffusion geometry effects. *Soft Matter*, 21(2), 179–185.
31. **Liu, M., de Vries, E. & de Haan, C. A. M.** (2025). Receptor-destroying virus motility review. *npj Viruses*, 3(1), 59.
32. **Pace, H. P., Borges, A., Arnaud, C., Karlsson, T., Broeker, N. K., Barbirz, S. & Bally, M.** (2026). *Salmonella* lipopolysaccharide-containing supported lipid bilayers as platforms to study bacteriophage interactions. *FEBS Letters*.
33. **Borges, A., Pace, H., Conca, D., Bröker, N., Chiantia, S., Bally, M. & Barbirz, S.** (2026). TIRF SPT of phage 9NA on LPS-SLBs. *Viruses* (conference abstract).
34. **Agarwal, Oster, Veytsman, Huber & Fletcher** (2026). Single-virus tracking on reconstituted glycan membranes. *bioRxiv*, doi:10.64898/2026.09.03.749308.
35. **Bhatia et al.** (2026). HA/NA binding constants and non-equilibrium receptor destruction. *arXiv:2611.09696*.

### Statistical SPT Inference, Ion Channels, CTMCs, Depletion & Filtering
36. **Leslie, P. H. & Davis, D. H. S.** (1939); **DeLury, D. B.** (1947). On the estimation of biological populations. *Biometrics*.
37. **Van Loan, C.** (1978). Computing integrals involving the matrix exponential. *IEEE Trans. Autom. Control*, 23(3), 395–404.
38. **Colquhoun, D. & Hawkes, A. G.** (1982). *Phil. Trans. R. Soc. B*; **Hawkes, Jalali & Colquhoun** (1990), *Phil. Trans. R. Soc. A*.
39. **Blom, H. A. P. & Bar-Shalom, Y.** (1988). The interacting multiple model algorithm for systems with Markovian switching coefficients. *IEEE Trans. Autom. Control*.
40. **Qin, F., Auerbach, A. & Sachs, F.** (1996, 2000). Estimating single-channel kinetic parameters from idealized patch-clamp data containing missed events / low SNR HMMs. *Biophys. J.*, 70, 264–280.
41. **Kim, S., Shephard, N. & Chib, S.** (1998). Stochastic volatility: likelihood inference and comparison with ARCH models. *Rev. Econ. Stud.*, 65, 361–393; **Omori et al.** (2007), *J. Econometrics*.
42. **Doucet, A., Gordon, N. J. & Krishnamurthy, V.** (2001). Particle filters for state estimation of jump Markov linear systems. *IEEE Trans. Signal Process.*
43. **Jackson, C. H.** (2011). Multi-state models for panel data: The `msm` package for R. *J. Stat. Softw.*, 38(8).
44. **Shah, S. P. et al.** (2006). Integrating copy number polymorphisms into array CGH analysis using a robust HMM (`HMMcopy`). *Bioinformatics*.
45. **Minin, V. N. & Suchard, M. A.** (2008). Counting labeled transitions in continuous-time Markov models. *J. Math. Biol.*, 56, 391–412; **Hobolth & Jensen** (2011), *J. Appl. Probab.*, 48(4).
46. **Berglund, A. J.** (2010). Statistics of camera-based single-particle tracking. *Phys. Rev. E*, 82, 011917.
47. **Golightly, A. & Wilkinson, D. J.** (2011). Bayesian parameter inference for stochastic biochemical network models using particle MCMC. *Interface Focus*.
48. **Persson, F., Lindén, M., Unoson, C. & Elf, J.** (2013). Extracting intracellular diffusive states and transition rates (`vbSPT`). *Nature Methods*, 10, 265–269.
49. **Rao, V. & Teh, Y. W.** (2013). Fast MCMC sampling for Markov jump processes and extensions. *JMLR*, 14, 3295–3320.
50. **van de Meent, J. W., Bronson, J. E., Wiggins, C. H. & Gonzalez, R. L.** (2014). Empirical Bayes methods enable advanced population-level analyses of single-molecule FRET (`ebFRET`). *Biophys. J.*
51. **Vestergaard, C. L., Blainey, P. C. & Flyvbjerg, H.** (2014). Optimal estimation of diffusion coefficients from single-particle trajectories. *Phys. Rev. E*, 89, 022726.
52. **Slator, P. J., Cairo, C. W. & Burroughs, N. J.** (2015). *PLoS ONE*, 10(10), e0140759.
53. **Epstein, M., Calderhead, B., Girolami, M. A. & Sivilotti, L. G.** (2016). Bayesian statistical inference in ion-channel models with exact missed event correction. *Biophys. J.*
54. **Tsekouras, K., Custer, T. C., Jashnsaz, H., Walter, N. G. & Pressé, S.** (2016). A novel method to accurately locate and count large numbers of steps by photobleaching. *Mol. Biol. Cell*.
55. **Fintzi, J., Cui, X., Wakefield, J. & Minin, V. N.** (2017). Efficient data augmentation for fitting stochastic epidemic models to prevalence data. *JCGS*; **Touloupou et al.** (2020).
56. **Sgouralis, I. & Pressé, S.** (2017). An introduction to infinite HMMs for single-molecule data analysis. *Biophys. J.*, 112(10), 2021–2029.
57. **Lindén, M., Cisse, I. & Elf, J.** (2018). Variational algorithms for analyzing noisy multistate diffusion trajectories. *Biophys. J.*, 115(2), 305–314.
58. **Karslake, J. D. et al.** (2021). SMAUG: Analyzing single-molecule tracks with nonparametric Bayesian statistics. *Methods*, 193, 16–26.
59. **Heckert, A., Dahal, L., Tjian, R. & Darzacq, X.** (2022). Recovering mixtures of fast-diffusing states from short SPT (`saspt`). *eLife*, 11, e70169.
60. **Simon, F., Tinevez, J.-Y. & van Teeffelen, S.** (2023). ExTrack characterizes transition kinetics and diffusion in noisy localization data. *J. Cell Biol.*, 222(5), e202208059; **Simon et al.** (2026), `aTrack`, *eLife*, 13:RP99347.
61. **Federbush, G., Moscovich, A. & Bar-Sinai, Y.** (2024). Stochastic tethering HMM. *Phys. Rev. E*, 109, 034129.
62. **Clarkson, D. & Ambjörnsson, T.** (2025). Two-state diffusive identifiability limits. *J. Phys. A*.
63. **Stumpf-Fétizon, Łatuszyński, Palczewski & Roberts** (2025). Exact inference for discretely observed switching diffusions. *arXiv:2502.09126*.

### Machine Learning, Deep Learning & Simulation-Based Inference for SPT
64. **Zaheer, M. et al.** (2017). Deep Sets. *NeurIPS*; **Lee, J. et al.** (2019). Set Transformer. *ICML*.
65. **Linderman, S. W. et al.** (2017). Recurrent switching linear dynamical systems. *AISTATS*.
66. **Granik, N. et al.** (2019). Single-particle diffusion characterization by deep learning. *Biophys. J.*, 117(2), 185–192.
67. **Bo, S., Schmidt, F., Eichhorn, R. & Volpe, G.** (2019). Measurement of anomalous diffusion using RNNs. *Phys. Rev. E*, 100, 010102(R); **Argun, Volpe & Bo** (2021), `RANDI`.
68. **Cranmer, K., Brehmer, J. & Louppe, G.** (2020). The frontier of simulation-based inference. *PNAS*, 117(48), 30055–30062.
69. **Radev, S. T. et al.** (2020/2023). BayesFlow: Learning complex stochastic models with invertible neural networks. *IEEE TNNLS*, 33(4), 1452–1466.
70. **Muñoz-Gil, G. et al.** (2021). Objective comparison of methods to decode anomalous diffusion (AnDi Challenge 1). *Nature Communications*, 12, 6253.
71. **Seckler, H. & Metzler, R.** (2022). Bayesian deep learning for error estimation in the analysis of anomalous diffusion. *Nature Communications*, 13, 6717.
72. **Pineda, J. et al.** (2023). Geometric deep learning reveals the spatiotemporal features of microscopic motion (`MAGIK`). *Nature Machine Intelligence*, 5, 71–82.
73. **Requena, B. et al.** (2023). Continuous diffusivity regression (`STEP`). *Biophys. J.*, arXiv:2302.00410.
74. **Kæstel-Hansen, J. et al.** (2025). Deep learning-assisted analysis of single-particle tracking (`DeepSPT`). *Nature Methods*.
75. **Muñoz-Gil, G., Bachimanchi, H., Pineda, J. et al.** (2025). Quantitative evaluation of methods to analyze motion changes in single-particle experiments (AnDi Challenge 2). *Nature Communications*, 16, 6749.
76. **Wang, Zhang & Huang** (2025). Wavelet-scalogram sim-to-real transfer for SPT. *arXiv:2512.08510*.
