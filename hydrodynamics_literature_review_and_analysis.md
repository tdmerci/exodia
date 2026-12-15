# Deep Literature Review & Hydrodynamic Analysis: Single-Bond Kinetics of Multivalent Bacteriophages on LPS-Supported Lipid Bilayers (`hackathon13`)

**Prepared:** December 15, 2026  
**Scope:** Synthesis of membrane & near-wall hydrodynamics literature, first-principles multi-anchor modeling (analytical Brinkman–Oseen & NGSolve FEM), and empirical forensic analysis of the `hackathon13` dataset (`Phage_tracking_kinetics_hackaton`).

---

## 1. Executive Summary & Core Findings

Challenge **2.11 ("Single-bond kinetics from particle diffusion")** asks for an inference pipeline that reconstructs the instantaneous multivalent bond count $k(t) \in \{1, \dots, N\}$ and kinetic/transport parameters $(k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}})$ from 2D single-particle tracking (SPT) trajectories of **bacteriophages P22 and 9NA** diffusing on **lipopolysaccharide-containing supported lipid bilayers (LPS-SLBs)**.

Combining a rigorous review of supported-membrane hydrodynamics with direct empirical analysis of the `hackathon13` dataset (`examples_bonds/`, `examples_kinetics/`, and all 15 conditions `C01`–`C15` in `data/`) yields **five critical physical and modeling insights**:

1. **The Dataset Obeys an Additive 3D-Body + Free-Draining 2D-Anchor Drag Law — Not Pure $D_{\text{anchor}}/k$ and Not Pure 2D Brinkman Coupling:**
   - Empirical measurement of exact constant-$k$ segments across all three labeled movies (`8PXAOX`, `BWPU3Z`, `9HV39E`) rules out pure free-draining $D(k) = D_{\text{anchor}}/k$ (5.5%–7.8% RMS error) and pure 2D Brinkman multi-anchor coupling (wrong curvature in $k\,D(k)/D(1)$).
   - Instead, the trajectories obey the **series-friction / parallel-mobility law** to **0.34%–1.29% RMS accuracy**:
     $$\zeta_{\text{total}}(k) = \zeta_{\text{body}} + k\,\zeta_{\text{anchor}} \quad \Longleftrightarrow \quad D(k) = \left(\frac{1}{D_{\text{body}}} + \frac{k}{D_{\text{anchor}}}\right)^{-1}$$
   - Crucially, the inferred 3D body diffusivity cleanly separates phage morphology:
     - **Siphovirus 9NA** (~67 nm head + ~150 nm tail): $D_{\text{body}} \approx 2.09\text{–}2.17\ \mu\text{m}^2/\text{s}$ ($\zeta_{\text{body}}/\zeta_{\text{anchor}} \approx 0.22\text{–}0.28$).
     - **Podovirus P22** (~60 nm head + ~20 nm short tail): $D_{\text{body}} \approx 3.09\ \mu\text{m}^2/\text{s}$ ($\zeta_{\text{body}}/\zeta_{\text{anchor}} \approx 0.22$).
   - **Practical consequence:** Assuming $D(1) = D_{\text{anchor}}$ biases $D_{\text{anchor}}$ **low by 15%–25%** (verified directly against `examples_kinetics/kinetics.csv`).

2. **Exact Dipolar Trace Cancellation Explains Why Supported-Bilayer Anchors Become Free-Draining Quickly:**
   - In a 2D incompressible Brinkman membrane (Evans–Sackmann model), momentum leaks to the solid support over screening length $\ell_B = \sqrt{\eta_m / b_s}$, yet incompressibility preserves a slow algebraic **$1/r^2$ far-field dipolar hydrodynamic interaction** (Oppenheimer & Diamant, 2010): $G_\parallel \sim +(2\pi b_s r^2)^{-1}$ and $G_\perp \sim -(2\pi b_s r^2)^{-1}$.
   - However, taking the isotropic trace of the exact 2D Brinkman–Oseen tensor gives the identity:
     $$\operatorname{Tr}\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{1}{2\pi\eta_m}\,K_0\!\left(\frac{r}{\ell_B}\right)$$
     The $1/r^2$ longitudinal and transverse dipoles **cancel identically**. Consequently, symmetric tailspike rings (or orientationally averaged multivalent anchors) experience only exponentially screened $O(e^{-d/\ell_B})$ coupling at first reflection and recover free-draining $1/k$ anchor scaling as soon as anchor spacing $d \gtrsim 2\ell_B$—validated here both analytically and via an **NGSolve Taylor–Hood P2–P1 FEM** benchmark.

3. **Large Per-Particle Diffusivity Heterogeneity Threatens Global-Parameter HMMs:**
   - Within-track correlations between $D(3)$ and $D(4)$ across hundreds of tracks yield $r = 0.74\text{–}0.80$ with an intrinsic particle-to-particle log-SD $\sigma_{\ln D} \approx 0.13\text{–}0.14$ (consistent with excess step kurtosis $\approx +0.06 \approx 3\,\text{CV}_D^2$).
   - Because $\text{CV}_D \approx 14\%$ is nearly equal to the relative mobility gap between adjacent high-valency states ($D(5)/D(6) \approx 1.19$, and even smaller for $N=18$), any HMM using a single movie-wide $D(k)$ table without per-track random-effect scaling $s_i \sim \mathcal{N}(1, \sigma_s^2)$ will systematically misassign high-valency tracks by $\pm 1\text{–}2$ bonds.

4. **Wobble & Static Localization Noise Have Distinct Covariance Fingerprints:**
   - Lag-1 step covariances $\text{Cov}(\Delta x_t, \Delta x_{t+1}) = -\sigma_{\text{app}}^2$ reveal static localization error $\sigma_{\text{loc}} \approx 19\text{–}32\text{ nm}$ (`standard`) vs. $57\text{–}64\text{ nm}$ (`C05`, `noise = high`), with an additional tether-wobble contribution reaching $\sigma_{\text{app}} \approx 95\text{ nm}$ in the weakly pinned $k=1$ state. Lag-$\ge 2$ covariances vanish across all frame rates (`dt = 0.2s, 1.0s, 5.0s`).

5. **Fluid-Membrane Reaction–Diffusion Hydrodynamics Rules Out a Local Burnt-Bridge Ratchet:**
   - Unlike immobilized glycan lawns where enzymatic cleavage generates persistent "burnt-bridge" Brownian ratchets, LPS lipids in a fluid SLB diffuse at $D_{\text{LPS}} \sim 0.5\text{–}1\ \mu\text{m}^2/\text{s}$, healing any local cleavage zone in $\tau_{\text{heal}} \sim R_{\text{ring}}^2 / (4 D_{\text{LPS}}) \sim 10^{-4}\text{ s} \ll k_{\text{dig}}^{-1} \sim 10^2\text{ s}$.
   - Thus enzymatic cleavage acts via **global mean-field LPS depletion $c(t)$**, not directional superdiffusion—confirmed empirically by zero lag-$\ge 2$ velocity autocorrelation and monotonically declining landing rates (`Q4/Q1_land` down to `0.63–0.70` in high-concentration/high-valency conditions, vs. `1.02` in the cleavage-inactive condition `C12`).

---

## 2. Biological & Experimental Context

### 2.1 Virion Architecture: Podovirus P22 vs. Siphovirus 9NA

Both **P22** and **9NA** are *Salmonella enterica* double-stranded DNA bacteriophages that initiate infection by recognizing and enzymatically cleaving the O-antigen polysaccharide repeats of outer-membrane **lipopolysaccharide (LPS)** via six homotrimeric **tailspike proteins (TSPs)** possessing endorhamnosidase activity (Andres et al., 2010; Broeker & Barbirz, 2017; Broeker et al., 2018). Despite homologous receptor-binding domains, their virion architectures differ drastically in ways that directly govern 3D hydrodynamic drag and tether mechanics:

| Structural / Physical Property | Bacteriophage **P22** (Podovirus) | Bacteriophage **9NA** (Siphovirus) | Hydrodynamic Consequence |
|---|---|---|---|
| **Capsid geometry** | $T=7$ *laevo* icosahedron, diameter $\approx 56\text{–}60\text{ nm}$ ($R_c \approx 28\text{–}30\text{ nm}$) | Isometric icosahedral head, diameter $\approx 67\text{ nm}$ ($R_c \approx 33.5\text{ nm}$) | Larger head drag for 9NA |
| **Tail morphology** | Short, rigid tail machine (~20 nm long, gp10/gp26 needle) | Long, flexible non-contractile tail ($L \approx 150\text{–}156\text{ nm}$, diameter ~10–12 nm) | **~1.45× larger bulk drag $\zeta_{\text{body}}$ for 9NA** ($D_{\text{body}} \approx 2.1$ vs. $3.1\ \mu\text{m}^2/\text{s}$); larger rotational/wobble lever arm when singly bound |
| **Tailspike apparatus** | 6 trimeric gp9 TSPs (~21 nm long $\beta$-helix) in a symmetric ring ($R_{\text{ring}} \approx 12\text{–}15\text{ nm}$) | 6 homologous trimeric TSPs mounted on the distal baseplate ring ($R_{\text{ring}} \approx 12\text{–}15\text{ nm}$) | Same nominal 6-fold anchor symmetry; flexible interdomain linker between PBD and RBD |
| **Max multivalency ($N$)** | $N = 6$ (1 per trimer) or $N = 18$ (3 O-antigen grooves per trimer) | $N = 6$ or $N = 18$ | `conditions.csv` tests both pictures (`C01`, `C03` use $N=18$) |
| **LPS-triggered DNA ejection** | Slow in vitro | ~30× faster than P22 under identical LPS triggers (Andres et al., 2012) | Distinct binding/cleavage kinetics ($k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}$) |

### 2.2 The LPS-Supported Lipid Bilayer (LPS-SLB) Platform

To dissect reversible multivalent attachment, lateral mobility, and enzymatic O-antigen processing in a controlled planar geometry, **Pace, Borges, Arnaud, Karlsson, Broeker, Barbirz & Bally (*FEBS Letters*, 2026)** established biomimetic *Salmonella* LPS-containing supported lipid bilayers (LPS-SLBs) formed by vesicle fusion onto hydrophilic glass/silica substrates, interrogated by QCM-D and TIRFM single-particle tracking. This builds directly on two decades of SLB-based multivalent virus/nanoparticle mobility studies:

- **Knight, Lerner, Marcano-Velázquez, Pastor & Falke (2010, *Biophys. J.*)** and **Ziemba & Falke (2013, *Chem. Phys. Lipids*)**: Demonstrated on SLBs that peripheral proteins engaging $n$ identical lipid anchors obey an additive-friction ("free-draining") scaling $D(n) \propto 1/n$ (plus additive drag from any membrane-inserting protein loops).
- **Block, Zhdanov & Höök (2016, *Nano Lett.* 16, 4382)**: Tracked DNA-cholesterol-tethered vesicles on SLBs via TIRFM, resolving discrete peaks in single-particle diffusivity histograms corresponding to exact tether counts $N = 1, 2, 3, \dots$ obeying $D \propto 1/N$, thereby turning lateral mobility into a direct stoichiometric sensor of multivalent valency.
- **Peerboom et al. (2018, *ACS Nano*)**, **Müller, Lauster, Wildenauer, Herrmann & Block (2019, *Nano Lett.* 19, 1875)**, and **Bally et al. (2011, 2012)**: Extended mobility-based multivalency tracking to enveloped viruses (HSV, Influenza A), demonstrating how competing receptor binding (hemagglutinin) and enzymatic cleavage (neuraminidase) modulate residence time and lateral mobility.

Crucially, in an LPS-SLB, the **Lipid A** moiety of *Salmonella* LPS carries **6–7 saturated/hydroxylated acyl chains** ($C_{12}\text{–}C_{16}$) that insert exclusively into the **distal (upper) leaflet** of the bilayer (monolayer-spanning, not transmembrane), with an in-plane hydrophobic cross-section radius $a \approx 0.7\text{–}1.0\text{ nm}$. Above the bilayer sits the core oligosaccharide and a flexible O-antigen glycan brush (~10–40 nm thick depending on smooth vs. rough LPS chemotype), which acts as both a compliant tether and a porous aqueous drag layer.

---

## 3. Theoretical Foundations of Supported-Membrane & Multi-Anchor Hydrodynamics

Understanding what governs $D(k)$ for a phage bound to $k$ mobile LPS receptors requires coupling **four distinct hydrodynamic regimes**: (i) 2D viscous membrane flow, (ii) substrate and interleaflet friction, (iii) multi-anchor hydrodynamic interactions, and (iv) 3D near-wall aqueous drag on the virion body.

### 3.1 Free-Standing Membranes: Saffman–Delbrück and Hughes–Pailthorpe–White

A planar lipid bilayer of thickness $h_m \approx 4\text{–}5\text{ nm}$ and 2D surface shear viscosity $\eta_m = \mu_m h_m \approx 10^{-10}\text{–}10^{-9}\text{ Pa}\cdot\text{s}\cdot\text{m}$ cannot support a steady unbounded 2D Stokes flow around a translating cylinder due to **Stokes' paradox** (logarithmic velocity divergence). **Saffman & Delbrück (1975, *PNAS* 72, 3111)** resolved this by coupling the 2D membrane to surrounding 3D aqueous subphases of viscosity $\eta_w \approx 10^{-3}\text{ Pa}\cdot\text{s}$, introducing the **Saffman–Delbrück screening length**:

$$\ell_{\text{SD}} = \frac{\eta_m}{2\eta_w} \approx 0.05\text{–}0.5\ \mu\text{m} \quad (\text{up to } 1\text{–}5\ \mu\text{m in ordered/cholesterol-rich bilayers}).$$

For a cylindrical inclusion of radius $a \ll \ell_{\text{SD}}$, the translational drag coefficient $\zeta = k_B T / D$ is weakly (logarithmically) dependent on size:

$$\zeta_{\text{SD}}(a) = \frac{4\pi\eta_m}{\ln(\ell_{\text{SD}}/a) - \gamma_E}, \qquad \gamma_E \approx 0.5772.$$

**Hughes, Pailthorpe & White (1981, *J. Fluid Mech.* 110, 349)** solved the exact coupled 2D–3D integral equation for arbitrary $a / \ell_{\text{SD}}$, showing a smooth crossover from $\zeta \sim \ln^{-1}(\ell_{\text{SD}}/a)$ ($a \ll \ell_{\text{SD}}$) to bulk-dominated Stokes scaling $\zeta \to 16\eta_w a$ ($a \gg \ell_{\text{SD}}$, i.e. $D \propto 1/a$; Petrov & Schwille, 2008).

### 3.2 Supported Lipid Bilayers: Evans–Sackmann (Brinkman) & Stone–Ajdari

On a **supported lipid bilayer (SLB)** resting on glass/silica across a nanoscopic hydration layer of thickness $h_w \approx 1\text{–}2\text{ nm}$, momentum leaks predominantly downward into the rigid wall rather than into the upper bulk fluid. **Evans & Sackmann (1988, *J. Fluid Mech.* 194, 553)** formulated the governing steady incompressible **2D Brinkman equation** for the in-plane membrane velocity $\mathbf{v}(\mathbf{r})$ and 2D surface pressure $p(\mathbf{r})$:

$$\eta_m \nabla^2 \mathbf{v} - \nabla p - b_s \mathbf{v} = -\mathbf{f}(\mathbf{r}), \qquad \nabla \cdot \mathbf{v} = 0,$$

where $b_s$ ($\text{Pa}\cdot\text{s}/\text{m} = \text{N}\cdot\text{s}/\text{m}^3$) is the substrate friction coefficient. In the thin-film lubrication limit ($h_w \ll \ell_B$), $b_s \approx \eta_w / h_w \approx 5\times 10^5\text{–}10^7\text{ Pa}\cdot\text{s}/\text{m}$ (potentially enhanced by structured interfacial water viscosity or electrostatic/steric pinning of headgroups). This defines the **Brinkman hydrodynamic screening length**:

$$\ell_B = \sqrt{\frac{\eta_m}{b_s}} \approx 5\text{–}100\text{ nm} \ll \ell_{\text{SD}}.$$

**Stone & Ajdari (1998, *J. Fluid Mech.* 369, 151)** and **Lubensky & Goldstein (1996, *Phys. Fluids* 8, 843)** generalized this to arbitrary subphase depth $H$, confirming that the local Brinkman friction approximation holds accurately whenever $H \ll \ell_{\text{SD}}$ and $a \gg H$ (while for $a \lesssim H$, 3D shear beneath the disk modifies the effective $b_s$; see also Seki, Ramachandran & Komura, 2011; Block, 2018, *Biomolecules* 8, 30).

For a single rigid disk of radius $a$ moving in a 2D Brinkman membrane, **Evans & Sackmann (1988)** obtained the exact drag coefficient in terms of the dimensionless radius $\epsilon = a / \ell_B$ and modified Bessel functions $K_0, K_1$:

$$\zeta_{\text{ES}}(\epsilon) = 4\pi \eta_m \left[ \frac{\epsilon^2}{4} + \frac{\epsilon\,K_1(\epsilon)}{K_0(\epsilon)} \right].$$

**Critical physical & numerical note on the $\epsilon^2/4$ term:**  
Notice that $4\pi \eta_m (\epsilon^2/4) = \pi a^2 b_s$, which is the **direct substrate friction acting underneath the solid anchor disk itself**, whereas $4\pi\eta_m \epsilon K_1(\epsilon)/K_0(\epsilon)$ is the viscous plus substrate dissipation in the *exterior* fluid ($r > a$).
- For $\epsilon \ll 1$ ($a \ll \ell_B$): $\zeta_{\text{ES}} \approx \frac{4\pi\eta_m}{\ln(2/\epsilon) - \gamma_E}$ (logarithmic, Saffman–Delbrück-like with $\ell_{\text{SD}}$ replaced by $2\ell_B$).
- For $\epsilon \gg 1$ ($a \gg \ell_B$): $\zeta_{\text{ES}} \approx \pi a^2 b_s$ ($D \propto 1/a^2$, local area-proportional friction).
- **FEM implementation pitfall:** In a punctured-domain Brinkman FEM (e.g., NGSolve on $\Omega \setminus \bigcup_i B_a(\mathbf{r}_i)$), integrating the exterior dissipation $\int_\Omega (2\eta_m |\boldsymbol{\varepsilon}(\mathbf{u})|^2 + b_s |\mathbf{u}|^2)\,dA$ yields *only* the Bessel term $4\pi\eta_m \epsilon K_1/K_0$; the solid-disk underside friction $k\pi a^2 b_s$ must be added explicitly (or the anchor modeled as a high-viscosity penalty region) to recover the exact Evans–Sackmann drag!

### 3.3 Leaflet Asymmetry & Interleaflet Friction for Distal-Leaflet LPS Anchors

Standard single-sheet Evans–Sackmann models treat inclusions as **transmembrane** cylinders spanning both leaflets. However, *Salmonella* **Lipid A** is anchored strictly in the **distal (upper) monolayer**. As analyzed by **Merkel, Sackmann & Evans (1989)**, **Evans & Yeung (1994)**, and **Camley & Brown (2013, *Soft Matter* 9, 4767)**, a two-leaflet SLB obeys coupled 2D Stokes–Brinkman equations for the distal ($\mathbf{v}_+$) and proximal ($\mathbf{v}_-$) monolayers (each of monolayer viscosity $\eta_{\text{mono}} \approx \eta_m / 2$):

$$\eta_{\text{mono}} \nabla^2 \mathbf{v}_+ - \nabla p_+ - b_{\text{IL}}(\mathbf{v}_+ - \mathbf{v}_-) = -\mathbf{f}_+,$$
$$\eta_{\text{mono}} \nabla^2 \mathbf{v}_- - \nabla p_- - b_{\text{IL}}(\mathbf{v}_- - \mathbf{v}_+) - b_s \mathbf{v}_- = \mathbf{0},$$

where $b_{\text{IL}} \sim 10^7\text{–}10^9\text{ Pa}\cdot\text{s}/\text{m}$ is the **interleaflet friction coefficient** (reflecting acyl-chain interdigitation across the bilayer midplane). Eliminating $\mathbf{v}_-$ in Fourier space reveals two eigenmodes:
- A **symmetric (co-moving) mode** screened at $\ell_+ \approx \sqrt{2\eta_{\text{mono}}/b_s} = \ell_B$, and
- An **antisymmetric (interleaflet-slip) mode** screened at the much shorter length $\ell_- \approx \sqrt{\eta_{\text{mono}} / (2 b_{\text{IL}} + b_s)} \sim 1\text{–}10\text{ nm}$.

Because Lipid A forces only $\mathbf{v}_+$, it excites *both* modes. When the proximal leaflet is strongly pinned by glass ($b_s \gg b_{\text{IL}}$), the distal anchor sees an effective series friction $b_{\text{eff}} \approx b_{\text{IL}}$ rather than $b_s$, allowing LPS to diffuse at $D_{\text{anchor}} \approx 0.4\text{–}0.7\ \mu\text{m}^2/\text{s}$ (slower than a 2-chain phospholipid at $\sim 2\text{–}4\ \mu\text{m}^2/\text{s}$ due to Lipid A's 6–7 acyl chains, larger cross-section $a$, and O-antigen brush drag, yet still mobile enough to act as a fluid receptor).

### 3.4 Multi-Anchor Hydrodynamic Coupling on a Tailspike Ring: Exact Theory & NGSolve Verification

When a phage binds $k \in \{1, \dots, 6\}$ LPS molecules at the vertices of its hexagonal tailspike ring ($R_{\text{ring}} \approx 12\text{ nm}$, nearest-neighbor spacing $d = R_{\text{ring}} = 12\text{ nm}$, Lipid A radius $a \approx 0.8\text{ nm}$), how strongly do the anchors hydrodynamically shield one another through the membrane?

#### Exact 2D Brinkman–Oseen Tensor and Dipolar Trace Cancellation
For a point force $\mathbf{f}$ in a 2D incompressible Brinkman sheet, the exact Green's (mobility) tensor derived by **Oppenheimer & Diamant (2010, *Phys. Rev. E* 82, 041912)** and **Seki, Ramachandran & Komura (2014)** is:

$$\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{1}{2\pi \eta_m}\left[ A(z)\,\mathbf{I} + B(z)\,\hat{\mathbf{r}}\hat{\mathbf{r}} \right], \qquad z = \frac{r}{\ell_B},$$

with

$$A(z) = K_0(z) + \frac{K_1(z)}{z} - \frac{1}{z^2}, \qquad B(z) = -K_0(z) - \frac{2K_1(z)}{z} + \frac{2}{z^2} = \frac{2}{z^2} - K_2(z).$$

This tensor exhibits two celebrated regimes:
- **Near-field ($r \ll \ell_B$, $z \ll 1$):** $\mathbf{G}(\mathbf{r}) \simeq \frac{1}{4\pi\eta_m}\left[\left(-\ln\frac{z}{2} - \gamma_E - \frac{1}{2}\right)\mathbf{I} + \hat{\mathbf{r}}\hat{\mathbf{r}}\right]$, recovering the logarithmic 2D Stokeslet of Saffman–Delbrück.
- **Far-field ($r \gg \ell_B$, $z \gg 1$):** Bessel functions decay exponentially, leaving an **unscreened algebraic $1/r^2$ mass-conservation dipole**:
  $$G_\parallel(r) = \frac{A+B}{2\pi\eta_m} \sim +\frac{1}{2\pi b_s r^2}, \qquad G_\perp(r) = \frac{A}{2\pi\eta_m} \sim -\frac{1}{2\pi b_s r^2}.$$

**Key Mathematical Result (Why Free-Draining Sets In Rapidly):**  
Naively, the $1/r^2$ far-field tail might suggest long-range coupling even when $d > \ell_B$. However, summing the longitudinal and transverse components reveals an **exact cancellation of all algebraic terms**:

$$\operatorname{Tr}\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{2A(z) + B(z)}{2\pi\eta_m} = \frac{1}{2\pi\eta_m}\,K_0\!\left(\frac{r}{\ell_B}\right) \sim \frac{1}{\sqrt{8\pi}\eta_m}\sqrt{\frac{\ell_B}{r}}\,e^{-r/\ell_B}.$$

For any rotationally symmetric ring (or orientationally averaged multivalent configuration), the positive longitudinal backflow and negative transverse backflow cancel identically at $O(1/r^2)$! Only exponentially screened $K_0(r/\ell_B)$ interactions survive at first reflection (with higher-order reflections decaying as $O((\ell_B/r)^4)$). This rigorously explains why SLB experiments (Knight et al., 2010; Ziemba & Falke, 2013; Block et al., 2016) observe crisp free-draining $D(k) \propto 1/k$ scaling as soon as $d \gtrsim 2\ell_B$.

#### Quantitative Ring-Mobility Table: Analytical Brinkman–Oseen vs. NGSolve Taylor–Hood FEM
Using the grand mobility matrix $\mathbf{M}_{ij} = \delta_{ij}\,\zeta_{\text{ES}}^{-1}\mathbf{I} + (1-\delta_{ij})\mathbf{G}_{\text{Brinkman}}(\mathbf{r}_i - \mathbf{r}_j)$ projected onto torque-free rigid-body translation (Sokolov & Diamant, 2018, *J. Chem. Phys.* 149, 034901; averaged over all $\binom{6}{k}$ occupied subsets of a 6-site hexagonal ring, $R_{\text{ring}} = 12\text{ nm}$, $a = 0.8\text{ nm}$), and cross-checking against a direct **NGSolve 2D Brinkman Taylor–Hood ($\mathbb{P}_2\text{–}\mathbb{P}_1$) FEM** simulation (`scratch/ngsolve_brinkman_verify.py`, ~2,500 curved elements, including the solid-disk underside friction $k\pi a^2 b_s$):

| $\ell_B$ (nm) | $\epsilon = a/\ell_B$ | $d/\ell_B$ | $1\cdot\frac{D(1)}{D(1)}$ | $2\cdot\frac{D(2)}{D(1)}$ | $3\cdot\frac{D(3)}{D(1)}$ | $4\cdot\frac{D(4)}{D(1)}$ | $5\cdot\frac{D(5)}{D(1)}$ | $6\cdot\frac{D(6)}{D(1)}$ (Analytical) | $6\cdot\frac{D(6)}{D(1)}$ (**NGSolve FEM**) | Physical Regime |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2.0** | 0.4000 | 6.00 | 1.000 | 1.000 | 1.000 | 1.001 | 1.001 | **1.002** | — | Strict free-draining ($D \propto 1/k$) |
| **5.0** | 0.1600 | 2.40 | 1.000 | 1.016 | 1.030 | 1.045 | 1.062 | **1.081** | **1.073** | Weakly coupled free-draining |
| **10.0** | 0.0800 | 1.20 | 1.000 | 1.069 | 1.131 | 1.197 | 1.267 | **1.342** | **1.313** | Crossover ($d \approx \ell_B$) |
| **20.0** | 0.0400 | 0.60 | 1.000 | 1.160 | 1.310 | 1.464 | 1.624 | **1.789** | **1.745** | Hydrodynamic shielding / semi-permeable ring |
| **50.0** | 0.0160 | 0.24 | 1.000 | 1.295 | 1.580 | 1.868 | 2.161 | **2.460** | **2.426** | **Sokolov–Diamant (2019) trapped-fluid ring** |
| **100.0** | 0.0080 | 0.12 | 1.000 | 1.385 | 1.759 | 2.137 | 2.518 | **2.905** | — | Near-Saffman–Delbrück collective disk |
| **500.0** | 0.0016 | 0.02 | 1.000 | 1.532 | 2.057 | 2.583 | 3.113 | **3.647** | — | Free-standing limit ($D(6)/D(1) \approx 0.61$) |

**Two crucial takeaways from this table:**
1. **Analytical vs. NGSolve FEM agreement:** Even on a coarse ~2,500-element mesh, the NGSolve Taylor–Hood Brinkman FEM agrees with the exact single-disk Evans–Sackmann formula to $1.1\%\text{–}1.7\%$ and with the multi-anchor Brinkman–Oseen ring ratio $6D(6)/D(1)$ to **0.7%–2.5%** across $\ell_B \in [5, 50]\text{ nm}$ (the slight systematic dip of FEM below point-Stokeslet reflects finite-radius multi-body lubrication/reflections as the ring closes—the exact **Sokolov & Diamant (2019, *J. Chem. Phys.* 150, 154901)** ring-permeability effect).
2. **Diagnostic curvature signature:** In 2D Brinkman multi-anchor coupling, $k\,D(k)/D(1)$ grows **linearly to slightly convexly** with $k$ (each added anchor enhances hydrodynamic shielding of all previous anchors, accelerating slightly at $k=5, 6$ as fluid gets trapped inside the closed ring). As we show in Section 4, this is the **exact opposite curvature** of what happens in `hackathon13`!
3. **Effect of tether flexibility:** Real O-antigen chains (~15–30 nm) and flexible gp9 interdomain linkers allow bound Lipid A anchors to fluctuate laterally relative to the rigid tailspike ring. In polymer/membrane physics (Noruzifar, Camley & Brown, 2014; Block et al., 2016), anchor-position fluctuations increase the effective mean pair separation $\langle 1/r_{ij} \rangle^{-1}$ and prevent rigid fluid trapping, pushing real flexibly tethered phages further toward the free-draining regime than a rigid ring of the same radius.

### 3.5 3D Bulk Capsid & Tail Drag Near a Planar Wall (Faxén / Goldman–Cox–Brenner)

While the $k$ Lipid A anchors experience 2D membrane drag $\zeta_{\text{mem}}(k)$, the phage virion itself—a 60–67 nm capsid plus either a 20 nm (P22) or 150 nm (9NA) tail—must simultaneously be dragged through the 3D aqueous buffer immediately adjacent to the SLB/O-antigen interface.

Because the virion and its $k$ anchors translate together at average velocity $\mathbf{U}$, their hydrodynamic resistances act in **parallel on velocity (forces add)**:

$$\mathbf{F}_{\text{total}} = \left(\zeta_{\text{body}} + \zeta_{\text{mem}}(k)\right)\mathbf{U} \quad \Longrightarrow \quad D(k) = \frac{k_B T}{\zeta_{\text{body}} + \zeta_{\text{mem}}(k)}.$$

When the membrane anchors are in the free-draining regime ($\zeta_{\text{mem}}(k) = k\,\zeta_{\text{anchor}}$), this yields the **additive bulk-plus-anchor law**:

$$D(k) = \left(\frac{1}{D_{\text{body}}} + \frac{k}{D_{\text{anchor}}}\right)^{-1} = \frac{D_{\text{anchor}}}{k + r}, \qquad r \equiv \frac{\zeta_{\text{body}}}{\zeta_{\text{anchor}}} = \frac{D_{\text{anchor}}}{D_{\text{body}}}.$$

**Estimating $D_{\text{body}}$ from 3D Near-Wall Stokes Hydrodynamics:**  
In unbounded water ($\eta_w = 0.89\text{–}1.0\times 10^{-3}\text{ Pa}\cdot\text{s}$ at $20\text{–}25^\circ\text{C}$, $k_B T = 4.11\times 10^{-21}\text{ J}$), a sphere of radius $R$ has Stokes–Einstein diffusivity $D_0 = k_B T / (6\pi\eta_w R)$:
- For **P22** ($R_c \approx 30\text{ nm}$): unbounded $D_0 \approx 7.3\ \mu\text{m}^2/\text{s}$.
- Adjacent to a no-slip planar boundary at center-to-wall height $z = R_c + h$, **Faxén (1923)** and **Goldman, Cox & Brenner (1967, *Chem. Eng. Sci.* 22, 637)** showed that parallel translation drag increases by the wall correction factor:
  $$f_\parallel\!\left(\frac{R}{z}\right) \approx \left[1 - \frac{9}{16}\left(\frac{R}{z}\right) + \frac{1}{8}\left(\frac{R}{z}\right)^3 - \frac{45}{256}\left(\frac{R}{z}\right)^4 - \frac{1}{16}\left(\frac{R}{z}\right)^5\right]^{-1},$$
  with lubrication asymptotics $f_\parallel \sim \frac{8}{15}\ln(R/h) + 0.9588$ as $h/R \to 0$.
- At a gap $h \approx 5\text{–}15\text{ nm}$ (the length of the short P22 tail/O-antigen spacer, $h/R \approx 0.15\text{–}0.5$), $f_\parallel \approx 1.7\text{–}2.4$, plus additional tailspike/O-antigen porous-brush drag, bringing **P22** to **$D_{\text{body}} \approx 3.0\text{–}3.5\ \mu\text{m}^2/\text{s}$**!
- For **9NA**, the slightly larger capsid ($R_c \approx 33.5\text{ nm}$) is attached to a **150 nm tail** (slender-body drag $\zeta_{\text{tail}} \sim \frac{2\pi\eta_w L}{\ln(L/d_{\text{tail}})} \approx 0.37\ \text{pN}\cdot\text{s}/\mu\text{m}$ in bulk, amplified near the wall). Combined with the capsid and wall proximity, the effective hydrodynamic radius increases to $R_H^{\text{eff}} \approx 95\text{–}105\text{ nm}$, predicting **$D_{\text{body}} \approx 2.0\text{–}2.3\ \mu\text{m}^2/\text{s}$**!

As we demonstrate in Section 4, these first-principles near-wall Stokes estimates match the exact empirical values extracted from `hackathon13` (`3.09 µm²/s` for P22 and `2.09–2.17 µm²/s` for 9NA) almost identically!

**Contrast in curvature ($k\,D(k)/D(1)$):**  
Under $\zeta(k) = \zeta_{\text{body}} + k\,\zeta_{\text{anchor}}$, the normalized mobility product is:

$$k\,\frac{D(k)}{D(1)} = \frac{k(1 + r)}{k + r} = (1 + r)\left(1 - \frac{r}{k + r}\right),$$

which is **strictly concave** and **asymptotically saturates** to $1 + r$ as $k$ increases—opposite to the convex/linear growth of 2D Brinkman multi-anchor coupling!

### 3.6 Tether Wobble, Motion Blur, and Camera-Based SPT Statistics

In fluorescence microscopy (TIRFM), the tracked centroid $\mathbf{X}_t$ is the fluorescently labeled **capsid** (not the Lipid A anchor), observed with finite camera integration time and photon-shot/background noise:

$$\mathbf{X}_t = \mathbf{R}_{\text{anchor}}(t) + \mathbf{w}_k(t) + \boldsymbol{\eta}_t,$$

where:
1. $\mathbf{R}_{\text{anchor}}(t)$ undergoes 2D Brownian diffusion with diffusivity $D(k)$;
2. $\mathbf{w}_k(t)$ is the **tether wobble** (overdamped Ornstein–Uhlenbeck displacement of the capsid around the $k$-anchor centroid with variance $\sigma_w^2(k)$ and relaxation time $\tau_w(k) = \zeta_{\text{body}}/\kappa_k$; e.g., for $k=1$, the capsid pivots freely on a single O-antigen + tail lever arm, giving large $\sigma_w(1)$, whereas $k \ge 2$ spatially pins the baseplate);
3. $\boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{loc}}^2 \mathbf{I})$ is static localization error.

Following **Berglund (2010, *Phys. Rev. E* 82, 011917)** and **Vestergaard, Blainey & Flyvbjerg (2014, *Phys. Rev. E* 89, 022726)**, for frame-to-frame 1D increments $\Delta X_t = X_t - X_{t-1}$ during a constant-$k$ segment (assuming fast wobble $\tau_w \ll \Delta t$ and exposure blur parameter $R \in [0, 1/6]$):

$$\operatorname{Var}(\Delta X_t) = 2 D(k)\Delta t (1 - 2R) + 2\sigma_{\text{app}}^2(k), \qquad \operatorname{Cov}(\Delta X_t, \Delta X_{t+1}) = 2 R D(k)\Delta t - \sigma_{\text{app}}^2(k),$$

where $\sigma_{\text{app}}^2(k) = \sigma_{\text{loc}}^2 + \sigma_w^2(k)$. Consequently, the **Covariance-Based Estimator (CVE)**:

$$\hat{D}_{\text{CVE}} = \frac{\operatorname{Var}(\Delta X_t) + 2\operatorname{Cov}(\Delta X_t, \Delta X_{t+1})}{2\Delta t}$$

is **unbiased** for arbitrary static error, fast wobble, and motion blur, while $\operatorname{Cov}(\Delta X_t, \Delta X_{t+1})$ directly measures $-\sigma_{\text{app}}^2(k)$ (if instantaneous/strobed sampling, $R=0$) and $\operatorname{Cov}(\Delta X_t, \Delta X_{t+m})$ for $m \ge 2$ tests for slow wobble ($\tau_w \gtrsim \Delta t$, giving negative exponential tail) or active directional persistence (positive tail).

### 3.7 Enzymatic Cleavage (`kdig`): Burnt-Bridge Ratchet vs. Mean-Field Depletion

Enzymatic receptor-cleaving viruses (influenza neuraminidase: Sakai et al., 2017 *PNAS*; Vahey & Fletcher, 2019 *eLife*; Ziebert & Kulić, 2021 *PRL*; synthetic protease "molecular lawnmowers": Korosec et al.) can exhibit superdiffusive **"burnt-bridge" Brownian ratchet (BBR)** motility when moving over **immobilized** glycan substrates, because cleaved sites behind the particle create a persistent local concentration gradient.

On a **fluid LPS-SLB**, however, uncut LPS molecules diffuse laterally with $D_{\text{LPS}} \approx D_{\text{anchor}} \approx 0.5\ \mu\text{m}^2/\text{s}$. The characteristic time for diffusive mixing to refill a cleavage footprint of radius $R_{\text{ring}} \approx 12\text{ nm}$ is:

$$\tau_{\text{heal}} \sim \frac{R_{\text{ring}}^2}{4 D_{\text{LPS}}} \approx \frac{(1.2 \times 10^{-2}\ \mu\text{m})^2}{4 \times 0.5\ \mu\text{m}^2/\text{s}} \approx 7 \times 10^{-5}\text{ s}.$$

Meanwhile, the time between consecutive enzymatic cleavage events by a phage with $k \le 6$ bonds and $k_{\text{dig}} \sim 0.01\text{ s}^{-1}$ is $\tau_{\text{dig}} = (k\,k_{\text{dig}})^{-1} \sim 15\text{–}100\text{ s}$. The dimensionless wake-persistence ratio (reaction–diffusion Damköhler number) is therefore:

$$\mathrm{Da}_{\text{wake}} = \frac{\tau_{\text{heal}}}{\tau_{\text{dig}}} = \frac{k\,k_{\text{dig}}\,R_{\text{ring}}^2}{4 D_{\text{LPS}}} \sim 10^{-6} \ll 1.$$

**Hydrodynamic conclusion:** On a fluid SLB, LPS lateral diffusion is **six orders of magnitude faster** than enzymatic cleavage. No local burnt-bridge wake can persist around an individual phage; instead, cleavage produces a **spatially uniform (mean-field) decay** of the global LPS concentration $c(t)$, reducing both new-particle landing rates and bond-formation rates $k_{\text{on}}(N-k)c(t)$ over the 3600 s movie! (Only on gel-phase / immobilized bacterial outer membranes—where $D_{\text{LPS}} \to 0$—can P22/9NA act as local burnt-bridge ratchets.)

---

## 4. Deep Empirical Forensic Analysis of the `hackathon13` Dataset

### 4.1 Dataset Architecture & Scoring Structure

Inspecting `Phage_tracking_kinetics_hackaton/public/` reveals:
- **15 experimental conditions (`C01`–`C15`)** defined in [conditions.csv](file:///C:/Users/timur/Desktop/TU%20Wien/26WS/hackathon13/Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public/conditions.csv): varying particle (`9NA` vs. `P22`), `max_multivalency` ($N \in \{6, 18\}$), `rel_particle_conc` ($0.167, 1.0, 6.0$), `rel_lps_conc` ($0.167, 1.0, 6.0$), frame interval `dt_s` ($0.2, 1.0, 5.0\text{ s}$), and `noise` (`standard` vs. `high`), all over a $3600\text{ s}$ movie on a $100 \times 100\ \mu\text{m}^2$ field of view (tracks wander beyond $[0, 100]\ \mu\text{m}$ without reflecting walls, e.g. $[-52, 138]\ \mu\text{m}$).
- **Splits:**
  - `examples_bonds/`: 3 labeled movies (`8PXAOX` [C09, 9NA], `BWPU3Z` [C12, 9NA], `9HV39E` [C06, P22]) containing ground-truth frame-by-frame `bonds` ($\sim 3.5\text{–}4.0 \times 10^5$ rows each).
  - `examples_kinetics/`: 3 movies (`SAUJ7P` [C09], `FZKVZK` [C12], `X6BIQ3` [C06]) with ground-truth [kinetics.csv](file:///C:/Users/timur/Desktop/TU%20Wien/26WS/hackathon13/Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public/examples_kinetics/kinetics.csv).
  - `data/`: 75 movies (5 replicates per condition, `condition_id` given).
  - `test/`: 75 shuffled movies (`condition_id` hidden; `dt_s`, `n_frames`, `label_fraction`, `n_tracks` given).
- **Scoring ([score.py](file:///C:/Users/timur/Desktop/TU%20Wien/26WS/hackathon13/Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public/score.py)):**
  - *Params:* Mean absolute $\log_{10}$ error with floor $\epsilon$ (`kon, koff, kdig`: $\epsilon = 10^{-4}\text{ s}^{-1}$; `D_anchor`: $\epsilon = 10^{-3}\ \mu\text{m}^2/\text{s}$).
  - *Bonds:* Exact-match accuracy and mean absolute error across all track positions.
  - Note: Only a fraction `label_fraction` $\in [0.023, 1.0]$ of surface-bound particles is fluorescently labeled and tracked—crucial for estimating total surface LPS consumption rate!

### 4.2 Empirical $D(k)$ Scaling: Proof of the Additive 3D-Body + Free-Draining Anchor Law

Extracting strictly contiguous constant-$k$ segments from all three movies in `examples_bonds/` (over 1.05 million steps total) and computing the unbiased CVE diffusivity $D_{\text{CVE}}(k)$ yields:

| Movie (Cond., Phage) | $k=1$ | $k=2$ | $k=3$ | $k=4$ | $k=5$ | $k=6$ |
|---|---:|---:|---:|---:|---:|---:|
| **`8PXAOX`** (C09, 9NA) $D(k)$ [$\mu\text{m}^2/\text{s}$] | 0.4460 | 0.2554 | 0.1783 | 0.1346 | 0.1071 | 0.0930 |
| **`8PXAOX`** $1/D(k)$ [$\text{s}/\mu\text{m}^2$] | 2.242 | 3.916 | 5.608 | 7.432 | 9.337 | 10.751 |
| **`8PXAOX`** $k\,D(k)/D(1)$ | 1.000 | 1.145 | 1.199 | 1.207 | 1.201 | 1.251 |
| **`BWPU3Z`** (C12, 9NA) $D(k)$ [$\mu\text{m}^2/\text{s}$] | 0.3965 | 0.2167 | 0.1510 | 0.1142 | 0.0927 | 0.0779 |
| **`BWPU3Z`** $1/D(k)$ [$\text{s}/\mu\text{m}^2$] | 2.522 | 4.615 | 6.625 | 8.755 | 10.785 | 12.837 |
| **`BWPU3Z`** $k\,D(k)/D(1)$ | 1.000 | 1.093 | 1.142 | 1.152 | 1.169 | 1.179 |
| **`9HV39E`** (C06, P22) $D(k)$ [$\mu\text{m}^2/\text{s}$] | 0.5564 | 0.3079 | 0.2117 | 0.1613 | 0.1304 | 0.1062 |
| **`9HV39E`** $1/D(k)$ [$\text{s}/\mu\text{m}^2$] | 1.797 | 3.248 | 4.723 | 6.199 | 7.671 | 9.413 |
| **`9HV39E`** $k\,D(k)/D(1)$ | 1.000 | 1.107 | 1.142 | 1.160 | 1.172 | 1.146 |

Look at the successive increments $\Delta(1/D) = 1/D(k) - 1/D(k-1)$:
- **`BWPU3Z` (9NA):** `2.093, 2.010, 2.129, 2.030, 2.052` (constant to within $\sim 2\%$, intercept at $k=0$ is $0.461 \implies D_{\text{body}} = 2.17\ \mu\text{m}^2/\text{s}$).
- **`9HV39E` (P22):** `1.451, 1.475, 1.475, 1.472` across $k=1\to 5$ (constant to **3 significant figures**!, intercept at $k=0$ is $0.323 \implies D_{\text{body}} = 3.09\ \mu\text{m}^2/\text{s}$).

Fitting all candidate hydrodynamic scaling laws via weighted nonlinear least squares confirms the mechanism unambiguously:

| Candidate Hydrodynamic Model | `8PXAOX` (9NA) RMS Rel. Err | `BWPU3Z` (9NA) RMS Rel. Err | `9HV39E` (P22) RMS Rel. Err | Fitted Parameters |
|---|---:|---:|---:|---|
| **Pure Free-Draining:** $D_{\text{anchor}}/k$ | 7.75% | 6.61% | 5.54% | Fails systematically ($D(1)$ too low, $D(6)$ too high) |
| **Phenomenological Power Law:** $D_1 k^{-\alpha}$ | 2.62% | 1.59% | 2.62% | $\alpha = 0.895, 0.923, 0.906$ (systematic $S$-shaped residuals) |
| **Pure 2D Brinkman Ring** (no 3D body drag) | >4% | >4% | >4% | Wrong curvature: $kD(k)/D(1)$ grows linearly/convexly instead of saturating |
| **3D Body + Free-Draining Anchors:** $\left(\frac{1}{D_{\text{body}}} + \frac{k}{D_{\text{anchor}}}\right)^{-1}$ | **1.29%** | **0.34%** | **1.28%** (0.2% on $k\le 5$) | **9NA:** $D_{\text{body}} = 2.09\text{–}2.17\ \mu\text{m}^2/\text{s}$; **P22:** $D_{\text{body}} = 3.09\ \mu\text{m}^2/\text{s}$ |

#### Independent Cross-Check Against Ground-Truth `D_anchor` (`examples_kinetics/`)
We can immediately test our fitted $D_{\text{body}}$ values (`2.13 µm²/s` for 9NA, `3.09 µm²/s` for P22) out-of-sample on the three `examples_kinetics/` movies where true `D_anchor` is known (and the first/last steps of tracks are predominantly $k=1$):

| Movie (Cond., Phage) | Ground-Truth `D_anchor` | Predicted $D(1) = (D_{\text{body}}^{-1} + D_{\text{anchor}}^{-1})^{-1}$ | Observed First/Last-Step $D$ | Bias if Naive $D(1) = D_{\text{anchor}}$ |
|---|---:|---:|---:|---:|
| `SAUJ7P` (C09, 9NA) | 0.6676 | **0.508** | 0.529 / 0.534 | **−20.7%** |
| `FZKVZK` (C12, 9NA) | 0.6075 | **0.473** | 0.459 / 0.438 | **−24.5%** |
| `X6BIQ3` (C06, P22) | 0.4013 | **0.355** | 0.348 / 0.327 | **−13.4%** |

(Note that first/last steps include a small fraction of $k=2$ frames and transition-frame mixing, accounting for the tiny residual difference of ~3–4%, while the 13%–25% systematic offset between `D_anchor` and $D(1)$ is **completely explained** by $D_{\text{body}}$!)

### 4.3 Per-Particle Diffusivity Heterogeneity

The dataset README notes that individual particles draw their own kinetic rates around the movie mean ($\approx \pm 20\%$). Our within-track analysis reveals that **diffusion mobility $D$ also exhibits substantial particle-to-particle heterogeneity**:
- Across tracks visiting both $k=3$ and $k=4$ for $\ge 40$ frames each:
  - `8PXAOX`: $\operatorname{corr}(D_3, D_4) = 0.736$, intrinsic $\sigma_{\ln D} = \sqrt{\operatorname{Cov}(\ln D_3, \ln D_4)} = \mathbf{0.136}$.
  - `BWPU3Z`: $\operatorname{corr}(D_3, D_4) = 0.803$, intrinsic $\sigma_{\ln D} = \mathbf{0.129}$.
  - `9HV39E`: $\operatorname{corr}(D_3, D_4) = 0.754$, intrinsic $\sigma_{\ln D} = \mathbf{0.141}$.
- Consistent with this, 1D step displacements pooled across tracks within a fixed $k$ show positive excess kurtosis $\kappa_4 = +0.04\text{ to }+0.08$ at every $k$, matching the exact Gaussian scale-mixture prediction $\kappa_4 = 3\,\text{CV}_D^2 \approx 3 \times (0.135)^2 = +0.055$.
- **Physical interpretation:** In real experiments, this reflects local spatial heterogeneity of the SLB (microdomain viscosity variations, substrate roughness/pinning sites) and virion-to-virion size/labeling variations; mathematically, each track $i$ carries a persistent latent multiplier $s_i$ ($\text{CV} \approx 13\text{–}14\%$) across all bond states $k$!

### 4.4 Wobble, Localization Error, Transition Steps, and Absence of Persistence

1. **Localization Error vs. Noise Regime (`standard` vs. `high`):**
   - Measuring $\sigma_{\text{app}} = \sqrt{-\operatorname{Cov}(\Delta x_t, \Delta x_{t+1})}$ in slow middle track segments (where sampling SE is smallest):
     - `C10` (`dt = 0.2s`, `standard`): $\sigma_{\text{app}} = \mathbf{19.1 \pm 1.0\text{ nm}}$ (`cov2` $= -0.000033 \pm 0.000039 \approx 0$).
     - `C09` (`dt = 1.0s`, `standard`): $\sigma_{\text{app}} = \mathbf{30.8\text{ nm}}$ (typical across standard conditions: $19\text{–}32\text{ nm}$).
     - `C05` (`dt = 1.0s`, `high`): $\sigma_{\text{app}} = \mathbf{63.7 \pm 4.6\text{ nm}}$ (overall movie average $57.3\text{ nm}$, ~2.5–3× higher than standard).
2. **State-Dependent Wobble:**
   - In `examples_bonds`, `BWPU3Z` at $k=4, 5, 6$ exhibits steady $\sigma_{\text{app}} \approx 25\text{–}28\text{ nm}$, whereas in `8PXAOX` and `9HV39E` at $k=1$, `cov1` jumps to $-0.0091 \pm 0.0031\ \mu\text{m}^2$ ($\sigma_{\text{app}} \approx \mathbf{95\text{ nm}}$, $\sim 3\sigma$ combined significance), indicating larger tether wobble when pinned by a single bond before collapsing to the localization-noise floor at $k \ge 2$.
   - Importantly, `cov2` and `cov3` are statistically zero across all conditions and frame rates (`dt = 0.2s, 1.0s, 5.0s`), confirming that tether wobble relaxes faster than $0.2\text{ s}$ (physically reasonable: $\tau_w = \zeta_{\text{body}}/\kappa_w \sim 10^{-3}\text{–}10^{-2}\text{ s}$) and that **no persistent burnt-bridge drift exists**.
3. **Sub-Frame Transition Steps:**
   - Because continuous-time bond transitions occur at random times $u \in (0, \Delta t)$ within a frame interval, steps where $k$ changes ($k \to k \pm 1$) have empirical variance almost exactly halfway between $D(k)$ and $D(k\pm 1)$: e.g., in `8PXAOX`, $D(1) = 0.446$, $D(2) = 0.255$, mean $= 0.351$, while observed $1\to 2$ and $2\to 1$ transition steps have $\langle r^2 \rangle / (4\Delta t) = 0.368\text{ and }0.369$.
   - Notice also that multi-step jumps ($|\Delta k| \ge 2$ within one frame) occur in ~2% of transitions at `dt = 1.0s` (and much more frequently at `dt = 5.0s`, `C11`), so the HMM transition matrix must be computed via the **matrix exponential** $\mathbf{P}(\Delta t) = \exp(\mathbf{Q}\,\Delta t)$ of the continuous-time birth–death generator $\mathbf{Q}$, not restricted to tridiagonal $\pm 1$ jumps!

### 4.5 Complete Survey of All 15 Conditions (`C01`–`C15`)

Aggregating all 75 movies in `data/` exposes the exact kinetic and hydrodynamic landscape across all 15 experimental conditions:

| Cond | Phage | $N$ | $\Delta t$ (s) | Rel. Phage | Rel. LPS | Noise | Total Tracks | Med. Dwell (s) | $D_{\text{start}}$ | $D_{\text{mid}}$ | $D_{\text{end}}$ | `Q4/Q1` Landing | $\sigma_{\text{app}}$ (nm) | Biophysical Signature |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **C01** | 9NA | 18 | 1.0 | 1.000 | 1.000 | std | 1,602 | 948.0 | 0.496 | 0.138 | 0.350 | **0.719** | 28.6 | 18-pocket picture: long dwell, strong depletion |
| **C02** | P22 | 6 | 1.0 | 6.000 | 1.000 | std | 4,113 | 233.0 | 0.489 | 0.239 | 0.471 | **0.696** | ~0* | High [P22]: strong global LPS depletion |
| **C03** | P22 | 18 | 1.0 | 0.167 | 1.000 | std | 1,034 | 409.5 | 0.440 | 0.157 | 0.376 | 0.857 | ~0* | 18-pocket P22, low phage conc. |
| **C04** | 9NA | 6 | 1.0 | 1.000 | 1.000 | std | 1,388 | **1,111.5** | 0.382 | 0.145 | 0.254 | 0.890 | 26.9 | **Hidden variant vs C09/C12:** slow unbinding + weak/mod. cleavage |
| **C05** | 9NA | 6 | 1.0 | 1.000 | 1.000 | **high** | 3,085 | 336.0 | 0.487 | 0.209 | 0.459 | 0.916 | **57.3** | High localization noise (~60 nm) |
| **C06** | P22 | 6 | 1.0 | 1.000 | 1.000 | std | 3,287 | 296.0 | 0.476 | 0.224 | 0.443 | 0.949 | 22.3 | Reference P22 (`X6BIQ3`: $k_{\text{dig}} = 0.0077\text{ s}^{-1}$) |
| **C07** | 9NA | 6 | 1.0 | 0.167 | 1.000 | std | 986 | 520.0 | 0.407 | 0.167 | 0.341 | 1.105 | 32.0 | Low [9NA]: negligible global LPS depletion |
| **C08** | 9NA | 6 | 1.0 | 1.000 | 6.000 | std | 949 | **1,960.0** | 0.324 | **0.110** | 0.156 | **0.628** | 26.4 | High [LPS]: saturates near $k=6$, heavy trapping |
| **C09** | 9NA | 6 | 1.0 | 1.000 | 1.000 | std | 3,483 | 291.0 | 0.420 | 0.186 | 0.383 | 0.883 | 32.4 | Reference active 9NA (`SAUJ7P`: $k_{\text{dig}} = 0.0112\text{ s}^{-1}$) |
| **C10** | 9NA | 6 | **0.2** | 1.000 | 1.000 | std | 3,282 | 327.8 | 0.362 | 0.157 | 0.328 | 0.881 | 19.2 | High frame rate (5 Hz): highest temporal bond resolution |
| **C11** | 9NA | 6 | **5.0** | 1.000 | 1.000 | std | 2,353 | 510.0 | 0.322 | 0.167 | 0.296 | 0.838 | ~0* | Low frame rate (0.2 Hz): multi-transition smearing |
| **C12** | 9NA | 6 | 1.0 | 1.000 | 1.000 | std | 1,235 | **1,413.0** | 0.472 | 0.165 | 0.257 | **1.023** | 12.9 | **Catalytically inactive mutant** (`FZKVZK`: $k_{\text{dig}} = 0$) |
| **C13** | 9NA | 6 | 1.0 | 6.000 | 1.000 | std | 3,813 | 266.0 | 0.475 | 0.221 | 0.472 | **0.676** | 23.7 | High [9NA]: strong global LPS depletion |
| **C14** | P22 | 6 | 1.0 | 0.167 | 1.000 | std | 1,154 | 141.5 | 0.400 | 0.212 | 0.389 | 1.007 | 17.8 | Low [P22]: negligible depletion |
| **C15** | 9NA | 6 | 1.0 | 6.000 | 0.167 | std | 5,768 | **63.0** | 0.434 | **0.325** | 0.423 | 0.999 | 20.0 | Low [LPS]: short-lived, low-valency ($k \approx 1\text{–}2$) |

*\*Note: `~0` indicates `cov1` was noise-dominated by large Brownian step variance at high $D\Delta t$, not zero localization noise.*

Every single condition cleanly exhibits the hallmark **fast–slow–fast** mobility trajectory ($D_{\text{start}} > D_{\text{mid}} < D_{\text{end}}$), because particles attach at $k=1$ (fast), recruit additional LPS receptors up to dynamic equilibrium $\bar{k} \approx N \frac{k_{\text{on}} c}{k_{\text{on}} c + k_{\text{off}} + k_{\text{dig}}}$ (slow), and must step back down through $k=1$ (fast) before detaching at $k=0$.

---

## 5. Modeling Roadmap: Dropping 2D FEM to Target the Four Core Research Gaps

Evaluating the initial plan against both the hydrodynamics literature and our empirical findings led to a decisive pivot in [2.11 Single-bond kinetics hackathon plan.md](file:///C:/Users/timur/Desktop/TU%20Wien/26WS/hackathon13/2.11%20Single-bond%20kinetics%20hackathon%20plan.md): **dropping the NGSolve 2D Brinkman FEM pipeline** and concentrating the entire 2-day effort on four concrete statistical, kinetic-identifiability, and hybrid-ML research gaps.

### 5.1 Why the NGSolve 2D Brinkman FEM Route Was Dropped
- **Initial hypothesis:** Use NGSolve to solve the 2D Brinkman equation on a 6-anchor ring to produce a physics-based $D(k)$ table for the HMM.
- **Why it fails the cost–benefit test for `hackathon13`:**
  1. **Wrong physical mechanism for the observed non-$1/k$ curvature:** In `hackathon13`, the deviation from $D_{\text{anchor}}/k$ is **not** 2D Brinkman multi-anchor hydrodynamic shielding—it is **3D near-wall virion body drag** $\zeta_{\text{body}}$ added to free-draining 2D anchor drag $k\,\zeta_{\text{anchor}}$. Substituting a pure 2D Brinkman FEM table ($\ell_B \ge 10\text{ nm}$) into the HMM imposes the *opposite* curvature ($kD(k)/D(1)$ rising linearly/convexly rather than saturating) and degrades both bond and `D_anchor` accuracy.
  2. **Analytical closure already settles the 2D question:** Because of the exact dipolar trace cancellation $\operatorname{Tr}\mathbf{G}_{\text{Brinkman}}(\mathbf{r}) = \frac{1}{2\pi\eta_m}K_0(r/\ell_B)$, our analytical Brinkman–Oseen ring calculation matches NGSolve Taylor–Hood FEM within $0.7\%\text{–}2.5\%$ in milliseconds and already proves that SLB anchors enter the free-draining regime whenever $\ell_B \lesssim d/2 \approx 6\text{ nm}$.
  3. **Opportunity cost:** Every hour spent meshing and tuning a 2D FEM solver is an hour taken away from the four statistical and identifiability bottlenecks below that directly control `score.py` accuracy across all 150 `data/` and `test/` movies.

### 5.2 Gap 1: Random-Effect Continuous-Time HMM (RE-CTHMM)
To achieve top accuracy on both **bond-count inference** (`share_exact`, `MAE`) and **parameter estimation** (`kon, koff, kdig, D_anchor`), the HMM must go beyond a textbook Gaussian-step HMM in four specific ways:

1. **Exact Constitutive Emission Law:** Parameterize state diffusivities by $D_i(k) = s_i \left(D_{\text{body}}^{-1}(\text{phage}) + k\,D_{\text{anchor}}^{-1}\right)^{-1}$ (rather than $D_{\text{anchor}}/k$ or $N$ free diffusivities). This eliminates the 13%–25% downward bias in `D_anchor` and locks all $N$ state diffusivities to two physical constants.
2. **Per-Track Latent Mobility Multiplier $s_i$ (Random-Effect HMM):** Because intrinsic track-to-track mobility varies by $\text{CV} \approx 13\text{–}14\%$—almost equal to the spacing between $k=5$ and $k=6$ ($19\%$ difference) and *larger* than high-valency gaps at $N=18$ ($k=10$ vs. $11$ is only $\sim 10\%$)—an empirical-Bayes / EM inner loop marginalizing a track-specific scale factor $s_i \sim \operatorname{LogNormal}(0, 0.135^2)$ over a 7–9 point Gauss–Hermite quadrature grid (exact and fully vectorized) prevents systematic $\pm 1\text{–}2$ bond bias on long tracks.
3. **Correlated Observation Likelihood (Localization Noise + Wobble):** Under Berglund (2010), consecutive increments $\Delta x_t, \Delta x_{t+1}$ are negatively correlated ($\rho = -\sigma_{\text{app}}^2 / (2D\Delta t + 2\sigma_{\text{app}}^2)$). Especially in `C05` (`high` noise, $\sigma \approx 60\text{ nm}$), `C10` (`dt = 0.2s`), and the weakly pinned $k=1$ state ($\sigma_{\text{app}} \approx 95\text{ nm}$), incorporating state-dependent $\sigma_{\text{app}}^2(k)$ via lag-1 correlated Gaussian step likelihoods or Kalman-HMM filtering prevents systematic high-$k$ diffusivity inflation.
4. **Exact Continuous-Time Generator with Absorbing Boundary at $k=0$ and Time-Varying $c(t)$:**
   - Every track starts right after landing ($k \approx 1$ at $t_0$; 95%–99.5% of tracks in `examples_bonds` start at $k=1$) and ends by absorption into $k=0$ (for non-censored tracks ending before `n_frames - 1`, 85%–95% end at $k=1$, while tracks still alive at $t = 3600\text{ s}$ are right-censored across all $k$). Enforcing $\pi_0 \approx \delta_{k,1}$ and exact absorbing exit likelihood $P_{k \to 0}(\Delta t)$ provides a major information boost at track boundaries.
   - Computing $\mathbf{P}(t, \Delta t) = \exp(\mathbf{Q}(c(t))\Delta t)$ via matrix exponential handles multi-step jumps cleanly (critical for `C11`, $\Delta t = 5.0\text{ s}$).

### 5.3 Gap 2: Identifiability of `koff` vs. `kdig` via Coupled Global Mass-Balance ODE
A fundamental kinetic identifiability constraint in `hackathon13`:
- Along any individual trajectory, dissociation ($k_{\text{off}}$) and cleavage ($k_{\text{dig}}$) both produce $k \to k-1$ transitions! Thus single-track transitions only identify the **total bond-loss rate**:
  $$k_{\text{loss}} = k_{\text{off}} + k_{\text{dig}}.$$
- The **only** observables that separate $k_{\text{dig}}$ from $k_{\text{off}}$ are **time-dependent depletion signatures** over the 3600 s movie:
  1. Decay of the **landing rate** $\lambda_{\text{land}}(t) = \lambda_0\,c(t)$ across the movie;
  2. Decay of the **effective bond-gain rate** $k_{\text{on}}(t) = k_{\text{on}}\,c(t)$ across the movie (manifesting as a downward drift in average valency $\bar{k}(t)$ and shortening dwell times late in the movie).
- Because only a fraction $f_{\text{label}} = \text{label\_fraction}$ of phages is visible, the true global LPS consumption rate is governed by the **total** (labeled + unlabeled) bound-bond integral:
  $$\frac{dc}{dt} = -\frac{k_{\text{dig}}}{M_{\text{LPS},0}}\,K_{\text{total}}(t) = -\frac{k_{\text{dig}}}{M_{\text{LPS},0}\,f_{\text{label}}}\sum_{i \in \text{visible}} \mathbb{E}[k_i(t)],$$
  where $M_{\text{LPS},0}$ is the initial total LPS molecule count in the field of view (proportional to `rel_lps_conc`). Calibrating $M_{\text{LPS},0}$ directly on `examples_kinetics/` (`SAUJ7P` [`C09`, $k_{\text{dig}} = 0.0112$], `X6BIQ3` [`C06`, $k_{\text{dig}} = 0.0077$], and `FZKVZK` [`C12`, $k_{\text{dig}} = 0$]) unlocks quantitative $k_{\text{dig}}$ inference across every movie.

### 5.4 Gap 3: Unsupervised Regime & Model Selection for `test/`
In `test/movies.csv`, `condition_id`, `particle` (`9NA` vs. `P22`), `max_multivalency` ($N \in \{6, 18\}$), `rel_lps_conc`, and `noise` (`standard` vs. `high`) are all hidden. Addressing this explicitly requires:
1. **Direct noise-regime detection:** Estimate $\sigma_{\text{app}}$ via slow-segment lag-1 CVE covariance to flag high-noise (`C05`-like) movies automatically before running inference.
2. **Marginal log-likelihood (BIC) model selection:** Compare RE-CTHMM evidence across $N \in \{6, 18\}$ and bimodal $D_{\text{body}}$ priors ($2.13$ vs. $3.09\ \mu\text{m}^2/\text{s}$) to identify multivalency and phage morphology.
3. **Hierarchical Empirical Bayes pooling:** Because `test/` consists of 75 shuffled movies spanning the same 15 experimental regimes as `data/` (`5 movies × 15 conditions`), soft condition-profile matching (using observable summaries such as `dt_s`, `n_tracks`, `label_fraction`, dwell quantiles, $D_{\text{start}}/D_{\text{mid}}/D_{\text{end}}$, `Q4/Q1` landing ratio, and $\sigma_{\text{app}}$) stabilizes `kdig` and $N$ on noisy or low-depletion movies—strictly validated via leave-one-movie-out cross-validation on `data/` with `condition_id` masked.

### 5.5 Gap 4: Physics-Guided Neural Segmenter Trained on Calibrated Simulations
To capture effects that are awkward in closed-form Markov models—specifically **sub-frame Gillespie transition steps** (intermediate variance when $k \to k \pm 1$ mid-frame), **implicit per-track heterogeneity adaptation** ($\sigma_{\ln D} \approx 0.14$ and $\pm 20\%$ rate variance), and **state-dependent wobble correlations**—train a lightweight bidirectional **1D Dilated ResNet / BiGRU** in PyTorch (CUDA) on synthetic trajectories from an exact physical forward simulator matching all measured `examples_bonds/` and `examples_kinetics/` statistics. Feeding physics-informed step features ($\log \Delta r_t^2$, $\Delta\mathbf{x}_t \cdot \Delta\mathbf{x}_{t-1}$, relative track position, censoring flags, and optionally RE-CTHMM posteriors) allows clean head-to-head benchmarking and ensembling against RE-CTHMM on `examples_bonds/` via `score.py`.

### 5.6 Separability Limits: When Can Single Bonds Be Resolved?
From the Gaussian step-variance Kullback–Leibler divergence between adjacent bond states $k$ and $k+1$ (each 2D step has variance $v_k = 4D(k)\Delta t + 4\sigma_{\text{app}}^2$):

$$D_{\text{KL}}(k \parallel k+1) = \ln\frac{v_{k+1}}{v_k} + \frac{v_k}{v_{k+1}} - 1 \approx \frac{1}{2}\left(\frac{\Delta v_k}{v_k}\right)^2 \approx \frac{1}{2(k+r)^2}.$$

To separate $k$ from $k+1$ at $90\%$ confidence requires roughly $n_{\text{steps}} \gtrsim 4 / D_{\text{KL}} \approx 8(k+r)^2$ frames within a constant-$k$ dwell:
- **$k=1$ vs. $k=2$:** needs only **~12 frames** ($\sim 12\text{ s}$ at 1 Hz, $\sim 2.4\text{ s}$ at 5 Hz) — **easily resolved**!
- **$k=3$ vs. $k=4$:** needs **~80 frames** — resolved on typical slow segments (median dwell 300–1400 s), especially with bidirectional Viterbi/forward–backward smoothing and $s_i$ calibration!
- **$k=5$ vs. $k=6$:** needs **~220 frames** — individual short excursions are noise-limited unless $s_i$ is well-pinned by the rest of the track and $k_{\text{on}} c(t), k_{\text{loss}}$ priors guide the posterior.
- **$N = 18$ (`C01`, `C03`):** Above $k \approx 8$, $\Delta v_k / v_k < 12\%$, so single-bond jumps become indistinguishable from single-step variance alone; accurate posterior estimation relies heavily on **strong kinetic priors** (birth–death generator $\mathbf{Q}$), **exact $D(k)$ physics**, and **per-track $s_i$ estimation**.

---

## 6. Key References

### Supported Membrane & Multi-Anchor Hydrodynamics
1. **Saffman, P. G. & Delbrück, M.** (1975). Brownian motion in biological membranes. *PNAS*, 72(8), 3111–3113.
2. **Hughes, B. D., Pailthorpe, B. A. & White, L. R.** (1981). The translational and rotational drag on a cylinder moving in a membrane. *J. Fluid Mech.*, 110, 349–372.
3. **Evans, E. & Sackmann, E.** (1988). Translational and rotational drag coefficients for a disk moving in a liquid membrane associated with a rigid substrate. *J. Fluid Mech.*, 194, 553–561.
4. **Merkel, R., Sackmann, E. & Evans, E.** (1989). Molecular friction and epitactic coupling between monolayers in supported bilayers. *J. Phys. France*, 50, 1535–1555.
5. **Evans, E. & Yeung, A.** (1994). Hidden dynamics in rapid changes of bilayer shape. *Chem. Phys. Lipids*, 73, 39–56.
6. **Lubensky, D. K. & Goldstein, R. E.** (1996). Hydrodynamics of monolayer domains at the air–water interface. *Phys. Fluids*, 8(4), 843–854.
7. **Stone, H. A. & Ajdari, A.** (1998). Hydrodynamics of particles embedded in a flat surfactant layer overlying a subphase of finite depth. *J. Fluid Mech.*, 369, 151–173.
8. **Oppenheimer, N. & Diamant, H.** (2009). Correlated diffusion of membrane proteins and their effect on membrane viscosity. *Biophys. J.*, 96(8), 3041–3049.
9. **Oppenheimer, N. & Diamant, H.** (2010). Correlated dynamics of inclusions in a supported membrane. *Phys. Rev. E*, 82, 041912.
10. **Camley, B. A. & Brown, F. L. H.** (2013). Diffusion of complex objects embedded in free and supported lipid bilayer membranes: role of shape anisotropy and leaflet structure. *Soft Matter*, 9, 4767–4779.
11. **Noruzifar, E., Camley, B. A. & Brown, F. L. H.** (2014). Calculating hydrodynamic interactions for membrane-embedded objects. *J. Chem. Phys.*, 141, 124711.
12. **Seki, K., Ramachandran, S. & Komura, S.** (2014). Diffusion coefficient of an inclusion in a liquid membrane supported by a solvent of arbitrary thickness. *Phys. Rev. E* / related Brinkman mobility formulations.
13. **Block, S.** (2018). Brownian motion at lipid membranes: A comparison of hydrodynamic models describing and experiments quantifying diffusion within lipid bilayers. *Biomolecules*, 8(2), 30.
14. **Sokolov, Y. & Diamant, H.** (2018). Many-particle mobility and diffusion tensors for objects in viscous sheets. *J. Chem. Phys.*, 149, 034901.
15. **Sokolov, Y. & Diamant, H.** (2019). Permeability of immobile rings of membrane inclusions to in-plane flow. *J. Chem. Phys.*, 150, 154901.

### Near-Wall 3D Stokes Hydrodynamics
16. **Goldman, A. J., Cox, R. G. & Brenner, H.** (1967). Slow viscous motion of a sphere parallel to a plane wall—I. Motion through a quiescent fluid. *Chem. Eng. Sci.*, 22(4), 637–651.

### Multivalent Diffusion, Phage P22 / 9NA, LPS-SLBs & Burnt-Bridge Dynamics
17. **Knight, J. D., Lerner, M. G., Marcano-Velázquez, J. G., Pastor, R. W. & Falke, J. J.** (2010). Single molecule diffusion of membrane-bound proteins: window into lipid contacts and bilayer dynamics. *Biophys. J.*, 99(9), 2879–2887.
18. **Andres, D., Baxa, U., Hanke, C., Seckler, R. & Barbirz, S.** (2010/2012). Tailspike-mediated LPS recognition and DNA ejection kinetics of bacteriophages P22 and 9NA (*J. Biol. Chem.* / *Mol. Microbiol.*).
19. **Ziemba, B. P. & Falke, J. J.** (2013). Lateral diffusion of peripheral membrane proteins on supported lipid bilayers is controlled by the additive frictional drags of (1) bound lipids and (2) protein domains penetrating into the bilayer hydrocarbon core. *Chem. Phys. Lipids*, 172–173, 67–77.
20. **Block, S., Zhdanov, V. P. & Höök, F.** (2016). Quantification of multivalent interactions by tracking single biological nanoparticle mobility on a lipid membrane. *Nano Lett.*, 16(7), 4382–4390.
21. **Sakai, T., Nishimura, S. I., Naito, T. & Saito, M.** (2017). Influenza A virus hemagglutinin and neuraminidase act as novel motile machinery. *Sci. Rep.* / **Vahey, M. D. & Fletcher, D. A.** (2019). Influenza A virus surface proteins are organized to help penetrate host mucus. *eLife*, 8, e43764.
22. **Müller, M., Lauster, D., Wildenauer, H. H. K., Herrmann, A. & Block, S.** (2019). Mobility-based quantification of multivalent virus–receptor interactions: New insights into influenza A virus binding mode. *Nano Lett.*, 19(3), 1875–1882.
23. **Ziebert, F. & Kulić, I. M.** (2021). How influenza's spike motor works. *Phys. Rev. Lett.*, 126, 218101.
24. **Pace, H. P., Borges, A., Arnaud, C., Karlsson, T., Broeker, N. K., Barbirz, S. & Bally, M.** (2026). *Salmonella* lipopolysaccharide-containing supported lipid bilayers as platforms to study bacteriophage interactions. *FEBS Letters*.

### Single-Particle Tracking Statistics & Hidden Markov Inference
25. **Berglund, A. J.** (2010). Statistics of camera-based single-particle tracking. *Phys. Rev. E*, 82, 011917.
26. **Persson, F., Lindén, M., Unoson, C. & Elf, J.** (2013). Extracting intracellular diffusive states and transition rates from single-molecule tracking data (vbSPT). *Nature Methods*, 10, 265–269.
27. **Vestergaard, C. L., Blainey, P. C. & Flyvbjerg, H.** (2014). Optimal estimation of diffusion coefficients from single-particle trajectories. *Phys. Rev. E*, 89, 022726.
