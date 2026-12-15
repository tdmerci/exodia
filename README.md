# hackathon13

# Problem 
2.11. Single-bond kinetics from particle diffusion
Horacio Andrés Vargas Guzman, ICMAB

Challenge
Bacteriophages such as P22 and 9NA infect bacteria by delivering their DNA across the cell outer membranes into the cytoplasm. Before genome delivery, they must traverse the glycan-rich layer formed by the O-antigen chains of lipopolysaccharide (LPS). These phages carry six trimeric tailspikes that bind and cleave O-antigen chains, helping position the particle near the outer membrane. Attachment need not involve all six tailspikes simultaneously.

This process can be characterised by incorporating LPS into a supported lipid bilayer and tracking phage attachment, motion and detachment. While attached, phage particles diffuse laterally with the LPS molecules to which they are bound. Their mobility is expected to depend on the number of LPS molecules engaged by each particle. Experimentally, particles exhibit relatively high mobility immediately after attachment, slow down considerably, and then become more mobile again before detaching.

Input
Trajectories of P22 and 9NA bacteriophages tracked during attachment, motion and detachment on a supported lipid bilayer containing LPS.

Expected output
An analysis pipeline that can reliably infer the number of simultaneous phage–LPS bonds from viral trajectories and resolve individual binding and bond-loss events at each tail fibre, including bond loss through dissociation or enzymatic cleavage. The goal is to enable the estimation of single-molecule binding kinetics from particle motion alone.

Data and references
https://zenodo.org/records/24957323

Contact
Horacio Andrés Vargas Guzman (ICMAB), hguzman@icmab.es

## Project Documents & Modeling Strategy

**Start here:** [PROJECT_PLAN.md](PROJECT_PLAN.md) — the current plan. It keeps the physics from
the documents below but reorders the work after nine verification experiments against the
ground-truth splits, three of which contradict assumptions made in the earlier documents
(notably: the bond-accuracy ceiling is ~0.5, and the `kdig` identifiability route must be moved
from the landing rate to the bond-gain rate). Includes a cross-field literature survey
(ion-channel missed-events theory, intermittently observed CTMCs, fisheries depletion
estimators, jump-Markov-linear-system filtering).

- [TASK_2.11.md](TASK_2.11.md) — Original challenge specification.
- [hydrodynamics_literature_review_and_analysis.md](hydrodynamics_literature_review_and_analysis.md) — Deep literature review of supported-membrane & near-wall hydrodynamics plus empirical forensic analysis of the `hackathon13` dataset (`examples_bonds/`, `examples_kinetics/`, and all 15 conditions `C01`–`C15`).
- [spt_kinetics_and_ml_literature_analysis.md](spt_kinetics_and_ml_literature_analysis.md) — Broad literature review of multivalent binding kinetics, statistical SPT inference (vbSPT, Berglund, SLDS, BNP), and modern ML/SBI approaches (AnDi 2, DeepSPT, Neural-CRFs, Set Transformers, BayesFlow) with a prioritization matrix for `hackathon13`.
- [2.11 Single-bond kinetics hackathon plan.md](2.11%20Single-bond%20kinetics%20hackathon%20plan.md) — Updated 2-day execution plan (having dropped the 2D Brinkman FEM route after empirical verification showed the dataset follows additive 3D near-wall body + free-draining 2D anchor drag $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$).

**Core pipeline pillars** (as stated in the earlier plan; see `PROJECT_PLAN.md` §3 for which of
these survive verification and in what order to build them):
1. **Random-Effect Continuous-Time HMM (RE-CTHMM):** Exact additive body + anchor drag, per-track latent mobility heterogeneity $s_i$ ($\sigma_{\ln D} \approx 0.13\text{–}0.14$), Berglund lag-1 noise/wobble covariance, matrix-exponential transitions $\exp(\mathbf{Q}(c(t))\Delta t)$, and exact landing/absorbing-exit boundaries.
2. **Coupled Global Mass-Balance ODE:** Separates enzymatic cleavage (`kdig`) from reversible dissociation (`koff`) using global LPS depletion $c(t)$ scaled by `label_fraction`.
3. **Unsupervised Regime & Model Selection (`test/`):** Infers hidden multivalency ($N \in \{6, 18\}$), phage morphology (`9NA` vs. `P22`), and noise level without `condition_id`.
4. **Physics-Guided Neural Segmenter (1D Dilated ResNet / BiGRU):** Trained on an exact calibrated Gillespie forward simulator and ensembled with RE-CTHMM on `examples_bonds/`.
