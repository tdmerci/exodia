# hackathon13 — 2.11 Single-Bond Kinetics from Particle Diffusion

Single-particle tracking analysis pipeline for inferring simultaneous phage–LPS bond counts $k(t) \in \{1, \dots, N\}$ and per-movie binding/cleavage kinetics ($k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}}$) from trajectories of bacteriophages **P22** and **9NA** diffusing on LPS-containing supported lipid bilayers.

- **Challenge author:** Horacio Andrés Vargas Guzman (ICMAB), `hguzman@icmab.es`
- **Data:** [zenodo.org/records/24957323](https://zenodo.org/records/24957323) (unpacked locally under `Phage_tracking_kinetics_hackaton/`, gitignored)

## Repository Map

| File / Folder | Role |
|---|---|
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | **Start here.** Authoritative execution plan, 9 ground-truth verification findings (A–I), cross-field tactical transplants, wave/gate schedule, compute setup, and agent brief template. |
| [HANDOVER.md](HANDOVER.md) | Current repo state, verified local/Hub environment setup, golden sanity numbers, and immediate next experiment. |
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | Consolidated review & physical analysis covering supported-membrane/near-wall hydrodynamics, multivalent binding kinetics, statistical & cross-field SPT inference, and ML/SBI methods (2019–2026). |
| [TASK_2.11.md](TASK_2.11.md) | Original verbatim challenge specification. |
| `scratch/` | 13 ground-truth verification & diagnostic scripts producing the golden numbers for Wave 0 (`tests/test_golden.py`). |

## Verified Headline Findings (Summary)

1. **Exact mobility law:** $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ to 0.34%–1.29% RMS, with $D_{\text{body}} \approx 2.13\ \mu\text{m}^2/\text{s}$ (9NA) and $3.09\ \mu\text{m}^2/\text{s}$ (P22). Correcting for $D_{\text{body}}$ halves `D_anchor` $\log_{10}$ error (`0.134 → 0.065`).
2. **Information-limited bond ceiling:** Median constant-$k$ runs are 7–27 frames; an oracle-parameter HMM reaches `share_exact` **0.468 / 0.500 / 0.544**, and the exact Fourier/Feynman–Kac sub-frame emission kernel adds only `+0.001`. Marginal-MAP decoding (not Viterbi), exact boundaries, and kinetic priors carry the score.
3. **`kdig` identifiability:** Landing-rate decay is confounded by surface accumulation (refuted on ground truth). The working depletion observable is the **posterior-expected per-site bond-gain rate** $k_{\text{on}} c(t)$ (~10σ signal with flat $k_{\text{loss}}$ control), paired with a high-priority `kdig = 0` vs. `> 0` classifier (`share_cens` cleanly separates `C04` / `C09` / `C12`).
4. **Per-movie parameters:** `D_anchor` varies 1.6–2.1× *within* conditions and must be estimated per movie; condition-level shrinkage applies to rates (`kdig`) only.

## Quick Start (Diagnostics)

```bash
cd scratch
py -3.13 -E ceiling_hmm.py ../Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public
```
