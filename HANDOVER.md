# Handover — 15 Dec 2026, evening

**Read [PROJECT_PLAN.md](PROJECT_PLAN.md) first.** This file covers only what that document does not: current repo state, how to run scripts, and the immediate next step.

## State

- **No pipeline code exists yet.** `scratch/` holds 13 throwaway diagnostic scripts; `src/`, `tests/`, and `submission/` do not exist yet. Wave 0 of the plan has not started.
- **Docs consolidated:** [README.md](README.md), [PROJECT_PLAN.md](PROJECT_PLAN.md), [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), [HANDOVER.md](HANDOVER.md), and [TASK_2.11.md](TASK_2.11.md) are synced with zero contradictions; superseded drafts have been removed and dataset/cache files are gitignored.
- Presentation is on **17 Dec**. Usable budget is the 16th plus the morning of the 17th.

## How to run anything

```bash
cd scratch
py -3.13 -E <script>.py ../Phage_tracking_kinetics_hackaton/Phage_tracking_kinetics_hackaton/public
```

- **Use `py -3.13 -E`.** Verified locally: `py -3.13` (including `-E`) has `pandas`, `pyarrow`, `scipy`, and **`torch 2.11.0+cu126` with CUDA active (`NVIDIA GeForce RTX 4050 Laptop GPU`, 6 GB)**. Python 3.12 lacks `pyarrow` and `torch`. (`-I` strips user site-packages and breaks `pandas`; `-E` works cleanly from `scratch/`.)
- **JupyterHub "Science Notebook"** is available for the 150-movie CPU-parallel EM sweeps — see `PROJECT_PLAN.md` §1.H. **Request `T4 (More vCPUs)`**, not the A40. This is a CPU-bound problem.

## The `scratch/` scripts are the golden-number source

They produced every number in `PROJECT_PLAN.md` §1 from ground truth. Wave 0's first job is to turn them into `tests/test_golden.py`. **Do not edit `scratch/`, `tests/test_golden.py`, or `score.py`.**

Load-bearing numbers for quick sanity-checking:

| Metric | Value |
|---|---|
| Oracle-parameter HMM `share_exact` (`8PXAOX` / `BWPU3Z` / `9HV39E`) | 0.468 / 0.500 / 0.544 |
| 31-frame rolling-MAP baseline | 0.413 / 0.442 / 0.488 |
| `kon·c` depletion ratio from *true* bonds | 0.831 / 0.903 / 0.999 |
| `D_anchor` mean abs log₁₀ err, naive → `D_body`-corrected | 0.134 → 0.065 |
| `share_cens` for `C04` / `C09` / `C12` | 0.641 / 0.203 / 0.783 |

**If a model scores much above ~0.55 on `examples_bonds`, suspect a label leak, not success.**

## Settled findings (do not re-litigate)

1. **Landing-rate decay does not identify `kdig`.** The `kdig = 0` movie shows the steepest decay because long-dwelling particles deplete bulk solution and accumulate on the surface (`PROJECT_PLAN.md` §1.B).
2. **Sub-frame emission handling is worth +0.001.** The exact Fourier/Feynman–Kac kernel (`scratch/fourier_kernel.py`) was built, verified to $1.3 \times 10^{-16}$, and measured. Cancelled from the critical path (§1.I).
3. **Parameters vary per movie, not per condition.** `D_anchor` spans 1.6–2.1× within every condition tested; estimate per movie (§1.E).
4. **The bond-labeled movies' rates are unknown.** `BWPU3Z` does not inherit `FZKVZK`'s `kdig = 0`.
5. **2D Brinkman FEM is dropped.** Dipolar trace cancellation + empirical $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ settle the hydrodynamics analytically ([LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) §2).

## Immediate next action

**Prototype whether the `kdig` bond-gain depletion signal survives inferred bonds.** This is Gate 2 in the plan and the central scientific test: the signal is strong with *true* bonds (0.831 / 0.903 / 0.999, ~10σ), but bond inference is ~0.5 accurate and hard-decoded transitions manufacture spurious jumps. It must use **posterior-expected** transition counts.

Pattern to follow: combine `scratch/ceiling_hmm.py` (forward–backward) with `scratch/check_depletion_oracle.py` (per-600 s bin `kon·c` and `kloss` ratios) using posterior-expected gain/loss counts and verify whether the three ratios come back within ~0.05. If they do not, that is the finding, and `kdig` falls back to the binary condition-level classifier (`share_cens` + shrinkage).

## Two open checks

- Does `sci/2026.10` on JupyterHub ship `pyarrow` and `torch`, and how many vCPUs does `T4 (More vCPUs)` allocate? (And upload the 0.76 GB dataset once.)
- Does Agarwal et al. (bioRxiv Sept 2026, doi `10.64898/2026.09.03.749308`) *fit* a cleavage rate or only simulate one? Decides how strongly to frame the "first cleavage-rate fit from SPT" claim.
