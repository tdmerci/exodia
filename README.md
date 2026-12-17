# hackathon13 — 2.11 Single-Bond Kinetics from Particle Diffusion

This pipeline infers two things from single-particle tracks of bacteriophages **P22** and **9NA** diffusing on LPS-containing supported lipid bilayers: the number of phage–LPS bonds $k(t) \in \{1, \dots, N\}$ held at every position, and the binding and cleavage rates of each movie ($k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}}$). No labels are used to fit any movie.

- **Team:** Timur Demerci, Gregor Samonig (TU Wien)
- **Challenge author:** Horacio Andrés Vargas Guzman (ICMAB), `hguzman@icmab.es`
- **Data:** [zenodo.org/records/24957323](https://zenodo.org/records/24957323) (unpacked locally under `Phage_tracking_kinetics_hackaton/`, gitignored)
- **Status (17 Dec 2026, final):** the final submission is **Exodia-Max** (Exodia = **EX**plicit **O**-antigen **D**iffusion **I**nference of **A**nchors): all 150 movies, 56,212,606 bond positions, passes `pipeline/validate.py` with 0 errors and 0 warnings. It was built on the ILSB server; its parameter files and test-regime calls are in [experiments/ilsb_max_opt/submission_summary/](experiments/ilsb_max_opt/submission_summary/). The presentation is the self-contained interactive page [presentation/index.html](presentation/index.html). `main` is the only branch; **24/24** `pytest` tests pass.

## Results

Scored with the challenge's own `public/score.py` on the labelled example movies, which none of the fits see.

| Metric | `src/` engine | Exodia (`pipeline/exodia.py`) | **Exodia-Max (submitted)** |
|---|---:|---:|---:|
| `examples_bonds` `share_exact` ↑ | 0.5577 | 0.5668 | **0.56693** |
| `examples_bonds` MAE ↓ | — | 0.4615 | **0.46148** |
| `kon` mean $\lvert\log_{10}\text{ err}\rvert$ ↓ | 0.0284 | 0.0047 | 0.0047 |
| `koff` ↓ | 0.0811 | 0.0115 | 0.0115 |
| `kdig` ↓ | 0.0365 | 0.0059 | 0.0059 |
| `D_anchor` ↓ | **0.0201** | 0.0219 | 0.0219 |
| `test/` regime identification (75-movie LOMO on `data/`) | 96.0% | 96.0% | **97.3%** (73/75) |

For context on the bond score: always guessing the most common count gives 0.302, a 31-frame rolling estimate 0.448, and a plain HMM handed the true rates 0.504. Exodia's guesses are within one bond 97.2% of the time. On simulated movies, where the best possible decoder can be computed, Exodia reaches 99.86% of a decoder that knows the true rates and 89.1% of one that also knows every particle's own rates and mobility.

**Caveat on `koff` / `kdig`:** the split uses a per-phage prior whose spread (`sd = 0.12`) was chosen with the three kinetics examples in view. With the spread pooled from `data/` (`--prior-sd 0`) the errors are `koff 0.061`, `kdig 0.024`. `kon` and `D_anchor` do not depend on it.

## Repository Map

| File / Folder | Role |
|---|---|
| [presentation/](presentation/) | **The presentation.** `index.html` is a self-contained, offline step-through deck of 19 slides (arrow keys or space; `#n` links to slide n, `?all` shows it as one page; hover on every chart). It walks from the raw movies through the drag law and the five Exodia pieces, each shown on real data, to the scores and open questions. IBM Plex Sans is embedded from `fonts/` (OFL). `SPEAKER_NOTES.md` has what to say on each slide and answers to likely questions. The deck calls the `src/` engine "Scout". `build.py` computes every chart from repository files and fills `template.html`; its `DOCUMENTED` table names the source of each number it does not recompute. |
| [HANDOVER.md](HANDOVER.md) | Final project state: what was submitted and how it was built, benchmark tables, settled findings, open questions. |
| [IDEAS.md](IDEAS.md) | Improvement ideas, with the ones tested on 17 Dec and their outcomes. |
| [experiments/ilsb_max_opt/README.md](experiments/ilsb_max_opt/README.md) | The 26-approach sweep on the ILSB SLURM cluster and the Exodia-Max build (what changed relative to plain Exodia, and why). |
| [experiments/EXPERIMENTS.md](experiments/EXPERIMENTS.md) | The three experiment rounds behind the Exodia engine: FEM checks, ML and SBI baselines, the fused CT-HMM, forensic audits. |
| [results/](results/) | Server outputs: `exodia_full_run/` (first full Exodia run: parameters, regime calls, fit cache, logs; bond files under an archive ref) and `server_exploration/` (28,000-movie synthetic study: physics, search heuristics, neural networks). |
| `src/` | EM inference engine (Timur): `contracts`, `io`, `features`, `hmm`, `fit`, `regime`, `kdig`, `submit`, `scoring`, `run_fallback`, `run_all` (`simulate`, `refine`, `npe`, `net` are de-scoped stubs). |
| `pipeline/` | Direct-likelihood CT-HMM engine (Gregor) with one runner, `pipeline/run.py`, for both of its engines: `v1` (`hmm`, `fit`, `kdig`, `truncation`, `regime`) and `exodia` (`exodia.py`, a production wrapper around the solver in `experiments/`). Checkpointed per movie, regime-guided on `test/`, validates the written submission. `sim_test.py` is the Gillespie simulator (optional anchor wobble since 17 Dec). |
| `tests/` | 24 tests: `test_contracts_and_scoring.py` (6 parity/validator), `test_golden.py` (7 ground-truth golden, read-only), `test_pipeline_golden.py` (5, the same golden numbers applied to `pipeline/`), `test_exodia.py` (6, the Exodia wrapper). |
| `experiments/` | Validation scripts for `src/`, the experiment rounds behind Exodia (Exodia imports its numerics from `crazy_fused_hmm.py` and `crazy_phage_kdig.py`), `ilsb_max_opt/`, `dl_synth/` (synthetic data generation and training for the server study), and the 17 Dec checks `engine_blend.py`, `c10_frame_rate.py`, `frame_rate_synthetic.py` with their `results_*.json`. |
| `viz/` | `learning_player.py`: reruns the `src` fit on a movie with a recorder on every EM step and builds a standalone page (`viz/out/`, gitignored): recorded tracks next to the pipeline's bond guesses at each step, scored where the truth exists. Its cached traces feed `presentation/build.py`. |
| `figures/` | `make_figures.py` and five static figures (`fig1_bond_ceiling.png` .. `fig5_polish.png`) from the `src/` engine, made before the interactive presentation. |
| `hub/` | JupyterHub setup and batch scripts for the `src/` engine ([hub/README.md](hub/README.md)). |
| `scratch/` | Read-only diagnostic scripts that produced the golden numbers in `tests/test_golden.py`. |
| [PROJECT_PLAN.md](PROJECT_PLAN.md), [WORKPLAN.md](WORKPLAN.md), [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | 15–16 Dec planning documents. The physics, ground-truth verification (findings A–I) and literature still hold; their status sections are historical. |
| [TASK_2.11.md](TASK_2.11.md) | Original challenge specification. |

## Verified Findings

1. **Exact mobility law:** $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ to 0.34%–1.29% RMS, with $D_{\text{body}} \approx 2.13\ \mu\text{m}^2/\text{s}$ (9NA) and $3.09\ \mu\text{m}^2/\text{s}$ (P22). Correcting for $D_{\text{body}}$ halves boundary `D_anchor` $\log_{10}$ error (`0.134 → 0.065`).
2. **The bond score has a physical ceiling.** Median constant-$k$ runs are 7–27 frames, while telling 3 bonds from 4 correctly nine times out of ten takes about 94 frames, and 5 from 6 about 220. A fixed-scale HMM handed the true rates reaches `share_exact` **0.468 / 0.500 / 0.544**. Per-track diffusion heterogeneity ($\ln s_i \sim \mathcal{N}(0, 0.14^2)$), blink-gap scaling, L-BFGS likelihood polish and rounded-posterior-mean decoding lift the `src/` engine to **0.5067 / 0.5830 / 0.5789** (0.5577 position-weighted; rolling baseline `0.413 / 0.442 / 0.488`).
3. **EM stops short on a ridge; L-BFGS-B finishes it.** 40-iteration EM stops 5–34 log-likelihood units below the single global optimum (confirmed by CMA-ES). `src.fit.polish_mle` reaches it and improves `kon` `0.0734 → 0.0284`, `kloss` `0.0509 → 0.0305`.
4. **`kdig` is identified only inside the likelihood.** Landing-rate decay is confounded by surface accumulation, and post-hoc count regression is attenuated by a constant-`kon` prior. Depletion modelled inside the HMM likelihood detects cutting (`8PXAOX` $z = 6.54$) and stays null on the non-cutting mutant `C12`.
5. **Blind `test/` regime identification.** Movie-level physical summaries name the condition of an unlabelled movie: 96.0% LOMO with `src.regime`, 97.3% with the hybrid HMM / physics tie-break plus soft optimal-transport assignment used in Exodia-Max, which places 5 test movies in 13 of the 15 conditions.
6. **Exodia engine:** fused edge-emission CT-HMM with per-track mobility and rate heterogeneity, exact left-truncation correction for the tracker's 5-frame minimum track length (found in all 156 movies), in-likelihood LPS depletion with a per-phage `kdig/kloss` prior learned from `data/`, and two-pass adaptive-quadrature Bayes decoding. Best score on both tasks (table above).
7. **Exodia-Max** adds three verified changes to the full Exodia run: a finer 9×3×3 quadrature grid with calibrated Bayes decoding (1.12% of bond positions change), the 97.3% regime classifier, and a per-condition consistency check on the cut-or-not call that corrects 6 movies (3 in `data/`, 3 in `test/`) with no false triggers.
8. **What did not help** (17 Dec and server sweep): blending the `src/` and Exodia posteriors (0.5668 either way), five neural and tree decoders trained on simulated movies (0.5618–0.5635 on the real examples), denoising filters on the expected bond count, and a `D_anchor` shift that helped the 3 real movies but hurt all 4 synthetic sets.
9. **Open:** thinning real `dt = 0.2 s` movies to 5 s raises fitted `kon` and `kloss` by 5–14%, while simulated movies show no such shift (within 3%, also with anchor wobble). Something in the real movies is missing from the model; no correction was applied to the 5 `test/` movies at `dt = 5 s`. Thinning to 1 s agrees with production within 0.5%, which validates how the 0.2 s movies are fitted.

## Quick Start

```bash
# 1. Tests: contracts, golden numbers on both engines, the Exodia wrapper (must print: 24 passed)
py -3.13 -E -m pytest -q

# 2. Exodia engine end to end (regime ID, fits, prior, decode, validation). Needs scikit-learn.
#    Checkpointed under <out-dir>/cache/exodia; rerun the same command to resume.
py -3.13 -E -m pipeline.run --mode examples --engine exodia --workers 6      # ~7 min, prints score.py numbers
py -3.13 -E -m pipeline.run --mode full --engine exodia --workers 16 --out-dir submission_exodia

# 3. Exodia-Max on top of a full Exodia run (written for the ILSB server layout; set W to its work dir)
python experiments/ilsb_max_opt/build_exodia_max.py

# 4. The presentation (needs the viz traces and the engine-blend posteriors, both gitignored)
py -3.13 -E -m viz.learning_player --movies examples_bonds:8PXAOX examples_bonds:BWPU3Z examples_bonds:9HV39E
py -3.13 -E -m experiments.engine_blend
py -3.13 -E -m presentation.build                                            # writes presentation/index.html

# 5. The src/ engine (alternative path, resumable per movie)
py -3.13 -E -m src.regime --out runs/v2
py -3.13 -E -m src.run_all fit --split data --out runs/v2 --workers 16
py -3.13 -E -m src.run_all fit --split test --out runs/v2 --workers 16 --regime-csv runs/v2/regime/regime_test.csv
py -3.13 -E -m src.kdig --out runs/v2 --regime-csv runs/v2/regime/regime_test.csv
py -3.13 -E -m src.run_all assemble --out runs/v2 --submission submission \
    --regime-csv runs/v2/regime/regime_test.csv --kdig-csv runs/v2/kdig/kdig.csv
py -3.13 -E -m src.scoring validate submission
```

Use `py -3.13 -E` locally (Python 3.13 with `numba`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `matplotlib`, `pytest`). `PHAGE_PUBLIC_DIR` points both engines at the dataset if it is not in the default location. Do not edit `scratch/`, the golden tests or `public/score.py`.
