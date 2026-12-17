# EXODIA — Explicit O-antigen Diffusion Inference of Anchors

**Single-bond multivalent binding and enzymatic cleavage kinetics from 2D single-particle tracking** (Challenge 2.11).

EXODIA infers two quantities directly from single-particle trajectories of bacteriophages **P22** and **9NA** diffusing on LPS-containing supported lipid bilayers—without using ground-truth labels to fit any movie:

1. **Instantaneous multivalent bond counts** $k(t) \in \{1, \dots, N\}$ at every tracked position.
2. **Per-movie microscopic kinetic parameters:** association rate $k_{\text{on}}$, dissociation rate $k_{\text{off}}$, enzymatic O-antigen cleavage rate $k_{\text{dig}}$, and single-anchor diffusivity $D_{\text{anchor}}$.

- **Authors:** Timur Demerci, Gregor Samonig (TU Wien)
- **Challenge author:** Horacio Andrés Vargas Guzman (ICMAB), `hguzman@icmab.es`
- **Dataset:** [zenodo.org/records/24957323](https://zenodo.org/records/24957323) (unpack locally under `Phage_tracking_kinetics_hackaton/` or set `PHAGE_PUBLIC_DIR`)
- **Presentation:** Self-contained offline slide deck at [presentation/index.html](presentation/index.html) (arrow keys / space; `#n` jumps to slide *n*; `?all` shows all slides on one page)
- **Submitted result:** **Exodia-Max** — all 150 movies, 56,212,606 bond positions, `pipeline.validate` verified (`valid=True`, 0 errors, 0 warnings); summary tables in [experiments/ilsb_max_opt/submission_summary/](experiments/ilsb_max_opt/submission_summary/)

---

## Benchmark Results

Evaluated zero-shot with the official `public/score.py` on the labelled example movies (`examples_bonds/`, 1.11M frames; `examples_kinetics/`, 3 movies):

| Metric | Scout (`src/`) | Exodia (`--engine exodia`) | **Exodia-Max (`--engine exodia-max`, submitted)** |
|---|---:|---:|---:|
| `examples_bonds` `share_exact` ↑ | 0.5577 | 0.5668 | **0.56693** |
| `examples_bonds` MAE ↓ | — | 0.4615 | **0.46148** |
| `kon` mean $\lvert\log_{10}\text{ err}\rvert$ ↓ | 0.0284 | **0.0047** | **0.0047** |
| `koff` mean $\lvert\log_{10}\text{ err}\rvert$ ↓ | 0.0811 | **0.0115** | **0.0115** |
| `kdig` mean $\lvert\log_{10}\text{ err}\rvert$ ↓ | 0.0365 | **0.0059** | **0.0059** |
| `D_anchor` mean $\lvert\log_{10}\text{ err}\rvert$ ↓ | **0.0201** | 0.0219 | 0.0219 |
| Blind `test/` regime ID (75-movie LOMO on `data/`) ↑ | 96.0% | 96.0% | **97.3%** (73/75) |

For context on bond accuracy: always guessing the modal state scores `0.302`, a 31-frame rolling diffusivity baseline scores `0.448`, and a fixed-scale HMM handed the true movie rates scores `0.504`. Exodia's predictions lie within $\pm 1$ bond **97.2%** of the time. On synthetic twins with known per-particle latent parameters, Exodia captures **99.86%** of the movie-level Bayes oracle and **89.1%** exact / **92.8%** MAE efficiency of the particle-level Bayes ceiling.

> **Caveat on `koff` / `kdig`:** The default per-phage empirical-Bayes prior spread (`--prior-sd 0.12`) was chosen with the three kinetics examples in view. Using the spread pooled purely from `data/` (`--prior-sd 0`) yields `koff = 0.061` and `kdig = 0.024`. Neither `kon` nor `D_anchor` depends on this prior.

---

## Architecture: The Five Pieces of EXODIA

The `pipeline/` package is fully self-contained (zero runtime dependency on `experiments/`) and stacks five verified physics layers:

| Piece | Module | Role |
|---|---|---|
| **I. Blind Regime Classifier** | [pipeline/regime.py](pipeline/regime.py), [pipeline/regime_hybrid.py](pipeline/regime_hybrid.py) | Identifies phage (P22 vs. 9NA), valency $N \in \{6, 18\}$, relative `[LPS]`, and non-cleaving `C12` on blind `test/` movies (`97.3%` LOMO via hybrid HMM + physics tie-breakers + Soft UOT Sinkhorn). |
| **II. Fused 3D Edge-Emitted CT-HMM** | [pipeline/exodia_hmm.py](pipeline/exodia_hmm.py) | Exact additive-drag mobility law $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$, Van Loan midpoint continuous-time emissions, 4-point Gauss–Legendre arrival prior, and $5 \times 3 \times 3$ per-track mobility & rate heterogeneity. |
| **III. Exact $L \ge 5$ Left-Truncation** | [pipeline/truncation.py](pipeline/truncation.py) | Corrects tracker survivorship bias (`-K log P(L >= 5 | L >= 1)`) evaluated at the original frame interval even when `dt = 0.2 s` movies are fitted on a 1 s stride. |
| **IV. Exposure Depletion & Phage EB** | [pipeline/exodia_kdig.py](pipeline/exodia_kdig.py), [pipeline/exodia.py](pipeline/exodia.py) | Separates $k_{\text{loss}} = k_{\text{off}} + k_{\text{dig}}$ via in-likelihood LPS depletion $k_{\text{on}}(t) = k_{\text{on},0} e^{-u E_{\text{cum}}(t)}$, per-phage empirical Bayes, and Majority + Stouffer-$Z$ condition activity consistency. |
| **V. Adaptive Quadrature & Bayes Decode** | [pipeline/exodia_hmm.py](pipeline/exodia_hmm.py), [pipeline/exodia.py](pipeline/exodia.py) | Track-chunked two-pass Laplace-AGHQ (`9x3x3` in Exodia-Max; `5x3x3` in Exodia) with metric-matched Bayes-risk decoding $\arg\min_{\hat{k}} (\mathbb{E}\lvert k - \hat{k}\rvert - \lambda P(k = \hat{k}))$ ($\lambda = 1.5$). |

---

## Installation

Requires **Python 3.11+**. Install in editable mode from the repository root:

```bash
pip install -e ".[dev,viz]"
```

Download and unpack the dataset from [Zenodo 24957323](https://zenodo.org/records/24957323) into `Phage_tracking_kinetics_hackaton/` (or point `PHAGE_PUBLIC_DIR` at its `public/` directory):

```bash
export PHAGE_PUBLIC_DIR=/path/to/Phage_tracking_kinetics_hackaton/public
```

---

## Quick Start

```bash
# 1. Run the test suite (contracts, read-only golden checks on both engines, Exodia & Exodia-Max)
pytest

# 2. Score Exodia-Max on the 6 labelled example movies (~7 min, verified via public/score.py)
exodia --mode examples --engine exodia-max --workers 6

# 3. Reproduce the complete 150-movie Exodia-Max submission (checkpointed & resumable)
exodia --mode full --engine exodia-max --workers 16 --out-dir submission_exodia_max

# 4. Run base Exodia or the fast v1 1D CT-HMM engine
exodia --mode full --engine exodia --workers 16 --out-dir submission_exodia
exodia --mode full --engine v1 --workers 16 --out-dir submission_v1

# 5. Alternative Scout (EM + L-BFGS-B) engine
python -m src.regime --out runs/v2
scout fit --split data --out runs/v2 --workers 16
scout fit --split test --out runs/v2 --workers 16 --regime-csv runs/v2/regime/regime_test.csv
python -m src.kdig --out runs/v2 --regime-csv runs/v2/regime/regime_test.csv
scout assemble --out runs/v2 --submission submission_scout \
    --regime-csv runs/v2/regime/regime_test.csv --kdig-csv runs/v2/kdig/kdig.csv
python -m src.scoring validate submission_scout
```

*(You can also invoke `python -m pipeline.run` directly without installing the console script. On Windows with multiple Python installations, use `py -3.13 -E -m ...`.)*

### Rebuilding the Interactive Presentation

```bash
python -m viz.learning_player --movies examples_bonds:8PXAOX examples_bonds:BWPU3Z examples_bonds:9HV39E
python -m experiments.engine_blend
python -m presentation.build          # writes presentation/index.html
```

---

## Repository Structure

| Path | Role |
|---|---|
| [pipeline/](pipeline/) | Self-contained **EXODIA / Exodia-Max** library & CLI (`run.py`, `exodia.py`, `exodia_hmm.py`, `exodia_kdig.py`, `regime.py`, `regime_hybrid.py`, `truncation.py`, `hmm.py`, `fit.py`, `kdig.py`, `data.py`, `sim_test.py`, `validate.py`, `baseline.py`, `diagnostics.py`). |
| [src/](src/) | **Scout** EM + L-BFGS-B inference engine (`contracts.py`, `io.py`, `features.py`, `hmm.py`, `fit.py`, `regime.py`, `kdig.py`, `submit.py`, `scoring.py`, `run_fallback.py`, `run_all.py`). |
| [tests/](tests/) | Automated `pytest` suite covering schema contracts, official `score.py` parity, read-only ground-truth golden checks on both engines, and Exodia / Exodia-Max unit tests. |
| [presentation/](presentation/) | Self-contained 19-slide interactive HTML presentation (`index.html`), source (`build.py`, `template.html`, OFL `fonts/`), [SPEAKER_NOTES.md](presentation/SPEAKER_NOTES.md) and the in-depth presenter script for slides 7–19, [SCRIPT_SLIDES_7_19.md](presentation/SCRIPT_SLIDES_7_19.md). `index.html?short` shows the 5-slide, 2-minute version. |
| [experiments/](experiments/) | Research and ablation scripts behind Exodia ([EXPERIMENTS.md](experiments/EXPERIMENTS.md)), the 26-approach ILSB SLURM sweep ([ilsb_max_opt/README.md](experiments/ilsb_max_opt/README.md)), synthetic DL study (`dl_synth/`), and JSON/CSV summaries. |
| [results/](results/) | Lightweight server-run summaries (`exodia_full_run/`, `server_exploration/`); large binary checkpoints and 580 MB bond CSVs are excluded from `main` (see [results/exodia_full_run/README.md](results/exodia_full_run/README.md)). |
| [docs/](docs/) | Full research documentation: [HANDOVER.md](docs/HANDOVER.md), [LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md), [PROJECT_PLAN.md](docs/PROJECT_PLAN.md), [IDEAS.md](docs/IDEAS.md), [WORKPLAN.md](docs/WORKPLAN.md), and original specification [TASK_2.11.md](docs/TASK_2.11.md). |
| [viz/](viz/), [figures/](figures/) | Interactive per-EM-step track viewer (`viz/learning_player.py`) and static presentation figures (`figures/make_figures.py`). |
| [hub/](hub/), [scratch/](scratch/) | Cluster execution scripts ([hub/README.md](hub/README.md)) and read-only Wave-0 diagnostic scripts (`scratch/`). |

---

## Verified Scientific Findings

1. **Exact additive drag law:** $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ holds to `0.34%–1.29%` RMS with $D_{\text{body}} \approx 2.13\ \mu\text{m}^2/\text{s}$ (9NA) and $3.09\ \mu\text{m}^2/\text{s}$ (P22), independently bounded by 2D Brinkman FEM ($\lambda_B \le 3.3\text{–}3.9\text{ nm}$).
2. **Information ceiling on bond counting:** Median constant-$k$ dwell runs last 7–27 frames while distinguishing $k=3$ from $4$ at 90% accuracy requires ~94 frames; unsupervised Exodia reaches `99.86%` of the movie-level oracle and `89.1%` of the per-particle Bayes ceiling.
3. **Edge-midpoint emissions & strobe imaging:** Empirical jump variance across 60,005 real transitions yields $w_{\text{dest}} = 0.5004 \pm 0.0123$ (`40.8σ` from source/destination); split-half IV regression on `dt = 0.2 s` proves strobe imaging ($R_{\text{IV}} = -0.00026 \pm 0.00189$, `88.2σ` from motion blur).
4. **Hard left-truncation (`L >= 5`):** All 156 real movies filter tracks shorter than 5 frames; modelling `-K log P(L >= 5 | L >= 1)` cuts `kloss` error to ~1%.
5. **In-likelihood depletion identifies `kdig`:** Bulk-solution depletion is confounded by surface accumulation; modelling $k_{\text{on}}(t) = k_{\text{on},0} e^{-u E_{\text{cum}}(t)}$ inside the 3D CT-HMM cleanly separates cutting conditions from catalytically dead `C12`.
6. **Open observation:** Subsampling real `dt = 0.2 s` movies to `dt = 5 s` shifts fitted `kon` and `kloss` upward by 5–14%, whereas simulated movies (with or without anchor wobble) remain stable within 3%. Thinning to `1 s` agrees within 0.5%, validating the production `C10` stride fit.

---

## Citation & License

Released under the [MIT License](LICENSE). Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff).

```bibtex
@software{demerci2026exodia,
  author  = {Demerci, Timur and Samonig, Gregor},
  title   = {{EXODIA}: Explicit O-antigen Diffusion Inference of Anchors},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/tdmerci/hackathon13}
}
```
