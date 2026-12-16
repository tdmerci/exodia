# hackathon13 — 2.11 Single-Bond Kinetics from Particle Diffusion

Single-particle tracking analysis pipeline for inferring simultaneous phage–LPS bond counts $k(t) \in \{1, \dots, N\}$ and per-movie binding/cleavage kinetics ($k_{\text{on}}, k_{\text{off}}, k_{\text{dig}}, D_{\text{anchor}}$) from trajectories of bacteriophages **P22** and **9NA** diffusing on LPS-containing supported lipid bilayers.

- **Challenge author:** Horacio Andrés Vargas Guzman (ICMAB), `hguzman@icmab.es`
- **Data:** [zenodo.org/records/24957323](https://zenodo.org/records/24957323) (unpacked locally under `Phage_tracking_kinetics_hackaton/`, gitignored)
- **Status (16 Dec 2026, late afternoon):** All active pipeline modules, validation experiments, Gate-1 fallback submission, blind `test/` regime predictions, and presentation figures are implemented and committed (**13/13** `pytest` tests passing). Remaining work before the 17 Dec 10:00 freeze is finishing the 75 `data/` + 75 regime-guided `test/` batch fits and assembling/validating the final `submission/`.

## Repository Map

| File / Folder | Role |
|---|---|
| [HANDOVER.md](HANDOVER.md) | **Start here.** Live project state (16 Dec), achieved benchmark tables, settled findings, and exact commands to complete the 150-movie batch fit and submission assembly. |
| [WORKPLAN.md](WORKPLAN.md) | 16–17 Dec operational decisions, work packages (`T0–T4`, `G1–G5`), gate status, traps, and status log. |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | 15 Dec foundational ground-truth verification findings (A–I), cross-field statistical framing, and original wave/gate architecture. |
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | Consolidated review & physical analysis covering supported-membrane/near-wall hydrodynamics, multivalent binding kinetics, statistical & cross-field SPT inference, and ML/SBI methods (2019–2026). |
| [TASK_2.11.md](TASK_2.11.md) | Original verbatim challenge specification. |
| `src/` | Production inference pipeline: `contracts`, `io`, `features`, `hmm`, `fit`, `regime`, `kdig`, `submit`, `scoring`, `run_fallback`, `run_all` (plus de-scoped Wave 1/3 stubs `simulate`, `refine`, `npe`, `net`). |
| `tests/` | Read-only 13-test verification suite (`test_contracts_and_scoring.py`: 6 parity/validator tests; `test_golden.py`: 7 ground-truth golden tests). |
| `experiments/` | Global-optimum and convergence validation scripts (`cmaes_check.py`, `em_polish_check.py`, `compare_polish.py`). |
| `figures/` | `make_figures.py` and the 5 presentation figures (`fig1_bond_ceiling.png` .. `fig5_polish.png`) generated directly from dataset and pipeline outputs. |
| `hub/` | JupyterHub setup/batch scripts (`setup.sh`, `run.sh`) and cluster execution guide ([hub/README.md](hub/README.md)). |
| `scratch/` | Read-only diagnostic scripts that produced the Wave 0 golden numbers (`tests/test_golden.py`). |

## Verified Headline Findings & Benchmark Results

1. **Exact mobility law:** $D(k) = (D_{\text{body}}^{-1} + k D_{\text{anchor}}^{-1})^{-1}$ to 0.34%–1.29% RMS, with $D_{\text{body}} \approx 2.13\ \mu\text{m}^2/\text{s}$ (9NA) and $3.09\ \mu\text{m}^2/\text{s}$ (P22). Correcting for $D_{\text{body}}$ halves boundary `D_anchor` $\log_{10}$ error (`0.134 → 0.065`).
2. **Bond ceiling & per-track random diffusion scale ($\tau = 0.14$):** Median constant-$k$ runs are 7–27 frames, so a fixed-scale oracle-parameter HMM reaches `share_exact` **0.468 / 0.500 / 0.544** (and the exact Fourier/Feynman–Kac sub-frame kernel adds only `+0.001`). Adding blink-gap scaling, 7-node Gauss–Hermite marginalization of per-track diffusion heterogeneity ($\ln s_i \sim \mathcal{N}(0, 0.14^2)$), L-BFGS likelihood polish, and rounded-posterior-mean decoding (`bonds_mean_round`) reaches **0.5067 / 0.5830 / 0.5789** (**0.5577** position-weighted across `examples_bonds`, vs. rolling baseline `0.413 / 0.442 / 0.488`).
3. **Ridge convergence & L-BFGS-B likelihood polish:** 40-iteration EM crawls along the `D_anchor`/valency ridge and stops 5–34 log-likelihood units below the global maximum (CMA-ES from default and far starts confirms a single global optimum). Finishing with central-difference L-BFGS-B (`src.fit.polish_mle`) reaches that optimum in 73–190 evaluations and improves `examples_kinetics` mean $|\log_{10}\text{ err}|$: `kon` `0.0734 → 0.0284`, `kloss` `0.0509 → 0.0305`, `D_anchor` `0.0147 → 0.0201`.
4. **`kdig` identifiability & production split:** Landing-rate decay is confounded by surface accumulation (refuted on ground truth). Post-hoc count regression on HMM posteriors is attenuated by the constant-`kon` prior; testing $k_{\text{on}}(t) = k_{\text{on}}\max(1 - a S(t), 0.05)$ inside the HMM log-likelihood (`src.kdig`, `--method lik`) detects strong depletion (`8PXAOX` $z = 6.54$) and stays null on `C12` (`BWPU3Z` $z = 0.37$, `FZKVZK` $z = -0.22$), while lower-flux movies fall below single-movie SNR (`SAUJ7P` $z = 0.98$, `X6BIQ3` $z = -0.52$). Production calls `kdig = 0` on `C12` (known on `data/`, via `src.regime` on `test/`) and `kdig = 0.64 * kloss` on active conditions (**3/3** zero calls, **~0.042** 4-parameter mean $|\log_{10}\text{ err}|$ on `examples_kinetics`).
5. **Blind `test/` regime identification:** `src.regime` extracts 17 physical movie summaries and fits regularized discriminant analysis stratified by `dt_s`. Leave-one-movie-out CV on `data/` (75 movies) reaches **96.0%** condition, **100%** phage, **98.7%** $N$, **100%** `rel_lps_conc`, and **100%** `C12` (`kdig = 0`) accuracy, allowing regime-guided single-hypothesis `test/` fitting (75 jobs instead of 270).

## Quick Start

```bash
# 1. Verify contracts + all 7 ground-truth golden tests (must print: 13 passed)
py -3.13 -E -m pytest -q

# 2. Identify blind test/ regimes (LOMO-CV on data/ + runs/v2/regime/regime_test.csv)
py -3.13 -E -m src.regime --out runs/v2

# 3. Optional Gate-1 floor submission (no EM; 150 movies, validated)
py -3.13 -E -m src.run_fallback --submission runs/v2/submission_fallback --regime-csv runs/v2/regime/regime_test.csv

# 4. Full parallel EM + L-BFGS polish fits (resumable per movie)
py -3.13 -E -m src.run_all fit --split data --out runs/v2 --workers 16
py -3.13 -E -m src.run_all fit --split test --out runs/v2 --workers 16 --regime-csv runs/v2/regime/regime_test.csv

# 5. Compute kdig/koff split, assemble final submission, and validate schema
py -3.13 -E -m src.kdig --out runs/v2 --regime-csv runs/v2/regime/regime_test.csv
py -3.13 -E -m src.run_all assemble --out runs/v2 --submission submission \
    --regime-csv runs/v2/regime/regime_test.csv --kdig-csv runs/v2/kdig/kdig.csv
py -3.13 -E -m src.scoring validate submission

# 6. Regenerate presentation figures (figures/fig1_bond_ceiling.png .. fig5_polish.png)
py -3.13 -E -m figures.make_figures --runs runs/v2
```
