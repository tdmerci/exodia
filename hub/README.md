# Running the pipeline on JupyterHub

> **Note (17 Dec):** this guide covers the `src/` engine. The submission came from the Exodia engine,
> run on the ILSB server with `pipeline.run --mode full --engine exodia` and then
> `experiments/ilsb_max_opt/build_exodia_max.py`; see [HANDOVER.md](../HANDOVER.md). The full test
> suite now has 24 tests, not the 13 mentioned below.

Each fit runs `src.fit.fit_movie` (gap-aware EM with per-track random diffusion scale $\tau = 0.14$ +
L-BFGS-B direct-likelihood polish, on by default). Two `test/` modes are available:

- **Regime-guided (recommended, 75 `test/` jobs):** run `python3 -m src.regime --out "$OUT"` first
  (seconds; LOMO-CV on `data/`: 96% condition, 100% phage, 98.7% $N$, 100% `C12`), then pass
  `--regime-csv "$OUT/regime/regime_test.csv"` to `src.run_all fit --split test` (~3–4× faster than
  4-hypothesis fitting).
- **Default `hub/run.sh` (`--hypotheses auto`, 270 `test/` jobs):** fits `data/` (75 jobs) + all 4
  `(particle, N)` hypotheses for every `dt = 1 s` `test/` movie (130 of the 270 test jobs are `N = 18`).

Memory: < 1 GB per worker (C10 movies are the largest).

## 1. Start the server

Science Notebook → software **`sci/2026.10`** → GPU **`NVIDIA T4 (More vCPUs)`** (we don't use the GPU,
we want the cores) → Memory **32 GB** → CPU as high as allowed. Then open a **Terminal**.

## 2. Get the code and data (once)

```bash
git clone https://github.com/tdmerci/hackathon13.git && cd hackathon13
# private repo? use  git clone https://<user>:<token>@github.com/tdmerci/hackathon13.git
# or upload a zip of the repo and unzip it.
```

Upload `Phage_tracking_kinetics_hackaton.zip` (608 MB, from the laptop's repo root) into
`hackathon13/` with the Jupyter file browser. If you skip this, `setup.sh` tries Zenodo.

```bash
bash hub/setup.sh
```

This installs `numba`/`pyarrow` if missing, unpacks the data to `data_hub/`, prints the usable CPU
count, and runs the 7-test smoke check (`test_golden_oracle_hmm_ceiling` + 6 contract tests; must print
`7 passed`). Running the full `python3 -m pytest -q` suite executes all **13 tests** (all 7 golden +
6 contract/scoring tests).

## 3. Run

```bash
nohup bash hub/run.sh > run_v1.log 2>&1 &
tail -f run_v1.log           # Ctrl-C stops tailing, not the run
```

Optional knobs: `WORKERS=32 OUT=runs/v1 MAX_ITER=40 VALIDATE_REGIME=1 nohup bash hub/run.sh ...`
(`VALIDATE_REGIME=1` adds all 4 hypotheses on `data/` for likelihood-based regime-ID validation; run it
after the main submission is safe).

**It resumes.** If the server is culled or you kill it, rerun the same command; finished jobs
(`runs/v1/fits/<split>/*.json`) are skipped. Failed jobs leave a `*.err` traceback next to them.
Check the Hub's idle-culling policy before leaving it overnight. Keeping the tab open helps.

## 4. Get the results back

`run.sh` ends by writing:

| file | content | size |
|---|---|---|
| `runs/v1/submission_v1.tgz` | `submission/params_data.csv`, `params_test.csv`, `bonds/<movie>.csv` × 150 | ~150 MB |
| `runs/v1/fits_v1.tgz` | per (movie, hypothesis): fit json + npz (bonds, 60 s binned expected gain/loss stats for `kdig`) + `fits_summary.csv` | small |

Download both via the file browser (right-click → Download).

## Alternative: the Exodia engine (`pipeline.run`)

`hub/run.sh` and everything above drive the `src/` engine. The Exodia engine
(`pipeline/exodia.py`, better scores on the example movies, see [../HANDOVER.md](../HANDOVER.md))
has its own single-command runner and no hub script yet:

```bash
export PHAGE_PUBLIC_DIR=${PHAGE_PUBLIC_DIR:-$PWD/data_hub/Phage_tracking_kinetics_hackaton/public}
python3 -m pip install --user scikit-learn          # needed by the experiment modules it imports
python3 -m pipeline.run --mode examples --engine exodia --workers 6     # sanity: prints score.py numbers
nohup python3 -m pipeline.run --mode full --engine exodia --workers 32 \
    --out-dir runs/exodia/submission > run_exodia.log 2>&1 &
```

It does regime identification, fits, the per-phage `kdig` prior, decoding and submission validation
in one go, and **resumes**: fits are pickled per movie under `<out-dir>/cache/exodia/`, so rerunning
the same command skips finished movies. It has only been run on the laptop (about 5 minutes per
standard movie; N = 18 untimed) and never on the Hub. Budget roughly 1 GB per worker.

## What `hub/run.sh` produces & Running `src.regime` + `src.kdig`

- **Bonds**: per-movie gap-aware EM + per-track random diffusion scale ($\tau = 0.14$) + L-BFGS-B
  likelihood polish (`src.fit.fit_movie`), decoded by rounded posterior mean (`bonds_mean_round`).
- **`kon`, `D_anchor`, `kloss`**: per-movie EM + L-BFGS-B polish.
- **Important (`src.regime` + `src.kdig` for final v2 assembly):** `hub/run.sh` calls `run_all assemble`
  *without* `--regime-csv` or `--kdig-csv`, which selects `test/` `(particle, N)` by max log-likelihood
  and only zeroes `kdig` on `data/` `C12` movies (not `test/` `C12`). Both `src.regime` and `src.kdig`
  are now implemented, so once fits exist, re-assemble (minutes, no refitting) with:

```bash
export PHAGE_PUBLIC_DIR=${PHAGE_PUBLIC_DIR:-$PWD/data_hub/Phage_tracking_kinetics_hackaton/public}
python3 -m src.regime --out runs/v1
python3 -m src.kdig --out runs/v1 --regime-csv runs/v1/regime/regime_test.csv
python3 -m src.run_all assemble --out runs/v1 --submission runs/v1/submission \
    --regime-csv runs/v1/regime/regime_test.csv --kdig-csv runs/v1/kdig/kdig.csv
python3 -m src.scoring validate runs/v1/submission
```

- **Fast regime-guided `test/` fit (75 jobs instead of 270):** run `python3 -m src.regime --out "$OUT"`
  first and pass `--regime-csv "$OUT/regime/regime_test.csv"` directly to
  `python3 -m src.run_all fit --split test ...`.
- **Optional depletion round:** `src.kdig --value depletion` emits `c_profiles.csv`, which can be fed to
  `python3 -m src.run_all fit --split data --out runs/v1 --c-profiles runs/v1/kdig/c_profiles.csv`
  (tag suffix `_c`, preferred automatically by `assemble`).
