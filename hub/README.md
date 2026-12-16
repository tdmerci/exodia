# Running the pipeline on JupyterHub

Total compute: ~2.3 CPU-h for `data/` + ~12 CPU-h for `test/` (130 of the 270 test jobs are N = 18
fits, ~4 min each). Wall time ≈ 14.5 CPU-h / cores, but at least ~6 min (the longest single job).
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
count, and runs the golden oracle-HMM test (it must print `7 passed`; expected accuracies
0.468 / 0.500 / 0.544).

## 3. Run

```bash
nohup bash hub/run.sh > run_v1.log 2>&1 &
tail -f run_v1.log           # Ctrl-C stops tailing, not the run
```

Optional knobs: `WORKERS=32 OUT=runs/v1 MAX_ITER=40 VALIDATE_REGIME=1 nohup bash hub/run.sh ...`
(`VALIDATE_REGIME=1` adds all 4 hypotheses on `data/` for regime-ID validation, ~+12 CPU-h; run it
after v1 is safe).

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

## What v1 contains / what is still placeholder

- **Bonds**: per-movie EM HMM (gap-aware, per-track random diffusion scale), rounded posterior mean.
- **kon, D_anchor, kloss**: per-movie EM. kon is still the movie average of kon·c(t). The depletion
  round fixes that.
- **kdig / koff: PLACEHOLDER.** `kdig = 0` for data movies of C12, otherwise `kdig = 0.64·kloss`.
  Replace with `assemble --kdig-csv kdig.csv` (columns `movie_id,kdig,koff`) once `src.kdig` exists.
- **Test regime** (particle, N): max log-likelihood over the fitted hypotheses. Override with
  `assemble --regime-csv regime.csv` (columns `movie_id,particle,n_max`).
- **Depletion round**: `python -m src.run_all fit --split data --out runs/v1 --c-profiles c.csv`
  (columns `movie_id,bin_start_s,bin_end_s,c`), then assemble again. The `_c` fits are preferred automatically.
- Re-assembling is cheap (minutes, no refitting):
  `python3 -m src.run_all assemble --out runs/v1 --submission runs/v1/submission [--kdig-csv ...] [--regime-csv ...]`
