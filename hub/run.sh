#!/usr/bin/env bash
# Full pipeline run on the Hub (EM + L-BFGS polish per job). Resumable: rerunning skips every
# finished (movie, hypothesis) job.
#     nohup bash hub/run.sh > run_v1.log 2>&1 &      # then: tail -f run_v1.log
# Env knobs:
#     OUT=runs/v1        output directory
#     WORKERS=32         parallel processes (default: all usable CPUs)
#     MAX_ITER=40        EM iterations per fit (followed by default L-BFGS polish)
#     VALIDATE_REGIME=1  also fit all 4 (particle, N) hypotheses on data/ (for likelihood regime-ID validation)
# Tip: for a ~3-4x faster 75-job test/ run + test/ C12 kdig=0 calling, run `src.regime` first and
# pass `--regime-csv "$OUT/regime/regime_test.csv"` to `fit --split test`, `src.kdig`, and `assemble`
# (see hub/README.md).
set -uo pipefail
cd "$(dirname "$0")/.."
if command -v module >/dev/null 2>&1; then module load sci/2026.10 2>/dev/null || true; fi
PY=${PY:-python3}
export PHAGE_PUBLIC_DIR=${PHAGE_PUBLIC_DIR:-$PWD/data_hub/Phage_tracking_kinetics_hackaton/public}
if [ ! -f "$PHAGE_PUBLIC_DIR/conditions.csv" ]; then
  echo "!! No dataset at $PHAGE_PUBLIC_DIR"
  echo "!! Run 'bash hub/setup.sh' first (it finds/unpacks the data), or export PHAGE_PUBLIC_DIR=/path/to/public"
  exit 2
fi
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=${OUT:-runs/v1}
MAX_ITER=${MAX_ITER:-40}
W=${WORKERS:+--workers $WORKERS}
mkdir -p "$OUT"
echo "== $(date) start OUT=$OUT data=$PHAGE_PUBLIC_DIR"

# 1) data/: known (particle, N) per condition — 75 EM+polish jobs
$PY -m src.run_all fit --split data --out "$OUT" --max-iter "$MAX_ITER" $W
# 2) test/: dt!=1 -> (9NA,6); others -> all 4 hypotheses — 270 jobs (pass --regime-csv for 75 jobs)
$PY -m src.run_all fit --split test --out "$OUT" --max-iter "$MAX_ITER" $W
# 3) baseline assembly (data/ C12 -> kdig=0, else 0.64*kloss; follow up with src.regime + src.kdig
#    and re-run assemble with --regime-csv and --kdig-csv so test/ C12 also gets kdig=0)
$PY -m src.run_all assemble --out "$OUT" --submission "$OUT/submission"
# 4) package: small results (fits + stats, for kdig/regime work) and the submission
tar czf "$OUT/fits_v1.tgz" "$OUT/fits" "$OUT/fits_summary.csv" "$OUT/assembly_choices.csv"
tar czf "$OUT/submission_v1.tgz" -C "$OUT" submission
echo "== $(date) v1 done: $OUT/submission_v1.tgz, $OUT/fits_v1.tgz"

# 5) optional: regime-ID validation on data/ (all 4 hypotheses per movie)
if [ "${VALIDATE_REGIME:-0}" = "1" ]; then
  $PY -m src.run_all fit --split data --hypotheses all --out "$OUT" --max-iter "$MAX_ITER" $W
  $PY -m src.run_all assemble --out "$OUT" --submission "$OUT/submission"
  tar czf "$OUT/fits_v1.tgz" "$OUT/fits" "$OUT/fits_summary.csv" "$OUT/assembly_choices.csv"
  echo "== $(date) regime validation fits done"
fi
