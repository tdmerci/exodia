#!/usr/bin/env bash
# Run any experiments.sweep command on the Hub with the right environment.
#     nohup bash hub/sweep.sh --exp ablate1 --variants prod em_only ms4 no_re > sweep_ablate1.log 2>&1 &
# All arguments go to `python -m experiments.sweep` (see `bash hub/sweep.sh --list` / `--help`).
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
echo "== $(date) sweep $*"
$PY -m experiments.sweep "$@"
rc=$?
echo "== $(date) sweep finished (exit $rc)"
exit $rc
