#!/usr/bin/env bash
# One-time setup on the JupyterHub "Science Notebook" (run from a Jupyter terminal, in the repo):
#     bash hub/setup.sh
# - checks/installs Python deps (numba, pyarrow) into the user site
# - unpacks the dataset zip into ./data_hub/ (upload Phage_tracking_kinetics_hackaton.zip to the
#   repo root first, or let it try the Zenodo download)
# - runs a 7-test smoke check (golden oracle-HMM + 6 contract tests; `pytest -q` runs all 13)
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"

if command -v module >/dev/null 2>&1; then module load sci/2026.10 2>/dev/null || true; fi
PY=${PY:-python3}
echo "== python: $($PY --version) at $(command -v $PY)"

$PY - <<'EOF'
import importlib
for m in ("numpy", "scipy", "pandas"):
    importlib.import_module(m)
print("numpy/scipy/pandas OK")
EOF
$PY -c "import pyarrow" 2>/dev/null || $PY -m pip install --user --quiet pyarrow
$PY -c "import numba" 2>/dev/null || $PY -m pip install --user --quiet numba
$PY -c "import numba, pyarrow, numpy; print('numba', numba.__version__, '| pyarrow', pyarrow.__version__, '| numpy', numpy.__version__)"
$PY -c "import os; print('usable CPUs:', len(os.sched_getaffinity(0)))"

# ---- data ----------------------------------------------------------------------------
DATA="$REPO/data_hub/Phage_tracking_kinetics_hackaton/public"
if [ ! -f "$DATA/conditions.csv" ]; then
  ZIP="$REPO/Phage_tracking_kinetics_hackaton.zip"
  if [ ! -f "$ZIP" ]; then
    echo "== dataset zip not found; trying Zenodo (record 24957323)"
    curl -L --fail -o "$ZIP" "https://zenodo.org/records/24957323/files/Phage_tracking_kinetics_hackaton.zip?download=1" \
      || { echo "!! download failed: upload Phage_tracking_kinetics_hackaton.zip to $REPO and rerun"; exit 1; }
  fi
  echo "== unpacking $ZIP"
  mkdir -p "$REPO/data_hub"
  $PY -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$ZIP" "$REPO/data_hub"
fi
echo "== data: $DATA ($(ls "$DATA/data/tracks" | wc -l) data movies, $(ls "$DATA/test/tracks" | wc -l) test movies)"

# ---- sanity check --------------------------------------------------------------------
export PHAGE_PUBLIC_DIR="$DATA"
$PY -m pip install --user --quiet pytest 2>/dev/null || true
$PY -m pytest -q tests/test_golden.py::test_golden_oracle_hmm_ceiling tests/test_contracts_and_scoring.py \
  && echo "== setup OK — now: nohup bash hub/run.sh > run_v1.log 2>&1 &"
