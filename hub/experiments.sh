#!/usr/bin/env bash
# The standard experiment battery, most decision-relevant first. Resumable (finished jobs skip).
#     nohup bash hub/experiments.sh > experiments.log 2>&1 &
# Results: results/<exp>/summary.md (+ summary.csv). Only the summaries are tracked by git.
set -uo pipefail
cd "$(dirname "$0")/.."
S="bash hub/sweep.sh"
W=${WORKERS:+--workers $WORKERS}

# 1) Ablation on the 6 labelled movies (10 variants x 6 movies = 60 jobs, ~1-2 CPU-h; ms4 ~4x cost)
#    Answers: polish vs longer EM vs multi-start; do gaps / random effect / tau matter; argmax vs mean.
$S --exp ablate_labelled --variants all $W || { echo "!! ablation sweep failed"; exit 1; }

# 2) Consistency on data/ (no truth): within-condition spread of D_anchor/kloss/kon, prod vs ms4
#    (150 jobs, ~5 CPU-h; includes the N=18 conditions C01/C03 and C10 at 18k frames)
$S --exp consistency_data --split data --movies all --variants prod ms4 $W || { echo "!! data sweep failed"; exit 1; }

# 3) Package the summaries for download (raw json/npz stay on the Hub)
tar czf results_summaries.tgz results/*/summary.md results/*/summary.csv results/*/variants.json \
  && echo "== summaries in results_summaries.tgz"
