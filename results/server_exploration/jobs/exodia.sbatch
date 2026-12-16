#!/bin/bash
source /studwork/work/$USER/code/env.sh
export PYTHONPATH=$W/main PHAGE_PUBLIC_DIR=$W/public
cd $W/main
echo "start $(date) on $(hostname), $SLURM_CPUS_PER_TASK cpus"
# sanity check on the 6 labelled example movies (prints score.py numbers), alongside the full run
$PY -m pipeline.run --mode examples --engine exodia --workers 6 > $W/logs/exodia_examples.out 2>&1 &
$PY -m pipeline.run --mode full --engine exodia --workers $((SLURM_CPUS_PER_TASK-6)) --out-dir $W/runs/submission_exodia
echo "full run exit code $? at $(date)"
wait
echo "examples finished $(date)"
