#!/bin/bash
# usage: sbatch ... physics.sbatch "<set1> <set2> ..." SHARD NSHARDS
source /studwork/work/$USER/code/env.sh
cd $W/code
for S in $1; do
  $PY experiments/dl_synth/physics_at_scale.py --data $W/data/$S --out $W/runs/physics/$S \
      --shard ${2:-0} --n-shards ${3:-1} --workers $SLURM_CPUS_PER_TASK
done
