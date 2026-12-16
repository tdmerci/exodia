#!/bin/bash
# usage: sbatch ... heur.sbatch "<heuristics.py args>"
source /studwork/work/$USER/code/env.sh
cd $W/code/experiments/dl_synth
echo "start $(date) on $(hostname) with $SLURM_CPUS_PER_TASK cpus: $1"
$PY heuristics.py $1
echo "end $(date)"
