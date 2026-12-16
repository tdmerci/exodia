#!/bin/bash
# usage: sbatch ... rl.sbatch NAME "<rl_bonds args>"
source /studwork/work/$USER/code/env.sh
cd $W/code
EXTRA="$W/data/D2_wide $W/data/D3_stress_fast $W/data/D3_stress_n18 $W/data/D3_stress_highnoise $W/data/D4_mismatch_het_hi $W/data/D4_mismatch_het_none $W/data/D4_mismatch_mob_hi $W/data/D4_mismatch_gaps_hi"
$PY experiments/dl_synth/rl_bonds.py --data $W/data/D1_adapted --out $W/runs/rl/$1 --workers $((SLURM_CPUS_PER_TASK-1)) --extra $EXTRA $2
