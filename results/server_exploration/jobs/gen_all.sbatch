#!/bin/bash
#SBATCH -J gen_all
#SBATCH -p cpu
#SBATCH -c 128
#SBATCH --mem=240G
#SBATCH -t 180
source /studwork/work/$USER/code/env.sh
cd $W/code
G="$PY experiments/dl_synth/generate.py --templates $W/data/templates.csv --workers 124"
set -x
$G --mode adapted --seed 1 --n 20000 --out $W/data/D1_adapted
$G --mode wide    --seed 2 --n 5000  --out $W/data/D2_wide
for m in stress_fast stress_n18 stress_inactive stress_weak stress_fewtracks stress_highnoise; do
  $G --mode $m --seed 3 --n 300 --out $W/data/D3_$m; done
for m in mismatch_het_hi mismatch_het_none mismatch_mob_hi mismatch_gaps_hi; do
  $G --mode $m --seed 4 --n 300 --out $W/data/D4_$m; done
du -sh $W/data/*
