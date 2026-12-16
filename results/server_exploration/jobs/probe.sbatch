#!/bin/bash
#SBATCH -t 5
#SBATCH --mem=4G
#SBATCH -c 2
source /studwork/work/$USER/code/env.sh
echo "host=$(hostname) cpus=$(nproc) $(lscpu | grep 'Model name' | sed 's/.*: *//')"
ls -d $W/code/pipeline >/dev/null && echo "scratch visible" || echo "SCRATCH NOT VISIBLE"
$PY -c "
import torch, numpy, pandas
print('torch ok', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', round(torch.cuda.get_device_properties(0).total_memory/2**30,1) if torch.cuda.is_available() else '')
from pipeline.sim_test import simulate_movie
m,t=simulate_movie(kon=0.017,koff=0.003,kdig=0.012,D_anchor=0.57,seed=1)
print('sim ok rows', len(m.frame))
"
