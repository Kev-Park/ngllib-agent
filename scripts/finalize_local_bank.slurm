#!/bin/bash
#SBATCH --job-name=lbank-final
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/lbank-final-%j.out

# Gate-filtered flip tables + their meshes (scripts/finalize_local_bank.py),
# then assemble only the meshes whose spec changed (ngllib search-env).
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
B=/scratch/kp0374/search_bank_v630_sv3d/local_bank
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src:$WT/src
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
$PY "$WT/scripts/finalize_local_bank.py" --bank "$B"
for P in train eval; do
  $PY "$NG/scripts/assemble_flip_meshes.py" --table "$B/${P}_gated.npz" --out "$B/meshes_${P}_gated" --workers 24
done
echo "LBANK_FINAL_DONE"
