#!/bin/bash
#SBATCH --job-name=sv-bank
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/sv-bank-%A_%a.out

# Whole-history supervoxel bank, one shard per array task
# (scripts/build_sv_bank.py --shard k/n). Afterwards: --merge, --tables, gate.
#   sbatch --array=0-15 scripts/sv_bank_full.slurm
#   dry run: --export=ALL,OUT=<dir>,EXTRA="--sample 300" --array=0-1
# A shard whose sv_sites.parquet exists is skipped (requeue after preemption).
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
OUT=${OUT:-/scratch/kp0374/search_bank_sv/full}
K=$SLURM_ARRAY_TASK_ID; N=$SLURM_ARRAY_TASK_COUNT
D=$OUT/shard_$(printf %03d "$K")
if [ -f "$D/sv_sites.parquet" ]; then echo "shard $K done already"; exit 0; fi
export PYTHONUNBUFFERED=1 PYTHONPATH=$WT/src
/scratch/kp0374/ngllib-agent/.venv/bin/python "$WT/scripts/build_sv_bank.py" \
  --store /scratch/kp0374/flywire_edit_store --out "$OUT" --shard "$K/$N" --workers 24 ${EXTRA:-}
