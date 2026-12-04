#!/bin/bash
#SBATCH --job-name=giant-recover
#SBATCH --partition=all
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=slurm_outputs/giant-recover-%j.out

# Partial-flip recovery of giant units (scripts/recover_giant_units.py). CPU +
# label reads; written for SPOCK (partition `all`). Runs from the search-env
# worktree with the production checkout's venv (same dependencies).
set -eu
WT=${WT:-/scratch/kp0374/wt/ngllib-agent-search-env}
cd "$WT"
export PYTHONUNBUFFERED=1
BANK=${BANK:-/scratch/kp0374/search_bank_v630_sv3d}
STORE=${STORE:-/scratch/kp0374/flywire_edit_store}
/scratch/kp0374/ngllib-agent/.venv/bin/python scripts/recover_giant_units.py --bank "$BANK" --store "$STORE" ${EXTRA:-}
