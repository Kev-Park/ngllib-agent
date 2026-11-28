#!/bin/bash
#SBATCH --job-name=edit-crawl
#SBATCH --partition=all
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_outputs/edit-crawl-%j.out

# Raw FlyWire edit-history crawl (scripts/crawl_edit_history.py) — network-bound,
# no GPU. Written for SPOCK (spockmk2 SLURM, partition `all`), used while
# slogin-gpu01 is down; on sarek swap in the preempt header. Resumable: resubmit
# with the same OUT to continue (finished roots are skipped, lost op details are
# backfilled). Submit from /scratch/kp0374/ngllib-agent.
set -eu
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
OUT=${OUT:-/scratch/kp0374/flywire_edit_store}
SEEDS=${SEEDS:---roots-table proofread_neurons --roots-from segment_positions.parquet}
WORKERS=${WORKERS:-6}
LIMIT=${LIMIT:-0}
UV_CACHE_DIR=/tmp/uvcache_kp0374 TMPDIR=/tmp \
  uv run --no-sync python scripts/crawl_edit_history.py \
    $SEEDS --out "$OUT" --workers "$WORKERS" --limit "$LIMIT"
