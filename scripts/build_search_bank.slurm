#!/bin/bash
#SBATCH --job-name=search-bank
#SBATCH --partition=all
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_outputs/search-bank-%j.out

# v630 search bank from the raw edit store (scripts/build_search_bank.py).
# CPU + CAVE get_roots/get_leaves; written for SPOCK (partition `all`) while
# slogin-gpu01 is down. Submit from /scratch/kp0374/ngllib-agent.
set -eu
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
STORE=${STORE:-/scratch/kp0374/flywire_edit_store}
OUT=${OUT:-/scratch/kp0374/search_bank_v630_pilot}
# EXTRA="--store <closure-store> ..." adds closure-crawl stores (see foreign_roots.parquet)
UV_CACHE_DIR=/tmp/uvcache_kp0374 TMPDIR=/tmp \
  uv run --no-sync python scripts/build_search_bank.py --store "$STORE" --out "$OUT" ${EXTRA:-}
