#!/bin/bash
#SBATCH --job-name=sv-pilot
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/sv-pilot-%j.out

# Whole-history supervoxel bank PILOT: random N ops -> sites -> tables ->
# CPU gate -> visibility (scripts/build_sv_bank.py; ngllib search-env gate /
# visibility with --sv-url). Yield, cost per op, era mix, rule-table size.
#   sbatch --export=ALL,N=20000 scripts/sv_bank_pilot.slurm
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
OUT=${OUT:-/scratch/kp0374/search_bank_sv/pilot}
N=${N:-20000}
SV=precomputed://gs://seunglab2/drosophila_v0/ws_190410_FAFB_v02_ws_size_threshold_200
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src:$WT/src
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
$PY "$WT/scripts/build_sv_bank.py" --store /scratch/kp0374/flywire_edit_store --out "$OUT" --sample "$N" --workers 48
$PY "$WT/scripts/build_sv_bank.py" --tables --out "$OUT"
for P in eval train; do
  $PY "$NG/scripts/gate_local_flips.py" --table "$OUT/$P.npz" --sites "$OUT/sv_sites.parquet" --phase "$P" \
    --out "$OUT/gate_$P.parquet" --sv-url "$SV" --workers 32
  $PY "$NG/scripts/measure_flip_visibility.py" --table "$OUT/$P.npz" --sites "$OUT/sv_sites.parquet" \
    --gate "$OUT/gate_$P.parquet" --phase "$P" --which all --out "$OUT/vis_$P.parquet" --sv-url "$SV" --workers 32
done
echo "SV_PILOT_DONE"
