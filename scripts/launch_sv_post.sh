#!/bin/bash
# Whole-history supervoxel bank, after the build shards (sv_bank_full.slurm),
# as a SLURM dependency chain (run on the login node):
#   1 --merge, --tables                     (all candidate sites, overlap-free)
#   2 gate + visibility in ONE pass per phase, sharded
#     (ngllib measure_flip_visibility.py --gate-cols --sv-url)
#   3 --tables --accept: the local bank's finalize rule (gate-clean & (targeted
#     or own pixels <= 100 nm from an edit point) & own px >= 196) -> *_gated
#   4 mesh assembly of the gated tables, sharded
#   bash scripts/launch_sv_post.sh <build array job id>
set -eu
BUILD=$1
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
OUT=${OUT:-/scratch/kp0374/search_bank_sv/full}
SV=precomputed://gs://seunglab2/drosophila_v0/ws_190410_FAFB_v02_ws_size_threshold_200
NV_TRAIN=${NV_TRAIN:-160}
NV_EVAL=${NV_EVAL:-40}
NM=${NM:-32}
LOG=$WT/slurm_outputs
COMMON="--partition=preempt --account=pni --qos=normal"
SVB="cd $WT && PYTHONUNBUFFERED=1 $PY scripts/build_sv_bank.py --out $OUT"

T=$(sbatch --parsable $COMMON --dependency=afterok:$BUILD --job-name=sv-tables --cpus-per-task=8 --mem=256G \
  --time=06:00:00 --output=$LOG/sv-tables-%j.out --wrap="$SVB --merge && $SVB --tables")
V=""
for P in train eval; do
  n=$NV_TRAIN; [ $P = eval ] && n=$NV_EVAL
  v=$(sbatch --parsable --dependency=afterok:$T --array=0-$((n - 1)) --time=06:00:00 \
    --export=ALL,B=$OUT,PHASE=$P,TABLE=$P.npz,WHICH=all,SITES=sv_sites.parquet,TAG=_gc,EXTRA="--gate-cols --sv-url $SV" \
    "$NG/scripts/measure_flip_visibility.slurm")
  V="$V:$v"
done
A=$(sbatch --parsable $COMMON --dependency=afterok$V --job-name=sv-accept --cpus-per-task=8 --mem=256G \
  --time=06:00:00 --output=$LOG/sv-accept-%j.out \
  --wrap="$SVB --tables --accept '$OUT/vis_*_gc_*.parquet' --near-nm 100 --min-own-px 196 --suffix _gated")
M=""
for P in train eval; do
  m=$(sbatch --parsable $COMMON --dependency=afterok:$A --array=0-$((NM - 1)) --job-name=sv-mesh-$P \
    --cpus-per-task=24 --mem=96G --time=08:00:00 --output=$LOG/sv-mesh-$P-%A_%a.out \
    --wrap="PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src $PY $NG/scripts/assemble_flip_meshes.py --table $OUT/${P}_gated.npz \
--out $OUT/meshes_${P}_gated --workers 24 --shard \$SLURM_ARRAY_TASK_ID/$NM")
  M="$M,$m"
done
echo "CHAIN tables=$T vis=${V#:} accept=$A meshes=${M#,}"
