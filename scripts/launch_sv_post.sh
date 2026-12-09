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
#   FROM=vis bash scripts/launch_sv_post.sh   resume after step 1: only the shards
#     with no vis_<phase>_gc_<k>.parquet yet (checkpointed ones resume), then 3-4
#   CLUSTER=spock: submit on spock (partition all; shares /scratch + venv)
#   IDX_TRAIN=.. IDX_EVAL=..: explicit shard lists (split work across clusters;
#     a shard must run on ONE cluster at a time -- checkpoints are per shard;
#     IDX_<phase>=skip submits nothing for that phase)
#   ONLY=vis: stop after step 2
set -eu
BUILD=${1:-}
FROM=${FROM:-build}
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
OUT=${OUT:-/scratch/kp0374/search_bank_sv/full}
SV=precomputed://gs://seunglab2/drosophila_v0/ws_190410_FAFB_v02_ws_size_threshold_200
NV_TRAIN=${NV_TRAIN:-160}
NV_EVAL=${NV_EVAL:-40}
NM=${NM:-32}
LOG=$WT/slurm_outputs
PART=preempt
[ "${CLUSTER:-sarek}" = spock ] && PART=all
# spockmk2-02 fails every launch ("user env retrieval failed", 67x on 2026-12-08)
EXCLUDE=${EXCLUDE-}
[ "${CLUSTER:-sarek}" = spock ] && EXCLUDE=${EXCLUDE:-spockmk2-02}
COMMON="--partition=$PART --account=pni --qos=normal --requeue"
[ -n "$EXCLUDE" ] && COMMON="$COMMON --exclude=$EXCLUDE"
SVB="cd $WT && PYTHONUNBUFFERED=1 $PY scripts/build_sv_bank.py --out $OUT"

DEP=""
if [ "$FROM" = build ]; then
  T=$(sbatch --parsable $COMMON --dependency=afterok:$BUILD --job-name=sv-tables --cpus-per-task=8 --mem=256G \
    --time=06:00:00 --output=$LOG/sv-tables-%j.out --wrap="$SVB --merge && $SVB --tables")
  DEP="--dependency=afterok:$T"
else
  T=skipped
fi
V=""
for P in train eval; do
  n=$NV_TRAIN; [ $P = eval ] && n=$NV_EVAL
  want=IDX_${P^^}
  if [ -n "${!want:-}" ]; then
    idx=${!want}
  elif [ "$FROM" = build ]; then
    idx=0-$((n - 1))
  else
    idx=$(for k in $(seq 0 $((n - 1))); do [ -f "$OUT/vis_${P}_gc_$k.parquet" ] || echo $k; done | paste -sd,)
  fi
  if [ -z "$idx" ]; then echo "$P: all $n shards done"; continue; fi
  if [ "$idx" = skip ]; then echo "$P: skipped"; continue; fi
  v=$(sbatch --parsable $COMMON $DEP --array=$idx --time=06:00:00 \
    --export=ALL,B=$OUT,PHASE=$P,TABLE=$P.npz,WHICH=all,SITES=sv_sites.parquet,TAG=_gc,NSHARD=$n,EXTRA="--gate-cols --sv-url $SV" \
    "$NG/scripts/measure_flip_visibility.slurm")
  echo "$P: shards $idx -> $v"
  V="$V:$v"
done
if [ "${ONLY:-}" = vis ]; then echo "CHAIN vis=${V#:} (ONLY=vis)"; exit 0; fi
ADEP=""
[ -n "$V" ] && ADEP="--dependency=afterok$V"
A=$(sbatch --parsable $COMMON $ADEP --job-name=sv-accept --cpus-per-task=8 --mem=256G \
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
