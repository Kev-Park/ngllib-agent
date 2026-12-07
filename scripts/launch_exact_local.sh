#!/bin/bash
# Exact-time (v630 = 2023-03-21T08:10:01.194185Z) local-flip bank, end to end,
# as a SLURM dependency chain (run on the login node):
#   1 build_local_bank --t630                       (CAVE, CPU)
#   2 CPU gate per phase || visibility of every site (sharded)   [after 1]
#   3 finalize: gate-clean & (targeted or own pixels <= 100 nm from an edit
#     point) & own px >= 196; meshes linked from the bracket bank where the
#     spec is identical, the rest assembled                      [after 2]
#   bash scripts/launch_exact_local.sh
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
BANK=/scratch/kp0374/search_bank_v630_exact
B=$BANK/local_bank
OLD=/scratch/kp0374/search_bank_v630_sv3d/local_bank
LOG=$WT/slurm_outputs
COMMON="--partition=preempt --account=pni --qos=normal"
mkdir -p "$B"

A=$(sbatch --parsable $COMMON --job-name=lbank-exact --cpus-per-task=48 --mem=128G --time=12:00:00 \
  --output=$LOG/lbank-exact-%j.out \
  --wrap="cd $WT && PYTHONUNBUFFERED=1 PYTHONPATH=$WT/src $PY scripts/build_local_bank.py --bank $BANK \
--store /scratch/kp0374/flywire_edit_store --out $B --t630 2023-03-21T08:10:01.194185Z --workers 48")
DEPS=""
for P in train eval; do
  g=$(sbatch --parsable $COMMON --dependency=afterok:$A --job-name=gate-x-$P --cpus-per-task=32 --mem=96G \
    --time=10:00:00 --output=$LOG/gate-x-$P-%j.out \
    --wrap="PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src $PY $NG/scripts/gate_local_flips.py --table $B/$P.npz \
--sites $B/local_sites.parquet --phase $P --out $B/gate_$P.parquet --workers 32")
  DEPS="$DEPS:$g"
done
V1=$(sbatch --parsable --dependency=afterok:$A --array=0-11 \
  --export=ALL,B=$B,PHASE=train,TABLE=train.npz,WHICH=all "$NG/scripts/measure_flip_visibility.slurm")
V2=$(sbatch --parsable --dependency=afterok:$A --array=0-3 \
  --export=ALL,B=$B,PHASE=eval,TABLE=eval.npz,WHICH=all "$NG/scripts/measure_flip_visibility.slurm")
REUSE="--reuse $OLD/train.npz:$OLD/meshes_train --reuse $OLD/train_gated.npz:$OLD/meshes_train_gated"
REUSE="$REUSE --reuse $OLD/eval.npz:$OLD/meshes_eval --reuse $OLD/eval_gated.npz:$OLD/meshes_eval_gated"
F=$(sbatch --parsable --dependency=afterok$DEPS:$V1:$V2 \
  --export=ALL,B=$B,EXTRA="--vis $B/vis_{phase}_*.parquet --min-own-px 196 --near-nm 100 $REUSE" \
  "$WT/scripts/finalize_local_bank.slurm")
echo "CHAIN local=$A gates=${DEPS#:} vis=$V1,$V2 finalize=$F"
