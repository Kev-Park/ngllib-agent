#!/bin/bash
#SBATCH --job-name=viewer-learn
#SBATCH --open-mode=append
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3090:5
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=05:00:00
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#
# Does a policy LEARN on the viewer backend as on the simulator? The same
# production config and topology as bench_viewer_train.slurm, run long enough
# to see the return move (ITERS x 8000 steps; default 120 = 960k), once per
# backend. Checkpoints go to a persistent directory and train.py resumes from
# it, so a preempted job continues after its requeue; the log is appended.
#   sbatch -o slurm_outputs/viewer-learn-%j.out -e slurm_outputs/viewer-learn-%j.out \
#     --export=ALL,BACKEND=viewer scripts/learn_viewer_train.slurm
# Returns are comparable WITHIN a backend over time, not between backends at
# one step: the selection-novelty bonus pays per segment a click selects, and
# the two renderers do not select on the same clicks.
set -u
AGENT=${AGENT:-/scratch/kp0374/wt/ngllib-agent-viewer}
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
export PYTHONPATH=$AGENT/src:$NGLLIB/src

BACKEND=${BACKEND:-viewer}
CONFIG=${CONFIG:-$AGENT/configs/native_zmaxleft_v7.yaml}
RUNNERS=${RUNNERS:-8}
ENVS=${ENVS:-4}
BATCH=${BATCH:-8000}
# 5 GPUs: Ray packs the 8 runners two per GPU onto the first four and the
# learner takes the fifth (--learner-gpu-index 4). Sharing GPU 0 ran it out of
# memory on BOTH backends (learner ~12 GB + two runners at 4-5 GB each).
GPU_PER_RUNNER=${GPU_PER_RUNNER:-0.5}
CPUS_PER_RUNNER=${CPUS_PER_RUNNER:-4}
ITERS=${ITERS:-120}
RUN=${RUN:-viewer-learn-$BACKEND}
CKPT=/scratch/kp0374/checkpoints/$RUN

# Simulator per-process caches (as bench_single_node_sps.slurm); the viewer ignores them.
export NGL_NATIVE_FETCH_WORKERS="${NGL_NATIVE_FETCH_WORKERS:-2}"
export NGL_NATIVE_MESH_LRU_MB="${NGL_NATIVE_MESH_LRU_MB:-128}"
export NGL_NATIVE_CHUNK_LRU_MB="${NGL_NATIVE_CHUNK_LRU_MB:-256}"
export NGL_NATIVE_VAO_LRU_MB="${NGL_NATIVE_VAO_LRU_MB:-256}"
# The viewer backend sizes its own mesh store (env.viewer_mesh_slots = 32,
# env.viewer_mesh_budget_mb = 384 per environment, enforced); NGL_NATIVE_VAO_LRU_MB
# above is the simulator's.
# The viewer's disk cache is OFF unless NGL_APP_CACHE_DIR is exported: this
# task's bank of neurons is far larger than a run revisits (42 GB written in
# an hour for almost no hits). It pays where episodes return to a small set
# of places.

echo "[viewer-learn] node=$(hostname) backend=$BACKEND config=$CONFIG runners=$RUNNERS envs=$ENVS batch=$BATCH iters=$ITERS"
echo "[viewer-learn] agent $(git -C $AGENT log --oneline -1) | ngllib $(git -C $NGLLIB log --oneline -1)"

# VIEWER_FULL_MESHES=1: meshes refine to full detail, as on the simulator (the
# backend's default stops at the coarse level: about half the triangles).
FULL_MESHES=""; [ -n "${VIEWER_FULL_MESHES:-}" ] && FULL_MESHES="--set env.viewer_coarse_meshes=false"
# Memory of the whole job every 5 minutes, from its cgroup (sacct's MaxRSS adds
# the pages ~170 processes share, once per process).
JOBCG=/sys/fs/cgroup$(awk -F: '{print $3}' /proc/self/cgroup | head -1 | sed 's#/step_.*##')
( while sleep 300; do
    echo "[mem] $(date +%H:%M) job=$(( $(cat $JOBCG/memory.current 2>/dev/null || echo 0) / 1073741824 ))G "\
"anon=$(awk '/^anon /{printf "%d", $2/1073741824}' $JOBCG/memory.stat 2>/dev/null)G procs=$(ps -u $USER --no-headers | wc -l)"
  done ) &
MEMLOG=$!

.venv/bin/python -m ngllib_agent.train \
  --config "$CONFIG" --set env.backend=$BACKEND ${EXTRA:---set env.viewer_wait=false --set env.viewer_prefetch_edits=false} $FULL_MESHES \
  --run-name "$RUN" --checkpoint-dir "$CKPT" \
  --no-spawn-curriculum --learner-gpu --learner-gpu-index ${LEARNER_GPU_INDEX:-4} \
  --num-env-runners "$RUNNERS" --num-envs-per-env-runner "$ENVS" \
  --num-gpus-per-env-runner "$GPU_PER_RUNNER" --num-cpus-per-env-runner "$CPUS_PER_RUNNER" \
  --vector threads \
  --iters "$ITERS" --train-batch-size "$BATCH" \
  --checkpoint-every 5 --no-degraded-exit \
  --wandb-mode disabled 2>&1 | grep --line-buffered -v -E "UserWarning|placeholder|libEGL|pci id"
echo "[viewer-learn] exit ${PIPESTATUS[0]}"
kill $MEMLOG 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/[viewer-learn] gpu at exit: /'
