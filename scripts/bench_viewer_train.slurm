#!/bin/bash
#SBATCH --job-name=viewer-train
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3090:5
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=01:30:00
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#
# Real RLlib PPO for a short window on one node, on the proofreading VIEWER
# engine (env.backend=viewer: what a proofreader sees) or, for the baseline,
# the simulator -- same production config, same topology, so the per-iteration
# sps differ by the backend alone. The viewer returns frames as they load
# (env.viewer_wait=false, the simulator's 2D-pane semantics) unless EXTRA
# says otherwise, e.g. EXTRA="--set env.viewer_wait=true --set env.viewer_step_timeout=0.1". A throughput test, not an experiment: no
# wandb, no checkpoints worth keeping. Submit with explicit -o/-e, e.g.
#   sbatch -o slurm_outputs/viewer-train-%j.out -e slurm_outputs/viewer-train-%j.out \
#     --export=ALL,BACKEND=viewer scripts/bench_viewer_train.slurm
# The agent code comes from this branch's worktree and ngllib from the
# proofreading worktree, on PYTHONPATH ahead of the venv's editable installs.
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
ITERS=${ITERS:-12}
RUN=${RUN:-viewer-train-$BACKEND-${SLURM_JOB_ID}}
CKPT=/tmp/viewer_train_ckpt_${SLURM_JOB_ID}

# Simulator per-process caches (as bench_single_node_sps.slurm); the viewer ignores them.
export NGL_NATIVE_FETCH_WORKERS="${NGL_NATIVE_FETCH_WORKERS:-2}"
export NGL_NATIVE_MESH_LRU_MB="${NGL_NATIVE_MESH_LRU_MB:-128}"
export NGL_NATIVE_CHUNK_LRU_MB="${NGL_NATIVE_CHUNK_LRU_MB:-256}"
export NGL_NATIVE_VAO_LRU_MB="${NGL_NATIVE_VAO_LRU_MB:-256}"
if [ "$BACKEND" = viewer ]; then
  # The mesh budget only sets the number of mesh SLOTS (32 MB nominal each;
  # the viewer's meshes are the coarse level, a few MB). This task keeps up
  # to ~20 segments selected: at 256 MB (8 slots) they evicted each other
  # and were reloading in 52-67% of frames; at 64 MB (2 slots) in ~90%.
  export NGL_NATIVE_VAO_LRU_MB="${VIEWER_VAO_LRU_MB:-1024}"
fi
# The viewer's disk cache is OFF unless NGL_APP_CACHE_DIR is exported: this
# task's bank of neurons is far larger than a run revisits (42 GB written in
# an hour for almost no hits). It pays where episodes return to a small set
# of places.

echo "[viewer-train] node=$(hostname) backend=$BACKEND config=$CONFIG runners=$RUNNERS envs=$ENVS batch=$BATCH iters=$ITERS"
echo "[viewer-train] agent $(git -C $AGENT log --oneline -1) | ngllib $(git -C $NGLLIB log --oneline -1)"

.venv/bin/python -m ngllib_agent.train \
  --config "$CONFIG" --set env.backend=$BACKEND ${EXTRA:---set env.viewer_wait=false --set env.viewer_prefetch_edits=false} \
  --run-name "$RUN" --checkpoint-dir "$CKPT" \
  --no-spawn-curriculum --learner-gpu --learner-gpu-index ${LEARNER_GPU_INDEX:-4} \
  --num-env-runners "$RUNNERS" --num-envs-per-env-runner "$ENVS" \
  --num-gpus-per-env-runner "$GPU_PER_RUNNER" --num-cpus-per-env-runner "$CPUS_PER_RUNNER" \
  --vector threads \
  --iters "$ITERS" --train-batch-size "$BATCH" \
  --checkpoint-every 999999 --no-degraded-exit \
  --wandb-mode disabled 2>&1 | grep --line-buffered -v -E "UserWarning|placeholder|libEGL|pci id"
echo "[viewer-train] exit ${PIPESTATUS[0]}"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/[viewer-train] gpu at exit: /'
rm -rf "$CKPT"
