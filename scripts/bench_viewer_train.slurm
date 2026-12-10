#!/bin/bash
#SBATCH --job-name=viewer-train
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=300G
#SBATCH --time=01:30:00
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#
# Real RLlib PPO for a short window on one node, on the proofreading VIEWER
# engine (env.backend=viewer: what a proofreader sees) or, for the baseline,
# the simulator -- same production config, same topology, so the per-iteration
# sps differ by the backend alone. A throughput test, not an experiment: no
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
GPU_PER_RUNNER=${GPU_PER_RUNNER:-0.1}
CPUS_PER_RUNNER=${CPUS_PER_RUNNER:-4}
ITERS=${ITERS:-12}
RUN=${RUN:-viewer-train-$BACKEND-${SLURM_JOB_ID}}
CKPT=/tmp/viewer_train_ckpt_${SLURM_JOB_ID}

# Simulator per-process caches (as bench_single_node_sps.slurm); the viewer ignores them.
export NGL_NATIVE_FETCH_WORKERS="${NGL_NATIVE_FETCH_WORKERS:-2}"
export NGL_NATIVE_MESH_LRU_MB="${NGL_NATIVE_MESH_LRU_MB:-128}"
export NGL_NATIVE_CHUNK_LRU_MB="${NGL_NATIVE_CHUNK_LRU_MB:-256}"
export NGL_NATIVE_VAO_LRU_MB="${NGL_NATIVE_VAO_LRU_MB:-256}"
# The viewer's disk cache: places seen before cost no request. Kept between
# jobs (that is its point); remove the directory to start cold.
export NGL_APP_CACHE_DIR="${NGL_APP_CACHE_DIR:-/scratch/kp0374/viewer_cache/train}"
mkdir -p "$NGL_APP_CACHE_DIR"

echo "[viewer-train] node=$(hostname) backend=$BACKEND config=$CONFIG runners=$RUNNERS envs=$ENVS batch=$BATCH iters=$ITERS"
echo "[viewer-train] agent $(git -C $AGENT log --oneline -1) | ngllib $(git -C $NGLLIB log --oneline -1)"
echo "[viewer-train] cache before: $(du -sh $NGL_APP_CACHE_DIR | cut -f1)"

.venv/bin/python -m ngllib_agent.train \
  --config "$CONFIG" --set env.backend=$BACKEND ${EXTRA:-} \
  --run-name "$RUN" --checkpoint-dir "$CKPT" \
  --no-spawn-curriculum --learner-gpu \
  --num-env-runners "$RUNNERS" --num-envs-per-env-runner "$ENVS" \
  --num-gpus-per-env-runner "$GPU_PER_RUNNER" --num-cpus-per-env-runner "$CPUS_PER_RUNNER" \
  --vector threads \
  --iters "$ITERS" --train-batch-size "$BATCH" \
  --checkpoint-every 999999 --no-degraded-exit \
  --wandb-mode disabled 2>&1 | grep -v -E "UserWarning|placeholder|libEGL|pci id"
echo "[viewer-train] exit ${PIPESTATUS[0]}; cache after: $(du -sh $NGL_APP_CACHE_DIR | cut -f1)"
rm -rf "$CKPT"
