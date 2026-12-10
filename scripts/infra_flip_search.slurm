#!/bin/bash
#SBATCH --job-name=flip-search-infra
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:3090:4
#SBATCH --cpus-per-task=44
#SBATCH --mem=360G
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/flip-search-infra-%j.out

# Error-search INFRA test at the production topology (NOT a training run, no
# policy-performance goal): the zmax-left v6 layout (24 runners x 2 envs over
# 4 GPUs, MPS, CUDA graphs, GPU learner, batch 16000) on the TRAIN-phase
# v630-exact bank, a few iterations, with a checkpoint + --resume round trip.
# A 60 s host/GPU memory log runs alongside. Copied from
# native/r_train_zmaxleft_v6.slurm; runs the search-env worktrees of BOTH repos
# ahead of the production venv's editable main installs.
#   sbatch scripts/infra_flip_search.slurm [iters]
#   no-flip control (bank overhead A/B): --export=ALL,EXTRA_SETS="--set env.flip=null"
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
cd "$WT"
ITERS=${1:-8}
RUN=flip-search-infra-${SLURM_JOB_ID}
CKPT=/scratch/kp0374/checkpoints/${RUN}
mkdir -p "$CKPT"
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python

export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src:$WT/src
export RAY_NUM_CPUS=44
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export NGL_NATIVE_FETCH_WORKERS=2
export NGL_NATIVE_MESH_LRU_MB=128
export NGL_NATIVE_CHUNK_LRU_MB=256
export NGL_NATIVE_VAO_LRU_MB=128
export NGL_NATIVE_MESH_PREFETCH=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NGL_DINO_CAPTURE_LOCK=/tmp/ngl_dino_cudagraph-${SLURM_JOB_ID}.lock
export CURRICULUM_PROGRESS_FILE="$CKPT/meta.json"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-${SLURM_JOB_ID}
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && echo "[mps] daemon up" || echo "[mps] daemon FAILED (continuing without)"
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

( while true; do
    echo "MEM $(date +%T) host_used_gb=$(free -g | awk '/Mem:/{print $3}') gpu_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/)"
    sleep 60
  done ) &
MEMLOG=$!

train() {   # $1 = iterations (absolute, --resume continues from the checkpoint)
  $PY -m ngllib_agent.train --config configs/native_flip_search.yaml \
    --run-name "$RUN" --num-env-runners 24 --num-envs-per-env-runner 2 \
    --num-gpus-per-env-runner 0.166 --vector threads --sample-timeout-s 600 \
    --iters "$1" --train-batch-size 16000 \
    --checkpoint-dir "$CKPT" --checkpoint-every 2 \
    --wandb-mode disabled --learner-gpu --resume ${EXTRA_SETS:-}
}
echo "=== [1/2] fresh: $ITERS iterations ==="
train "$ITERS"
echo "=== [2/2] resume round trip: +2 iterations ==="
train $((ITERS + 2))
ls "$CKPT"; cat "$CKPT/meta.json" 2>/dev/null; echo
kill $MEMLOG || true
echo quit | nvidia-cuda-mps-control || true
echo "INFRA_DONE"
