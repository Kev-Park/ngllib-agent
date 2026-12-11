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
#SBATCH --open-mode=append
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/flip-search-infra-%j.out

# Error-search INFRA test at the production topology (NOT a training run, no
# policy-performance goal): 24 runners x 2 envs packed 8 per GPU on GPUs 0-2,
# the learner alone on GPU 3 (sharing GPU 0 with 6 runners OOM'd, job 1113233),
# MPS, CUDA graphs, batch 16000, on the TRAIN-phase
# v630-exact bank, a few iterations, with a checkpoint + --resume round trip.
# A 60 s host/GPU memory log runs alongside. Copied from
# native/r_train_zmaxleft_v6.slurm; runs the search-env worktrees of BOTH repos
# ahead of the production venv's editable main installs.
#   sbatch scripts/infra_flip_search.slurm [iters]
#   soak + profile: PROFILE=1 sbatch scripts/infra_flip_search.slurm 40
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
export RAY_NUM_CPUS=${SLURM_CPUS_PER_TASK:-44}
# layout knobs (defaults = the 4-GPU job as submitted; override with the gres):
#   5 GPUs, 6 runners/GPU + learner card:  --gres=gpu:3090:5 with GPU_FRAC=0.166 LEARNER_IDX=4
#   half scale on a 2-GPU node:            RUNNERS=12 GPU_FRAC=0.166 LEARNER_IDX=1 BATCH=8000
RUNNERS=${RUNNERS:-24}
GPU_FRAC=${GPU_FRAC:-0.125}
LEARNER_IDX=${LEARNER_IDX:-3}
BATCH=${BATCH:-16000}
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
# 1 fetch worker per runner: each holds its own chunk caches (~3.5 GB with the
# flip's second segmentation). Half-scale soaks 7943240 (2) vs 7943615 (1):
# 200 -> 144 GB at the same step count, and sps went UP (~205 -> ~240).
export NGL_NATIVE_FETCH_WORKERS=${FETCH_WORKERS:-1}
export NGL_NATIVE_MESH_LRU_MB=128
# 96, not the zmax-left 256: the flip reads a second segmentation, so every fetch
# worker holds twice the label handles. Half-scale 1 h soaks on spock (7938323 vs
# 7938918): 229 -> 188 GB at the same step count, sps unchanged (236 vs 232).
export NGL_NATIVE_CHUNK_LRU_MB=${CHUNK_LRU_MB:-96}
# 64 = 2 GPU mesh slots per env (budget / 32 MB). A slot grows to the largest mesh
# it ever held, and the search task shows many big neurons: at 4 slots a 6-runner
# card reached 28 GB and rising, at 2 it levelled at ~20 GB with the same sps
# (spock soaks 7940517 vs 7943240).
export NGL_NATIVE_VAO_LRU_MB=${VAO_LRU_MB:-64}
export NGL_NATIVE_MESH_PREFETCH=${MESH_PREFETCH:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# MEMSTAT=<seconds>: per-runner memory breakdown lines (ngllib_agent/memlog.py)
# (Ray folds worker lines that differ only in numbers: dedup off so every runner shows)
[ -n "${MEMSTAT:-}" ] && export NGL_MEM_LOG_S=$MEMSTAT RAY_DEDUP_LOGS=0
export NGL_DINO_CAPTURE_LOCK=/tmp/ngl_dino_cudagraph-${SLURM_JOB_ID}.lock
export CURRICULUM_PROGRESS_FILE="$CKPT/meta.json"
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-${SLURM_JOB_ID}
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d && echo "[mps] daemon up" || echo "[mps] daemon FAILED (continuing without)"
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# job-level memory (the node is co-tenanted, so `free` alone misleads): this
# user's summed RSS, split runners / other, plus the job cgroup when readable
CG=$(ls -d /sys/fs/cgroup/memory/slurm/uid_$(id -u)/job_${SLURM_JOB_ID} /sys/fs/cgroup/system.slice/slurmstepd.scope/job_${SLURM_JOB_ID} 2>/dev/null | head -1)
if [ -z "$CG" ]; then   # cgroup v2 elsewhere (spock): this shell's own cgroup, minus the step
  P=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup); CG=/sys/fs/cgroup${P%%/step_*}
fi
echo "cgroup: $CG"
( while true; do
    cg=$(cat "$CG/memory.usage_in_bytes" "$CG/memory.current" 2>/dev/null | head -1)
    echo "MEM $(date +%T) host_used_gb=$(free -g | awk '/Mem:/{print $3}') cgroup_gb=$(( ${cg:-0} >> 30 )) $(ps -u "$USER" -o rss=,args= | awk '{k=($0 ~ /ray::/)?"runner":"other"; r[k]+=$1; n[k]++} END{printf "runner_rss_gb=%d(n=%d) other_rss_gb=%d(n=%d)", r["runner"]/1048576, n["runner"], r["other"]/1048576, n["other"]}') gpu_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd/)"
    # per-process GPU memory (MiB), every 5th minute: which processes grow
    n=$(( ${n:-0} + 1 ))
    [ $(( n % 5 )) = 0 ] && echo "GPUPROC $(date +%T) $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | awk '{a[NR]=$1; s+=$1} END{if(NR) printf "n=%d min=%d med=%d max=%d sum=%d", NR, a[1], a[int((NR+1)/2)], a[NR], s; else printf "n=0"}')"
    sleep 60
  done ) &
MEMLOG=$!

# PROFILE=1: py-spy samples of one env runner (all threads, then GIL holders
# only), one of its fetch workers and the driver/learner, 12 and 45 min in.
# py-spy is a standalone tool outside the venv (/scratch/kp0374/tools/pyspy).
PROF=""
if [ "${PROFILE:-0}" = 1 ]; then
  SPY=/scratch/kp0374/tools/pyspy/bin/py-spy
  ( for at in 720 2700; do
      sleep $(( at - SECONDS > 0 ? at - SECONDS : 1 ))
      R=$(pgrep -u "$USER" -f "ray::.*EnvRunner" | head -1); F=$(pgrep -P "$R" | head -1)
      D=$(pgrep -u "$USER" -f "ngllib_agent.train" | head -1)
      echo "PROFILE t=${at}s runner=$R fetch=$F driver=$D"
      $SPY record -d 40 -r 50 -f raw -o "$CKPT/spy_runner_$at.txt" --pid "$R" >/dev/null 2>&1 || echo "PROFILE runner failed"
      $SPY record -d 40 -r 50 -f raw --gil -o "$CKPT/spy_runner_gil_$at.txt" --pid "$R" >/dev/null 2>&1 || true
      [ -n "$F" ] && { $SPY record -d 30 -r 50 -f raw -o "$CKPT/spy_fetch_$at.txt" --pid "$F" >/dev/null 2>&1 || true; }
      $SPY record -d 150 -r 20 -f raw -o "$CKPT/spy_driver_$at.txt" --pid "$D" >/dev/null 2>&1 || true
      echo "PROFILE t=${at}s done"
    done ) &
  PROF=$!
fi

# KILL_AT=<seconds>: kill -9 one env runner then (runner-loss drill: the iteration
# that loses it must stay ONE sampling round -- steps ~ (N-1)/N of the batch, not 2x)
if [ -n "${KILL_AT:-}" ]; then
  ( sleep "$KILL_AT"; R=$(pgrep -u "$USER" -f "ray::.*EnvRunner" | tail -1)
    echo "DRILL killing env runner pid=$R at ${KILL_AT}s"; kill -9 "$R" ) &
fi

train() {   # $1 = iterations (absolute, --resume continues from the checkpoint)
  $PY -m ngllib_agent.train --config configs/native_flip_search.yaml \
    --run-name "$RUN" --num-env-runners "$RUNNERS" --num-envs-per-env-runner 2 \
    --num-gpus-per-env-runner "$GPU_FRAC" --vector threads --sample-timeout-s 600 \
    --iters "$1" --train-batch-size "$BATCH" \
    --checkpoint-dir "$CKPT" --checkpoint-every 2 \
    --wandb-mode disabled --learner-gpu --learner-gpu-idx "$LEARNER_IDX" --runner-loss-slack "${SLACK:-2}" --resume ${EXTRA_SETS:-}
}
echo "=== [1/2] fresh: $ITERS iterations ==="
train "$ITERS"
echo "=== [2/2] resume round trip: +2 iterations ==="
train $((ITERS + 2))
ls "$CKPT"; cat "$CKPT/meta.json" 2>/dev/null; echo
kill $MEMLOG $PROF 2>/dev/null || true   # PROF empty when not profiling (a 0 here killed the job's own group)
echo quit | nvidia-cuda-mps-control || true
echo "INFRA_DONE"
