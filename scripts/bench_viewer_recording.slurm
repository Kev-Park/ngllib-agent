#!/bin/bash
#SBATCH --job-name=ngl-rec-bench
#SBATCH --partition=all
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --exclude=spockmk2-22-[01-06]
#SBATCH --time=04:00:00
#SBATCH --output=slurm_outputs/ngl-rec-bench-%j.out

# Recording-cost A/B of Neuroglancer builds (scripts/bench_viewer_recording.py).
# Any GPU type works (arms are compared within one job). The spockmk2-22-* row is
# excluded: 22-01 and 22-06 rendered in SwiftShader (jobs 7783551, 7787902) and
# 22-06 has no NVIDIA vulkan ICD / EGL vendor file (job 7787926). Verified good:
# spockmk2-19 (A100), spockmk2-23-07 (L40S).
# Written for SPOCK (spockmk2 SLURM: partition `all`, L40S/A100 GRES names),
# used while slogin-gpu01 is down; on sarek swap in the preempt/3090 header from
# probe_click_visibility.slurm. Submit from /scratch/kp0374/ngllib-agent; extra
# script flags (load, throttle, rounds) go in BENCH_ARGS, e.g.
#   sbatch --export=ALL,TAG=heavy4x,BENCH_ARGS="--cpu-throttle 4 --visible-segments 20" ...
set -eu
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
BUILDS=${BUILDS:-/scratch/kp0374/ngl_rec_bench}
TRIALS=${TRIALS:-6}
TAG=${TAG:-light}
BENCH_ARGS=${BENCH_ARGS:-}
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "tag=$TAG args=$BENCH_ARGS"
# BENCH_ARGS is intentionally unquoted: it is a list of flags.
UV_CACHE_DIR=/tmp/uvcache_kp0374 TMPDIR=/tmp \
  uv run --no-sync python scripts/bench_viewer_recording.py \
    --arm "base=$BUILDS/dist_base" \
    --arm "rl=$BUILDS/dist_rl" \
    --arm "rl_rec=$BUILDS/dist_rl:record" \
    --trials "$TRIALS" $BENCH_ARGS --out "$BUILDS/bench_${TAG}_${SLURM_JOB_ID}.json"
