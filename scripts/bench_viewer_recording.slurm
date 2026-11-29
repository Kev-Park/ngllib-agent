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
#SBATCH --exclude=spockmk2-22-01
#SBATCH --time=02:00:00
#SBATCH --output=slurm_outputs/ngl-rec-bench-%j.out

# Recording-cost A/B of Neuroglancer builds (scripts/bench_viewer_recording.py).
# Any GPU type works (arms are compared within one job); spockmk2-22-01 rendered
# in SwiftShader (job 7783551), so it is excluded.
# Written for SPOCK (spockmk2 SLURM: partition `all`, L40S/A100 GRES names),
# used while slogin-gpu01 is down; on sarek swap in the preempt/3090 header from
# probe_click_visibility.slurm. Builds come from a pinned fork commit each; see
# the script docstring. Submit from /scratch/kp0374/ngllib-agent.
set -eu
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
BUILDS=${BUILDS:-/scratch/kp0374/ngl_rec_bench}
TRIALS=${TRIALS:-6}
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
UV_CACHE_DIR=/tmp/uvcache_kp0374 TMPDIR=/tmp \
  uv run --no-sync python scripts/bench_viewer_recording.py \
    --arm "base=$BUILDS/dist_base" \
    --arm "rl=$BUILDS/dist_rl" \
    --arm "rl_rec=$BUILDS/dist_rl:record" \
    --trials "$TRIALS" --out "$BUILDS/bench_${SLURM_JOB_ID}.json"
