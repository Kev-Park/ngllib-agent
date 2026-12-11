#!/bin/bash
#SBATCH --job-name=viewer-parity
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#
# One production environment, random policy, per-step timing: the viewer
# backend (waiting for complete views, then not waiting) and the simulator.
# Submit with explicit -o/-e.
set -u
AGENT=${AGENT:-/scratch/kp0374/wt/ngllib-agent-viewer}
NGLLIB=${NGLLIB:-/scratch/kp0374/wt/ngllib-proofreading}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
export PYTHONPATH=$AGENT/src:$NGLLIB/src
# No disk cache by default: the task's bank of neurons is far larger than
# any run revisits (42 GB written in an hour for almost no hits).
CONFIG=${CONFIG:-$AGENT/configs/native_zmaxleft_v7.yaml}
echo "[probe] $(hostname) agent $(git -C $AGENT log --oneline -1) | ngllib $(git -C $NGLLIB log --oneline -1)"
OUT=${OUT:-/scratch/kp0374/viewer_cache/parity_$SLURM_JOB_ID}
.venv/bin/python "$AGENT/scripts/probe_backend_parity.py" --config "$CONFIG" --out "$OUT" --states ${STATES:-6} 2>&1 | grep --line-buffered -E "^PARITY|^SUMMARY|Error|Traceback|mesh .* failed|WARNING" | cut -c1-900
echo "[parity] images in $OUT"
