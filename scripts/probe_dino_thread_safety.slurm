#!/bin/bash
#SBATCH --job-name=dino-threads
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
# Shared DINO encoder under concurrent encodes (scripts/probe_dino_thread_safety.py).
# Submit with explicit -o/-e.
set -u
AGENT=${AGENT:-/scratch/kp0374/wt/ngllib-agent-viewer}
cd /scratch/kp0374/ngllib-agent
export PYTHONUNBUFFERED=1
export PYTHONPATH=$AGENT/src
echo "[dino-threads] $(hostname) agent $(git -C $AGENT log --oneline -1)"
.venv/bin/python "$AGENT/scripts/probe_dino_thread_safety.py" --threads ${THREADS:-4} --iters ${ITERS:-400} 2>&1 \
  | grep -E "^RESULT|Error|Traceback" | cut -c1-1800
