#!/bin/bash
#SBATCH --job-name=viewer-probe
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
run() {
  echo "== probe $*"
  .venv/bin/python "$AGENT/scripts/probe_viewer_env.py" --config "$CONFIG" "$@" 2>&1 \
    | grep --line-buffered -E "^RESULT|^RSS|view incomplete|Error|Traceback|failed" | cut -c1-2600
}
if [ -n "${RSS:-}" ]; then            # what grows over as many steps as one env takes in an hour of training
  # VS bisects what holds memory: the viewer without the section in 3D, without meshes, without both.
  case "${VS:-}" in
    noslices) VSJ='{"showSlices": false}' ;;
    nomeshes) VSJ='{"segmentation": {"meshes": false}}' ;;
    neither)  VSJ='{"showSlices": false, "segmentation": {"meshes": false}}' ;;
    *)        VSJ='{}' ;;
  esac
  echo "== probe (unfiltered) --backend ${BACKEND:-viewer} --steps ${STEPS:-15000}"
  .venv/bin/python "$AGENT/scripts/probe_viewer_env.py" --config "$CONFIG" --backend ${BACKEND:-viewer}     --steps ${STEPS:-15000} --no-wait --rss-every 1500 --stacks-every 240 --no-prefetch-edits --viewer-settings "$VSJ" ${PROBE_EXTRA:-} 2>&1     | grep --line-buffered -v -E "UserWarning|warnings.warn|zmaxleft-ep" | cut -c1-400
  exit 0
fi
if [ -n "${CADENCE:-}" ]; then        # both backends at one env's real training interval: how often is a frame still loading?
  run --backend viewer --steps ${STEPS:-600} --no-wait --min-step-s $CADENCE
  run --backend simulator --steps ${STEPS:-600} --min-step-s $CADENCE
  exit 0
fi
if [ -n "${FULL_WAIT:-}" ]; then      # how long a complete view takes, by action and by kind of data
  run --backend viewer --steps ${STEPS:-200}
  exit 0
fi
run --backend viewer --steps ${STEPS:-1200} --no-wait
run --backend viewer --steps ${STEPS:-1200} --step-timeout 0.05
run --backend viewer --steps ${STEPS:-1200} --step-timeout 0.2
run --backend simulator --steps ${STEPS:-1200}
