#!/bin/bash
#SBATCH --job-name=flip-search-fidelity
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --gres=gpu:3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/flip-search-fidelity-%j.out

# Simulator-vs-Chrome fidelity on the search-env branch, at the search runs'
# runtime settings (1 fetch worker, 2 GPU mesh slots, 96 MB chunk LRU) and at the
# previous ones (2 / 4 / 256) for a direct A/B. Same gates and same recorded
# Chrome ground truth as native/r_refactor_gates.slurm + r_action_dynamics.slurm
# (baselines 2026-09: 2D parity 0.9585, 3D block_ssim 0.8473 / mesh IoU 0.554;
# per-verb response steps in native_spike/slurm-actdyn-883758.out):
#   pixel parity   probe_visual_audit, probe_pane3d_parity on pairs_v1
#   stepping       probe_action_dynamics (native) replayed against the Chrome
#                  capture act_browser_883747.jsonl (8 states x 8 verbs)
set -u
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
OUT=/scratch/kp0374/native_spike
cd "$WT"
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src:$WT/src RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export NGL_MASK_UI=1 NGL_NATIVE_MESH_LRU_MB=128 NGL_NATIVE_MESH_PREFETCH=4
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
rc=0
arm() {   # $1 label, $2 fetch workers, $3 VAO MB, $4 chunk LRU MB
  export NGL_NATIVE_FETCH_WORKERS=$2 NGL_NATIVE_VAO_LRU_MB=$3 NGL_NATIVE_CHUNK_LRU_MB=$4
  echo "################ ARM $1: fetch_workers=$2 vao_mb=$3 chunk_lru_mb=$4 ################"
  echo "######## [$1] 2D pixel parity vs ceiling ########"
  $PY native/probe_visual_audit.py --pairs-dir "$OUT/pairs_v1" --limit 12 2>&1 | grep -vE "INFO|Warning|warn" || rc=1
  echo "######## [$1] 3D pane parity ########"
  $PY native/probe_pane3d_parity.py --pairs-dir "$OUT/pairs_v1" --limit 12 2>&1 | grep -vE "INFO|Warning|warn" || rc=1
  echo "######## [$1] per-verb stepping vs recorded Chrome ########"
  $PY native/probe_action_dynamics.py --mode native --config configs/native_select.yaml \
    --browser-jsonl "$OUT/act_browser_883747.jsonl" --steps 40 --obs dino --sequence 0 2>&1 \
    | grep -vE "INFO|Warning|warn" | tail -14 || rc=1
}
arm FINAL 1 64 96
arm PREVIOUS 2 128 256
echo "FIDELITY_DONE rc=$rc"
