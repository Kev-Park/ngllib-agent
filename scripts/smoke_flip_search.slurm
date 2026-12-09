#!/bin/bash
#SBATCH --job-name=flip-search-smoke
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/flip-search-smoke-%j.out

# Error-search task SMOKE (not training): agent tests, env sanity + oracle, and
# 2 tiny PPO iterations. Runs the search-env worktrees of BOTH repos ahead of
# the production venv's editable main installs. Uses the EVAL phase tables
# (their gate is done); the train config is otherwise unchanged.
# PHASE=train: the config's own train-phase tables (no overrides).
# ORACLE_N / SPAWN_N: scale the oracle (target points) and spawn checks.
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
B=/scratch/kp0374/search_bank_v630_exact/local_bank
cd "$WT"
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src:$WT/src
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
SETS="--set search.phase=eval --set search.gate=$B/final_eval.parquet --set env.flip.table=$B/eval_gated.npz --set env.flip.mesh_dir=$B/meshes_eval_gated"
if [ "${PHASE:-eval}" = train ]; then SETS=""; fi
# SV=1: the whole-history supervoxel bank (supervoxel-keyed rules; in_eval = accepted set, no gate file)
if [ "${SV:-0}" = 1 ]; then
  B=/scratch/kp0374/search_bank_sv/full
  SETS="--set search.phase=eval --set search.gate=null --set search.sites=$B/sv_sites.parquet \
--set env.flip.seg_url=null --set env.flip.sv_url=precomputed://gs://seunglab2/drosophila_v0/ws_190410_FAFB_v02_ws_size_threshold_200 \
--set env.flip.table=$B/eval_gated.npz --set env.flip.mesh_dir=$B/meshes_eval_gated"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
echo "=== [1/3] agent tests ==="
$PY -m pytest -q -p no:cacheprovider tests/test_search.py tests/test_action_wrapper.py 2>&1 | tail -5
echo "=== [2/3] env sanity + oracle ==="
$PY scripts/sanity_flip_search.py --config configs/native_flip_search.yaml $SETS --steps 30 --oracle-n "${ORACLE_N:-1}" --spawn-n "${SPAWN_N:-0}"
# ENV_ONLY=1: environment checks only (no PPO)
if [ "${ENV_ONLY:-0}" = 1 ]; then echo "SMOKE_DONE (env only)"; exit 0; fi
echo "=== [3/3] PPO 2 iterations (tiny batch) ==="
$PY -m ngllib_agent.train --config configs/native_flip_search.yaml $SETS --run-name flip-search-smoke \
  --iters 2 --num-env-runners 1 --num-envs-per-env-runner 2 --num-gpus-per-env-runner 0.5 \
  --train-batch-size 256 2>&1 | grep -vE "WARNING|Warning" | tail -40
echo "SMOKE_DONE"
