#!/bin/bash
#SBATCH --job-name=flip-search-eval
#SBATCH --partition=preempt
#SBATCH --account=pni
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:3090:1
#SBATCH --exclude=sarekl15-3,sarekl15-6,sarekl16-4,sarekl15-8,sarekl16-2,sarekl15-5
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/kp0374/wt/ngllib-agent-search-env/slurm_outputs/flip-search-eval-%j.out

# Search-task eval on the EVAL-phase world (scripts/eval_flip_search.py).
#   sbatch scripts/eval_flip_search.slurm                 -> random-policy smoke
#   sbatch --export=ALL,TAG=v1,N=400,NPROBE=100,STEPS=600,POLICY="--state-pkl <ckpt.pkl>" ...
#   VLM: --export=ALL,TAG=v1,STEPS=100,NAME=opus55,POLICY="--vlm claude-opus-5-5 --vlm-log <out>.jsonl"
#   NOTE: sbatch --export splits on commas -- nothing inside POLICY may contain one (use + in --only).
# NPROBE > 0 needs local_bank/gate_train.parquet. Starts are frozen per TAG:
# generated once, reused by every later run with the same TAG.
set -eu
WT=/scratch/kp0374/wt/ngllib-agent-search-env
NG=/scratch/kp0374/wt/ngllib-search-env
B=/scratch/kp0374/search_bank_v630_exact/local_bank
OUT=/scratch/kp0374/search_bank_v630_exact/search_eval
TAG=${TAG:-smoke}; N=${N:-20}; NPROBE=${NPROBE:-0}; STEPS=${STEPS:-100}; POLICY=${POLICY:---random}
NAME=${NAME:-$(echo "$POLICY" | md5sum | cut -c1-8)}
mkdir -p "$OUT"
cd "$WT"
export PYTHONUNBUFFERED=1 PYTHONPATH=$NG/src:$WT/src
PY=/scratch/kp0374/ngllib-agent/.venv/bin/python
# VLM evals (POLICY="--vlm <model>"): the API key comes from a user-only file on
# the cluster (chmod 600), never from the repo or the job script; the SDK is an
# optional tool outside the training venv.
KEYF=$HOME/.config/anthropic/key.env
if [ -f "$KEYF" ]; then . "$KEYF"; fi
if [ -d /scratch/kp0374/tools/anthropic ]; then export PYTHONPATH=$PYTHONPATH:/scratch/kp0374/tools/anthropic; fi
GT=""
[ "$NPROBE" -gt 0 ] && GT="--gate-train $B/gate_train.parquet"
S=$OUT/starts_$TAG.json
# UNIFORM_FRAC: share of starts at a random point on a random neuron (no error-anchored
# spawn); 1.0 = no initialization help at all. Only used when the TAG's starts are first made.
[ -f "$S" ] || $PY scripts/eval_flip_search.py starts --n "$N" --n-probe "$NPROBE" $GT   --uniform-frac "${UNIFORM_FRAC:-0.3}" --out "$S"
R=$OUT/result_${TAG}_${NAME}.json
$PY scripts/eval_flip_search.py run --starts "$S" $POLICY --max-steps "$STEPS" --output "$R" 2>&1 \
  | grep -vE "WARNING|Warning"
$PY scripts/eval_flip_search.py report --result "$R" $GT --budgets "$((STEPS/4)),$((STEPS/2)),$STEPS" \
  --out "${R%.json}.csv"
echo "EVAL_DONE $R"
