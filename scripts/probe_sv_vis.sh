#!/bin/bash
# Poller probe for the sv-bank gate+visibility shards (works on sarek and spock:
# both see /scratch). Prints finished shard files, this cluster's queued tasks of
# the given jobs, error signals, and a success sentinel:
#   HELD       tasks on hold (e.g. "user env retrieval failed requeued held")
#   BAD        tasks ended FAILED/TIMEOUT/NODE_FAIL/OUT_OF_MEMORY (preemption
#              requeues and is not counted; neither are cancellations)
#   TRACEBACK  shard logs of these jobs containing a Python traceback
#   bash scripts/probe_sv_vis.sh <bank dir> <jobid>...
B=$1; shift
IDS=$(IFS=,; echo "$*")
L=/scratch/kp0374/ngllib-agent/slurm_outputs
echo "FILES $(ls "$B" | grep -c '_gc_[0-9]*\.parquet$')"
echo "QUEUED $(squeue -j "$IDS" -h -r 2>/dev/null | wc -l)"
# "user env retrieval failed requeued held" is a transient node-side failure to
# load the login environment (the jobs get theirs from --export): release it.
env_held=$(squeue -j "$IDS" -h -r -o "%i %r" 2>/dev/null | grep "user env retrieval failed" | awk '{print $1}')
[ -n "$env_held" ] && scontrol release $env_held 2>/dev/null
echo "RELEASED $(echo "$env_held" | grep -c .)"
echo "HELD $(squeue -j "$IDS" -h -r -o %r 2>/dev/null | grep -i held | grep -vc "user env retrieval failed")"
echo "BAD $(sacct -j "$IDS" -X -n -o State 2>/dev/null | grep -cE 'FAILED|TIMEOUT|NODE_FAIL|OUT_OF_ME')"
n=0
for j in "$@"; do
  for f in "$L"/flip-vis-"$j"_*.out; do
    [ -f "$f" ] && grep -q Traceback "$f" && n=$((n + 1))
  done
done
echo "TRACEBACK $n"
echo PROBE_OK
