#!/bin/bash
# Error-signal probe for any set of SLURM jobs on this cluster (sarek or spock),
# for local pollers that must notice problems before a whole array finishes:
#   QUEUED     tasks still queued or running
#   RELEASED   tasks released from "user env retrieval failed" holds (transient
#              node-side failure; the jobs get their env from --export)
#   HELD       tasks on any other hold (e.g. "launch failure limit exceeded")
#   BAD        tasks ended FAILED/TIMEOUT/NODE_FAIL/OUT_OF_MEMORY (preemption
#              requeues and is not counted; neither are cancellations)
#   TRACEBACK  logs <log prefix>-<jobid>_*.out containing a Python traceback
#   bash scripts/probe_health.sh <log prefix, e.g. .../slurm_outputs/sv-mesh-train> <jobid>...
P=$1; shift
IDS=$(IFS=,; echo "$*")
echo "QUEUED $(squeue -j "$IDS" -h -r 2>/dev/null | wc -l)"
env_held=$(squeue -j "$IDS" -h -r -o "%i %r" 2>/dev/null | grep "user env retrieval failed" | awk '{print $1}')
[ -n "$env_held" ] && scontrol release $env_held 2>/dev/null
echo "RELEASED $(echo "$env_held" | grep -c .)"
echo "HELD $(squeue -j "$IDS" -h -r -o %r 2>/dev/null | grep -i held | grep -vc "user env retrieval failed")"
echo "BAD $(sacct -j "$IDS" -X -n -o State 2>/dev/null | grep -cE 'FAILED|TIMEOUT|NODE_FAIL|OUT_OF_ME')"
n=0
for j in "$@"; do
  for f in "$P"-"$j"_*.out; do
    [ -f "$f" ] && grep -q Traceback "$f" && n=$((n + 1))
  done
done
echo "TRACEBACK $n"
echo PROBE_OK
