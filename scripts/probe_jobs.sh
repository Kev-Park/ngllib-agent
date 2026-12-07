#!/bin/bash
# Status of SLURM jobs (array-aware) for a local poller. Always ends with
# PROBE_OK, so empty output means the connection failed, never "no news".
#   bash scripts/probe_jobs.sh <jobid> [<jobid> ...]
for j in "$@"; do
  q=$(squeue -h -j "$j" -o "%T" 2>/dev/null | sort | uniq -c | awk '{printf "%s%s=%s", (NR>1?",":""), $2, $1}')
  if [ -n "$q" ]; then
    echo "JOB $j QUEUED $q"
  else
    s=$(sacct -X -n -j "$j" -o State 2>/dev/null | awk '{print $1}' | sort | uniq -c | awk '{printf "%s%s=%s", (NR>1?",":""), $2, $1}')
    echo "JOB $j FINISHED ${s:-unknown}"
  fi
done
echo PROBE_OK
