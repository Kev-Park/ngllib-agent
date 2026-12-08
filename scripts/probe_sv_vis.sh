#!/bin/bash
# Poller probe for the sv-bank gate+visibility shards (works on sarek and spock:
# both see /scratch). Prints finished shard files, this cluster's queued tasks of
# the given jobs, and a success sentinel.
#   bash scripts/probe_sv_vis.sh <bank dir> <jobid>...
B=$1; shift
echo "FILES $(ls "$B" | grep -c '_gc_[0-9]*\.parquet$')"
echo "QUEUED $(squeue -j "$(IFS=,; echo "$*")" -h -r 2>/dev/null | wc -l)"
echo PROBE_OK
