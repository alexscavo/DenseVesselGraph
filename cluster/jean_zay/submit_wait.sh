#!/usr/bin/env bash
# Submit one Slurm job and wait for it as an EVENT (sbatch --wait), with protection against jobs that never get
# scheduled (2 Dec 2026, user: check whether jobs are stuck on Resources):
#   - every submission carries --deadline=now+<budget minutes>: when the job can no longer start and finish before it,
#     Slurm cancels it (state DEADLINE), which ends the wait like any other job end (users cannot add a deadline to a
#     job already queued, so it must be set here);
#   - a CPU job may run on either CPU partition (prepost or cpu_p1), whichever frees up first;
#   - on FAILED / DEADLINE / TIMEOUT / NODE_FAIL / CANCELLED / OUT_OF_MEMORY the job is resubmitted once;
#   - prints the job id, state and elapsed time; exit 0 only when COMPLETED.
# usage: bash cluster/jean_zay/submit_wait.sh <name> <budget minutes> <cpu|gpu> <sbatch args...>
set -uo pipefail
name=$1; budget=$2; kind=$3; shift 3
L=${LOGDIR:-experiments/parse_dvg_20261123/logs}
extra=()
[ "$kind" = cpu ] && extra=(--partition=prepost,cpu_p1)
for attempt in 1 2; do
    id=$(sbatch --wait --parsable --job-name="$name" --deadline="now+${budget}minutes" "${extra[@]}" \
         --output="$L/%x-%j.out" --error="$L/%x-%j.err" "$@") || true
    id=${id%%;*}
    state=$(sacct -X -n -j "$id" -o State | head -1 | tr -d ' ')
    echo "$(date -Is) $name attempt $attempt: job $id $state ($(sacct -X -n -j "$id" -o Elapsed | head -1 | tr -d ' '))"
    [ "$state" = COMPLETED ] && { echo "$id" > "$L/.last-$name"; exit 0; }
    [ "$state" = DEADLINE ] && echo "$name: never scheduled before its deadline (queue full); resubmitting"
    grep -v -E "_virtualenv|ModuleNotFound|Error processing|TripleDES|algorithms|Blowfish|torchvision|warn\(|^\s*$|Loading|requirement|gcc|sox|huggingface" \
        "$L/$name-$id.err" 2>/dev/null | tail -n 8
done
echo "$name: FAILED twice"
exit 1
