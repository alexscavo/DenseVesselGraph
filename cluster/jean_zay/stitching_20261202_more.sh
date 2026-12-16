#!/usr/bin/env bash
# Further selection runs of 2 Dec 2026 (kept apart from stitching_20261202_steps.sh, whose watchers were running when
# these were added: bash reads a script while it runs, so that file is never edited under a running watcher).
# usage: bash cluster/jean_zay/stitching_20261202_more.sh select <arm> [--vs JSON]   (waits for the job's end: an event)
set -eo pipefail
cd "$(dirname "$0")/../.."
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
ROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges
TROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges-train24
D1=$ST/direction1_20261202
L=experiments/parse_dvg_20261123/logs
case "$1" in
select)
    arm=$2; shift 2; name=select-$arm
    case "$arm" in
        baseline) src=(--train "$TROWS" --val "$ROWS") ;;
        d1|d1_traced) src=(--train "$D1/train" --train-rows "$TROWS" --val "$D1/val") ;;
        cl_*) src=(--train "$TROWS" --val "$ROWS" --maps-train "$D1/train" --maps-val "$D1/val") ;;
    esac
    id=$(sbatch --wait --parsable --partition=prepost --job-name=$name --time=${SEL_TIME:-01:30:00} --cpus-per-task=40 \
         --output="$L/%x-%j.out" --error="$L/%x-%j.err" cluster/jean_zay/stitch_select_cpu.slurm --arm "$arm" "${src[@]}" \
         --ref-rows "$ROWS" "$@" --out experiments/parse_dvg_20261123/select_${arm}_20261202.json) || true
    id=${id%%;*}
    sacct -X -j "$id" -o JobID,JobName%18,State,Elapsed -P
    grep -v -E "^TRAIN|^VAL" "$L/$name-$id.out" | tail -n 12 || true
    state=$(sacct -X -n -j "$id" -o State | head -1 | tr -d ' ')
    [ "$state" = COMPLETED ] && echo "STEP DONE: select $arm (job $id)" || { echo "STEP FAILED: select $arm (job $id: $state)"; exit 1; } ;;
*) echo "unknown step: $1"; exit 2 ;;
esac
