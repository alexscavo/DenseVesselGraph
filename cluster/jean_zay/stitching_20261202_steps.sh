#!/usr/bin/env bash
# New stitching work of 2 Dec 2026 (docs/research/parse_dvg_20261128.md, "New stitching approaches"): the re-chosen
# baseline (current spline stitcher, node / edge thresholds chosen on the 24 training volumes), Direction 1 (whole-volume
# decoding of the averaged patch outputs, frozen model parts) and the centreline-guided stitcher. The patch model is
# frozen: every job only loads the saved checkpoint. Validation volumes only measure; every threshold is chosen on the
# 24 training volumes (FIT + HOLD below).
# Each step waits for its Slurm job to END (sbatch --wait: an event, no polling) and prints the outcome, so it can be
# launched as one background command: bash cluster/jean_zay/stitching_20261202_steps.sh <step> [args]
# Steps:
#   rows_train <t>   GPU  adopted-decoding rows of the 24 training volumes at node threshold t (overlap grid)
#   rows_val         GPU  adopted-decoding rows of the 8 validation volumes at node thresholds 0.10 0.20 0.25
#                         (0.15 and 0.30 exist)
#   d1_smoke         GPU  Direction 1 on 1 validation volume
#   d1 <split> <first> <n>  GPU  Direction 1 on validation (8) or training volumes first..first+n-1 (sorted)
#   select_smoke     CPU  scripts/stitch_select_20261202.py, d1 arm, on the smoke volume (small grid)
#   select <arm>     CPU  operating point of <arm> (baseline | d1 | cl_connect | cl_fill) on the 24 training volumes,
#                         paired validation scores
#   cl_check         CPU  centreline-guided stitcher on 1 validation volume: 'current' arm == stitch_splines.stitch,
#                         then 'connect' / 'fill' at 0.30 / 0.80 (smoke)
set -eo pipefail
cd "$(dirname "$0")/../.."
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
ROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges              # validation rows
TROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges-train24     # training rows
D1=$ST/direction1_20261202
L=experiments/parse_dvg_20261123/logs
DEC="--flip-average --flip-average-edges --nms 5 --workers 8"

report() {  # job id, log stem, lines
    sacct -X -j "$1" -o JobID,JobName%18,State,Elapsed -P
    tail -n "${3:-12}" "$L/$2-$1.out" 2>/dev/null || true
    grep -v -E "Loading|gcc|sox|Warning|warn|TripleDES|Blowfish|algorithms|_virtualenv|Traceback \(most|File \"<frozen|Remainder|^\s*$" "$L/$2-$1.err" 2>/dev/null | tail -n 8 || true
}
wait_job() {  # sbatch args...: submit, wait for the end, print the id last
    local id
    id=$(sbatch --wait --parsable --output="$L/%x-%j.out" --error="$L/%x-%j.err" "$@") || true
    id=${id%%;*}
    echo "job $id ended"
    echo "$id"
}
ok() {  # job id, step: a step fails (exit 1) unless its job COMPLETED
    local state
    state=$(sacct -X -n -j "$1" -o State | head -1 | tr -d ' ')
    if [ "$state" != COMPLETED ]; then echo "STEP FAILED: $2 (job $1: ${state:-unknown})"; exit 1; fi
    echo "STEP DONE: $2 (job $1)"
}

case "$1" in
rows_train)
    t=$2; name=pvg-PARSE-tr${t/./}
    id=$(wait_job --job-name=$name --time=01:30:00 cluster/jean_zay/predict_volume_grid_gpu.slurm $E $RUN --split train --subjects 24 \
         --grids overlap --node-thresholds "$t" $DEC --out "$TROWS" | tail -1)
    report "$id" $name 8 ;;
rows_val)
    name=pvg-PARSE-valthr
    id=$(wait_job --job-name=$name --time=01:30:00 cluster/jean_zay/predict_volume_grid_gpu.slurm $E $RUN --split val \
         --grids overlap --node-thresholds 0.1 0.2 0.25 $DEC | tail -1)
    report "$id" $name 8 ;;
d1_smoke)
    name=d1-PARSE-smoke
    id=$(wait_job --job-name=$name --time=00:50:00 cluster/jean_zay/direction1_gpu.slurm $E $RUN --split val --subjects 1 --check --out "$D1-smoke" | tail -1)
    report "$id" $name 20 ;;
d1)
    split=$2; first=${3:-0}; n=${4:-0}; name=d1-PARSE-$split$first
    id=$(wait_job --job-name=$name --time=${D1_TIME:-02:30:00} cluster/jean_zay/direction1_gpu.slurm $E $RUN --split "$split" --first "$first" \
         --subjects "$n" --out "$D1/$split" | tail -1)
    report "$id" $name 20 ;;
select_smoke)
    name=select-smoke
    id=$(wait_job --job-name=$name --time=00:30:00 --cpus-per-task=4 cluster/jean_zay/stitch_select_cpu.slurm --arm d1 --train "$D1-smoke" \
         --train-rows "$ROWS" --val "$D1-smoke" --ref-rows "$ROWS" --train-subjects 1 --val-subjects 1 --node-grid 0.15 0.3 --edge-grid 0.7 0.8 \
         --out "$D1-smoke/select-smoke.json" | tail -1)
    report "$id" $name 20 ;;
cl_check)
    name=cl-check
    id=$(wait_job --job-name=$name --time=00:30:00 cluster/jean_zay/centreline_check_cpu.slurm --rows "$ROWS" --maps "$D1-smoke" | tail -1)
    report "$id" $name 12 ;;
select)
    arm=$2; name=select-$arm
    case "$arm" in
        baseline) src=(--train "$TROWS" --val "$ROWS") ;;
        d1) src=(--train "$D1/train" --train-rows "$TROWS" --val "$D1/val") ;;
        cl_*) src=(--train "$TROWS" --val "$ROWS" --maps-train "$D1/train" --maps-val "$D1/val") ;;
    esac
    vs=(); [ "$arm" != baseline ] && [ -f experiments/parse_dvg_20261123/select_baseline_20261202.json ] && vs=(--vs experiments/parse_dvg_20261123/select_baseline_20261202.json)
    id=$(wait_job --job-name=$name --time=${SEL_TIME:-01:30:00} --cpus-per-task=40 cluster/jean_zay/stitch_select_cpu.slurm --arm "$arm" "${src[@]}" \
         --ref-rows "$ROWS" "${vs[@]}" --out experiments/parse_dvg_20261123/select_${arm}_20261202.json | tail -1)
    report "$id" $name 30 ;;
*) echo "unknown step: $1"; exit 2 ;;
esac
ok "$id" "$1 ${2:-}"
