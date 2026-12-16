#!/usr/bin/env bash
# Connectivity work of 30 Nov 2026 (docs/research/parse_dvg_20261128.md, "Connectivity"): the closeness stitchers on
# PARSE, and the learned edge re-scoring (option 2) with / without positional features. Validation volumes only
# measure; every threshold / epoch is chosen on training volumes. The patch model is not retrained.
# Each step waits for its Slurm job(s) to END (sbatch --wait: an event, no polling) and prints the outcome, so it can be
# launched as one background command: bash cluster/jean_zay/connectivity_20261130_steps.sh <step>
# Steps (dependencies in brackets):
#   tile0        GPU  adopted-decoding rows of the 8 validation volumes on the zero-overlap grid
#   train_rows   GPU  adopted-decoding rows of the first 24 training volumes (overlap grid)
#   stitchers    CPU  [tile0] overlap: core Hungarian / core greedy / union; tile0: face Hungarian / face greedy / core;
#                     then the paired comparison against the current stitcher (login node, reads scores only)
#   feat_smoke   CPU  features of 1 validation volume (smoke)
#   feat_val     CPU  features of the 8 validation volumes
#   feat_train   CPU  [train_rows] features of the 24 training volumes
#   gnn_smoke    GPU  [feat_val, feat_train] 2 epochs, both variants
#   gnn          GPU  [gnn_smoke] 60 epochs, both variants, re-scored rows
#   select       CPU  [gnn] thresholds on the 6 holdout training volumes, paired validation scores
set -eo pipefail
cd "$(dirname "$0")/../.."
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
ROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges              # validation rows (overlap exists; tile0 added by step tile0)
TROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges-train24     # training rows
FEAT=$ST/refine_20261130/features; REF=$ST/refine_20261130/refined
L=experiments/parse_dvg_20261123/logs
FIT="000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 000074 000078"
HOLD="000080 000082 000090 000091 000092 000096"
DEC="--flip-average --flip-average-edges --nms 5 --workers 8"

report() {  # job id, log stem
    sacct -X -j "$1" -o JobID,JobName%18,State,Elapsed -P
    tail -n "${3:-12}" "$L/$2-$1.out" 2>/dev/null || true
    grep -v -E "Loading|gcc|sox|Warning|warn|TripleDES|Blowfish|algorithms|_virtualenv|Traceback \(most|File \"<frozen|Remainder|^\s*$" "$L/$2-$1.err" 2>/dev/null | tail -n 8 || true
}
wait_job() {  # sbatch args...: submit, wait for the end, report
    local id
    id=$(sbatch --wait --parsable --output="$L/%x-%j.out" --error="$L/%x-%j.err" "$@") || true
    id=${id%%;*}
    echo "job $id ended"
    echo "$id"
}
ok() {  # job id, step: a step fails (exit 1) unless its job COMPLETED, so dependent steps never run on bad inputs
    local state
    state=$(sacct -X -n -j "$1" -o State | head -1 | tr -d ' ')
    if [ "$state" != COMPLETED ]; then echo "STEP FAILED: $2 (job $1: ${state:-unknown})"; exit 1; fi
    echo "STEP DONE: $2 (job $1)"
}

case "$1" in
tile0)
    id=$(wait_job --job-name=pvg-PARSE-tile0 cluster/jean_zay/predict_volume_grid_gpu.slurm $E $RUN --split val --grids tile0 $DEC | tail -1)
    report "$id" pvg-PARSE-tile0 20 ;;
train_rows)
    id=$(wait_job --job-name=pvg-PARSE-train24 cluster/jean_zay/predict_volume_grid_gpu.slurm $E $RUN --split train --subjects 24 --grids overlap $DEC --out "$TROWS" | tail -1)
    report "$id" pvg-PARSE-train24 30 ;;
stitchers)
    id=$(sbatch --wait --parsable cluster/jean_zay/stitch_rows_cpu.slurm "$E $RUN --rows-dir $ROWS --grid overlap --tag compare" \
         "$E $RUN --rows-dir $ROWS --grid tile0 --tag compare") || true
    id=${id%%;*}
    sacct -X -j "$id" -o JobID,JobName%18,State,Elapsed -P
    grep -E "^STITCH" experiments/stitching_20261112/logs/stitch-rows-$id.out | grep cleaned || true
    tail -n 8 experiments/stitching_20261112/logs/stitch-rows-$id.err 2>/dev/null || true
    ok "$id" stitchers
    module load arch/h100 pytorch-gpu/py3/2.3.1 >/dev/null 2>&1
    IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 "$(python -c 'import sys; print(sys.base_prefix)')/bin/python" scripts/compare_stitchers_20261130.py \
        experiments/stitching_20261112/$E-$RUN-overlap-compare.json experiments/stitching_20261112/$E-$RUN-tile0-compare.json \
        --out experiments/parse_dvg_20261123/stitchers_compare_val.json ;;
feat_smoke)
    id=$(wait_job cluster/jean_zay/refine_features_cpu.slurm "$ROWS" "$FEAT-smoke" val 1 | tail -1); report "$id" refine-feat ;;
feat_val)
    id=$(wait_job cluster/jean_zay/refine_features_cpu.slurm "$ROWS" "$FEAT/val" val | tail -1); report "$id" refine-feat ;;
feat_train)
    id=$(wait_job cluster/jean_zay/refine_features_cpu.slurm "$TROWS" "$FEAT/train" train | tail -1); report "$id" refine-feat 30 ;;
gnn_smoke)
    id=$(wait_job cluster/jean_zay/refine_gnn_gpu.slurm "$FEAT/train" "$FEAT/val" "$REF-smoke" "$FIT" "$HOLD" 2 | tail -1); report "$id" refine-gnn 20 ;;
gnn)
    id=$(wait_job cluster/jean_zay/refine_gnn_gpu.slurm "$FEAT/train" "$FEAT/val" "$REF" "$FIT" "$HOLD" 60 | tail -1); report "$id" refine-gnn 40 ;;
select)
    id=$(wait_job cluster/jean_zay/refine_select_cpu.slurm "$TROWS" "$ROWS" "$REF" experiments/parse_dvg_20261123/refine_val_20261130.json $HOLD | tail -1)
    report "$id" refine-select 20 ;;
*) echo "unknown step: $1"; exit 2 ;;
esac
[ "$1" = stitchers ] || ok "$id" "$1"
