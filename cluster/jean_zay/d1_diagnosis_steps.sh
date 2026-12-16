#!/usr/bin/env bash
# Direction 1 diagnosis (2 Dec 2026): bash cluster/jean_zay/d1_diagnosis_steps.sh smoke|full  (waits for the job's end: an event)
set -eo pipefail
cd "$(dirname "$0")/../.."
ST=$SCRATCH/experiments/gnbm/stitching_20261112
ROWS=$ST/rows/PARSE-simp2-traced_unet_wide_long_r1128-nms5-flipavg-edges
L=experiments/parse_dvg_20261123/logs
TRX=$SCRATCH/experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126/val_compare_L500.pkl
case "$1" in
smoke) extra=(--subjects 1); out=$ST/direction1_20261202/diagnosis_smoke.json; cpus=1 ;;
full) extra=(); out=experiments/parse_dvg_20261123/d1_diagnosis_val_20261202.json; cpus=8 ;;
*) echo "unknown step: $1"; exit 2 ;;
esac
id=$(sbatch --wait --parsable --job-name=d1-diag-$1 --cpus-per-task=$cpus --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
     cluster/jean_zay/d1_diagnosis_cpu.slurm --rows "$ROWS" --d1 "$ST/direction1_20261202/val" \
     --select experiments/parse_dvg_20261123/select_d1_traced_20261202.json --trx "$TRX" --out "$out" "${extra[@]}") || true
id=${id%%;*}
sacct -X -j "$id" -o JobID,JobName%18,State,Elapsed -P
tail -n 60 "$L/d1-diag-$1-$id.out" || true
grep -v -E "_virtualenv|ModuleNotFound|Error processing|^\s*$" "$L/d1-diag-$1-$id.err" | tail -n 15 || true
state=$(sacct -X -n -j "$id" -o State | head -1 | tr -d ' ')
[ "$state" = COMPLETED ] && echo "STEP DONE: $1 (job $id)" || { echo "STEP FAILED: $1 (job $id: $state)"; exit 1; }
