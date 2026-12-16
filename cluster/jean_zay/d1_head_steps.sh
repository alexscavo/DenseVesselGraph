#!/usr/bin/env bash
# Volume-level edge head for Direction 1, arms a (random init) and b (from the frozen head), 2 Dec 2026.
# Each step waits for its Slurm job to END (sbatch --wait: an event) and prints the outcome. Never edit this file while
# a step runs (bash reads it as it goes).
#   dump <split> <first> <n>   GPU  candidate-pair inputs of the Direction 1 decoding (node 0.20, traced pairs)
#   labels                     CPU  GT labels of every dumped pair
#   train <arm>                GPU  train head a|b on FIT, epoch by HOLDOUT loss; score HOLDOUT + validation pairs
#   select <arm>               CPU  edge threshold on the 6 HOLDOUT volumes; validation scores paired with frozen Direction 1
set -eo pipefail
cd "$(dirname "$0")/../.."
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
ROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges
TROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges-train24
PAIRS=$ST/d1_pairs_20261202; LAB=$PAIRS/labels; HEAD=$ST/d1_head_20261202
L=experiments/parse_dvg_20261123/logs
FIT="000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 000074 000078"
HOLD="000080 000082 000090 000091 000092 000096"
run() {  # name, sbatch args...
    local name=$1; shift
    local id
    id=$(sbatch --wait --parsable --job-name=$name --output="$L/%x-%j.out" --error="$L/%x-%j.err" "$@") || true
    id=${id%%;*}
    sacct -X -j "$id" -o JobID,JobName%18,State,Elapsed -P
    grep -v -E "huggingface|^TRAIN|^VAL" "$L/$name-$id.out" | tail -n ${TAILN:-14} || true
    grep -v -E "_virtualenv|ModuleNotFound|Error processing|TripleDES|algorithms|Blowfish|torchvision|warn\(|^\s*$|Loading|requirement|gcc|sox|huggingface" "$L/$name-$id.err" | tail -n 8 || true
    local state
    state=$(sacct -X -n -j "$id" -o State | head -1 | tr -d ' ')
    [ "$state" = COMPLETED ] && echo "STEP DONE: $name (job $id)" || { echo "STEP FAILED: $name (job $id: $state)"; exit 1; }
}
case "$1" in
dump) run d1-pairs-$2$3 --time=${T:-01:15:00} cluster/jean_zay/d1_pairs_dump_gpu.slurm $E $RUN --split $2 --first $3 --subjects $4 --out "$PAIRS/$2" ;;
labels) run d1-labels --time=00:45:00 --cpus-per-task=16 cluster/jean_zay/d1_pairs_labels_cpu.slurm --pairs "$PAIRS" --out "$LAB" ;;
train) TAILN=40 run d1-head-$2 --time=01:00:00 cluster/jean_zay/d1_head_train_gpu.slurm --pairs "$PAIRS" --labels "$LAB" --arm $2 --fit $FIT --holdout $HOLD --out "$HEAD/$2" ;;
select) run select-d1head-$2 --partition=prepost --time=01:00:00 --cpus-per-task=16 cluster/jean_zay/stitch_select_cpu.slurm --arm d1_traced \
        --name d1_head_$2 --train "$HEAD/$2/train" --train-rows "$TROWS" --val "$HEAD/$2/val" --ref-rows "$ROWS" --node-grid 0.2 \
        --edge-grid 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 --vs experiments/parse_dvg_20261123/select_d1_traced_20261202.json \
        --out experiments/parse_dvg_20261123/select_d1_head_$2_20261202.json ;;
*) echo "unknown step: $1"; exit 2 ;;
esac
