#!/usr/bin/env bash
# Last steps of the volume-level edge heads (a) / (b) (2 Dec 2026), resubmitted through submit_wait.sh so that every job
# carries a Slurm deadline (a job that can never be scheduled ends as DEADLINE: an event) and may run on either CPU
# partition; each job is retried once. Steps: thresholds on the 6 holdout training volumes + paired validation scores
# for a and b side by side -> comparison table (login node, reads JSONs only) -> training summary.
# Labels, dumps and training are DONE (jobs 1127897, 1126737-9, 1128129-30). Never edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
ROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges
TROWS=$ST/rows/$E-$RUN-nms5-flipavg-edges-train24
HEAD=$ST/d1_head_20261202
X=experiments/parse_dvg_20261123
sel() {
    bash cluster/jean_zay/submit_wait.sh select-d1head-$1 150 cpu --time=01:00:00 --cpus-per-task=16 cluster/jean_zay/stitch_select_cpu.slurm \
        --arm d1_traced --name d1_head_$1 --train "$HEAD/$1/train" --train-rows "$TROWS" --val "$HEAD/$1/val" --ref-rows "$ROWS" \
        --node-grid 0.2 --edge-grid 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 \
        --vs $X/select_d1_traced_20261202.json --out $X/select_d1_head_$1_20261202.json
}
sel a & pa=$!
sel b & pb=$!
wait $pa; ra=$?
wait $pb; rb=$?
[ $ra -eq 0 ] && [ $rb -eq 0 ] || { echo "PIPELINE STOPPED: select a=$ra b=$rb"; exit 1; }
for a in a b; do grep -E "^CHOSEN|^POOLED arm|^arm-vs" $X/logs/select-d1head-$a-$(cat $X/logs/.last-select-d1head-$a).out | cut -c1-400; done
module load arch/h100 pytorch-gpu/py3/2.3.1 >/dev/null 2>&1
IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 "$(python -c 'import sys; print(sys.base_prefix)')/bin/python" scripts/stitch_compare_20261202.py \
    --out $X/stitching_compare_val_heads_20261202.json $X/select_baseline_20261202.json $X/select_d1_traced_20261202.json \
    $X/select_d1_head_a_20261202.json $X/select_d1_head_b_20261202.json $X/select_d1_20261202.json 2>&1 | grep -v -E "_virtualenv|Error processing|Traceback \(most|^\s+File|^\s+\^"
for arm in a b; do python3 -c "
import json;d=json.load(open('$HEAD/$arm/train_log.json'))
print('arm $arm: chosen epoch',d['chosen_epoch'],'pair AP holdout %.4f (frozen %.4f) val %.4f (frozen %.4f)'%(d['holdout_ap'],d['holdout_ap_frozen'],d['val_ap'],d['val_ap_frozen']))"; done
echo "PIPELINE DONE $(date -Is)"
