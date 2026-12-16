#!/usr/bin/env bash
# Event-driven pipeline for the volume-level edge heads (a) and (b) of Direction 1 (2 Dec 2026, user: watchers that
# rerun failed jobs and report). Every step waits for its own Slurm job to END (sbatch --wait inside
# d1_head_steps.sh: an event, no polling); a failed step is retried once; if the retry fails too the pipeline stops
# and prints where. Steps: wait for running dump jobs (WAIT_IDS, a 2-minute job with an afterany dependency) -> re-run
# any missing dump half -> labels -> train a and b side by side -> thresholds on the 6 holdout volumes and validation
# scores for a and b side by side -> paired comparison table (login node, reads JSONs only).
# usage: WAIT_IDS=1126738:1126739 bash cluster/jean_zay/d1_head_pipeline.sh   (never edit this file or d1_head_steps.sh
#        while it runs: bash reads scripts as it goes)
set -uo pipefail
cd "$(dirname "$0")/../.."
STEPS=cluster/jean_zay/d1_head_steps.sh
ST=$SCRATCH/experiments/gnbm/stitching_20261112; PAIRS=$ST/d1_pairs_20261202
X=experiments/parse_dvg_20261123
TRAIN24=(000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 000074 000078 000080 000082 000090 000091 000092 000096)

step() {  # name, steps-script args...: two attempts, then stop
    local name=$1; shift
    for attempt in 1 2; do
        echo "=== $(date -Is) $name: attempt $attempt"
        if bash "$STEPS" "$@"; then echo "=== $(date -Is) $name: OK"; return 0; fi
        echo "=== $(date -Is) $name: FAILED (attempt $attempt)"
    done
    echo "PIPELINE STOPPED at $name"
    exit 1
}

if [ -n "${WAIT_IDS:-}" ]; then
    echo "=== $(date -Is) waiting for jobs $WAIT_IDS to end"
    sbatch --wait --quiet --partition=prepost --account=vnc@cpu --time=00:02:00 --cpus-per-task=1 --job-name=wait-dumps \
        --dependency=afterany:$WAIT_IDS --output=/dev/null --wrap=true || true
    sacct -X -j "${WAIT_IDS//:/,}" -o JobID,JobName%18,State,Elapsed -P
fi
missing() {  # first, n: how many of those training volumes have no dump
    local c=0
    for p in "${TRAIN24[@]:$1:$2}"; do [ -f "$PAIRS/train/$p.npz" ] || c=$((c + 1)); done
    echo $c
}
[ "$(ls "$PAIRS"/val/*.npz 2>/dev/null | wc -l)" -ge 8 ] || T=00:45:00 step dump-val dump val 0 8
[ "$(missing 0 12)" -eq 0 ] || T=01:00:00 step dump-train0 dump train 0 12
[ "$(missing 12 12)" -eq 0 ] || T=01:00:00 step dump-train12 dump train 12 12
echo "=== dumps: train $(ls "$PAIRS"/train/*.npz | wc -l)/24, val $(ls "$PAIRS"/val/*.npz | wc -l)/8"
step labels labels
( step train-a train a ) & pa=$!
( step train-b train b ) & pb=$!
wait $pa || exit 1
wait $pb || exit 1
( step select-a select a ) & pa=$!
( step select-b select b ) & pb=$!
wait $pa || exit 1
wait $pb || exit 1
module load arch/h100 pytorch-gpu/py3/2.3.1 >/dev/null 2>&1
IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 "$(python -c 'import sys; print(sys.base_prefix)')/bin/python" scripts/stitch_compare_20261202.py \
    --out $X/stitching_compare_val_heads_20261202.json $X/select_baseline_20261202.json $X/select_d1_traced_20261202.json \
    $X/select_d1_head_a_20261202.json $X/select_d1_head_b_20261202.json $X/select_d1_20261202.json 2>&1 | grep -v -E "_virtualenv|Error processing|Traceback \(most|^\s+File|^\s+\^"
for arm in a b; do python3 -c "
import json;d=json.load(open('$ST/d1_head_20261202/$arm/train_log.json'))
print('arm $arm: chosen epoch',d['chosen_epoch'],'pair AP holdout %.4f (frozen %.4f) val %.4f (frozen %.4f)'%(d['holdout_ap'],d['holdout_ap_frozen'],d['val_ap'],d['val_ap_frozen']))"; done
echo "PIPELINE DONE $(date -Is)"
