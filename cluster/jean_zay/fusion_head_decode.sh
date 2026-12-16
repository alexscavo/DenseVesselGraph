#!/usr/bin/env bash
# Learned patch-graph fusion head, step 1 (2 Dec 2026; user: "We can go ahead"): the frozen patch model on the 48
# training volumes not decoded yet, so that the head trains on all 72 training volumes (the Direction 1 heads failed
# mainly for lack of data: 18 volumes).
#   rows  per-patch graphs, same decoding as every row folder used so far (nms 5, flip-averaged heat and edges), into
#         a 72-volume folder that links the 24 existing training volumes;
#   maps  the averaged centreline map only (direction1_volume_decode --maps-only: the same averaging code as
#         Direction 1, no tracing), into a 72-volume folder that links the 24 existing maps.
# Smoke on one volume first (into separate smoke folders), then 3 row jobs (16 volumes) + 2 map jobs (24 volumes),
# one GPU each, side by side. Every job goes through submit_wait.sh (deadline, retried once). Never edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
T24=$ST/rows/$E-$RUN-nms5-flipavg-edges-train24
T72=$ST/rows/$E-$RUN-nms5-flipavg-edges-train72
MAPS=$ST/centreline_maps_20261202/train
SMOKE=$ST/fusion_head_smoke_20261202
DEC="--flip-average --flip-average-edges --nms 5 --workers 8 --node-thresholds 0.2"  # fusion reads the node-0.20 patch graphs only
REST=(000099 000100 000106 000107 000109 000115 000116 000118 000120 000121 000124 000125 000127 000128 000132 000133
      000137 000138 000144 000147 000148 000150 000157 000162 000168 000169 000174 000183 000190 000194 000195 000198
      000201 000202 000203 000207 000209 000212 000217 000223 000226 000229 000233 000234 000235 000236 000237 000238)
SW=cluster/jean_zay/submit_wait.sh

# ---- the 72-volume folders: links to the 24 existing training volumes (nothing copied, nothing modified)
mkdir -p "$T72/overlap/meta" "$MAPS"
for f in "$T24"/overlap/*.pkl; do ln -sfn "$f" "$T72/overlap/$(basename "$f")"; done
for f in "$T24"/overlap/meta/*.json; do ln -sfn "$f" "$T72/overlap/meta/$(basename "$f")"; done
for f in "$ST"/direction1_20261202/train/*-centreline.npz; do ln -sfn "$f" "$MAPS/$(basename "$f")"; done
echo "linked: $(ls "$T72"/overlap/meta | wc -l) row volumes, $(ls "$MAPS" | wc -l) maps"

# ---- smoke: one volume each
bash $SW fh-smoke-rows 120 gpu --time=00:20:00 cluster/jean_zay/predict_volume_grid_gpu.slurm $E $RUN --split train \
    --patients ${REST[0]} --grids overlap $DEC --out "$SMOKE/rows" & p1=$!
bash $SW fh-smoke-maps 120 gpu --time=00:20:00 cluster/jean_zay/direction1_gpu.slurm $E $RUN --split train --first 24 \
    --subjects 1 --maps-only --out "$SMOKE/maps" & p2=$!
wait $p1; r1=$?; wait $p2; r2=$?
[ $r1 -eq 0 ] && [ $r2 -eq 0 ] || { echo "STOPPED at smoke: rows $r1 maps $r2"; exit 1; }
L=experiments/parse_dvg_20261123/logs
grep -E "^0000|shape" $L/fh-smoke-rows-$(cat $L/.last-fh-smoke-rows).out | tail -2
grep -E "^0000" $L/fh-smoke-maps-$(cat $L/.last-fh-smoke-maps).out | tail -1
ls "$SMOKE/rows/overlap" | head -3; ls -la "$SMOKE/maps"

# ---- production, side by side
pids=()
for k in 0 1 2; do
    bash $SW fh-rows-$k 240 gpu --time=01:00:00 cluster/jean_zay/predict_volume_grid_gpu.slurm $E $RUN --split train \
        --patients ${REST[@]:$((16 * k)):16} --grids overlap $DEC --out "$T72" & pids+=($!)
done
for k in 0 1; do
    bash $SW fh-maps-$k 240 gpu --time=01:00:00 cluster/jean_zay/direction1_gpu.slurm $E $RUN --split train \
        --first $((24 + 24 * k)) --subjects 24 --maps-only --out "$MAPS" & pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait $p || bad=$((bad + 1)); done
echo "rows: $(ls "$T72"/overlap/meta | wc -l) volumes; maps: $(ls "$MAPS" | wc -l) volumes; failed jobs: $bad"
[ $bad -eq 0 ] || exit 1
echo "DECODE DONE $(date -Is)"
