#!/usr/bin/env bash
# Node-recall step 0, D3 (15 Dec 2026; docs/research/node_recall_step0_20261215.md): SyntheticMRI trained on
# degraded labels. Same calls, arguments and seed as the clean control (option_a_20261213.sh, SyntheticMRI-simp2-radius,
# spline6/traced_unet_wide_optA_r1213); only the plan entry (training labels) differs.
# usage (repo root):
#   node_recall_d3_20261215.sh smoke
#   node_recall_d3_20261215.sh full          (walltimes: 1.3 x the control's 4:41 / 1:43)
set -euo pipefail
cd "$(dirname "$0")/../.."
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
W="experiments/node_recall_step0_20261215"
L="$W/logs"
mkdir -p "$L"
ENTRIES=(SyntheticMRI-degtrunc SyntheticMRI-degtruncdrop)
cmd="${1:?smoke|full}"
case "$cmd" in
  smoke) tag=_smoke; s1x=(--updates 200 --eval-every 100 --eval-at-start --smoke); s2x=(--smoke --updates 200 --eval-every 100); t1=00:30:00; t2=00:40:00 ;;
  full)  tag=;       s1x=(--updates 60000 --eval-every 10000); s2x=(); t1=06:10:00; t2=02:15:00 ;;
  *) echo "usage: smoke|full" >&2; exit 2 ;;
esac
for E in "${ENTRIES[@]}"; do
  python3 -c "import json,sys; sys.exit(0 if '$E' in json.load(open('experiments/multidataset_continuous/plan.json'))['datasets'] else 1)" \
    || { echo "plan entry $E missing" >&2; exit 3; }
  s1="spline6_unet_wide_optA${tag}_r1215"; s2="traced_unet_wide_optA${tag}_r1215"
  for r in "$O/$E/$s1" "$O/$E/$s2"; do [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }; done
  sh=$(echo "$E" | sed 's/SyntheticMRI-//')
  j1=$(sbatch --parsable --job-name="d3s1-${sh}${tag}" --time="$t1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
        --seed 364505 --sigma-radius-scale 0.5 --run-name "$s1" "${s1x[@]}")
  j2=$(sbatch --parsable --job-name="d3s2-${sh}${tag}" --time="$t2" --dependency="afterok:$j1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" --radius-controls 6 --radius-weight 1.0 \
        --sigma-radius-scale 0.5 "${s2x[@]}")
  echo "$(date -Is) D3 $cmd $E: stage1 $j1 ($E/$s1) -> stage2 $j2 ($E/$s2)" | tee -a "$W/jobs.txt"
done
