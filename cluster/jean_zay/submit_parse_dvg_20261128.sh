#!/usr/bin/env bash
# Our adopted model on PARSE 2022 (28 Nov 2026; user: "train the currently best version of our model, the stable one").
# Recipe of traced_unet_wide_long_r1111 (IXI-simp2, BRAVA-simp2, TopBrainCTA-simp2), unchanged; saved args of the IXI runs:
#   stage 1 spline6, U-Net wide, 60k updates (the IXI schedule: same 4096-patch training list), batch 8, lr 1e-3,
#           warm-up GT 2000, seed 364505, eval every 10k, script defaults otherwise (heat target, 3x3x3 peak window);
#   stage 2 traced, 7.5k updates from stage 1, lr 3e-4, warm-up GT 0, eval every 1.5k, defaults otherwise (one K24 head,
#           arc penalty 0.1, output compression 0.5 voxel), then evaluate-only with the adopted decoding (flip-averaged
#           heat and edges, 5x5x5 peak window); both via pu_stage2_20261126.slurm.
# Thresholds from monitor_train only; validation = the selected validation patches of PARSE-simp2 (25% empty); no test.
# usage (repo root): cluster/jean_zay/submit_parse_dvg_20261128.sh smoke|full      (T1 / T2 override the walltimes)
set -euo pipefail
E=PARSE-simp2
L=experiments/parse_dvg_20261123/logs
mkdir -p "$L"
case "${1:?smoke|full}" in
  smoke) a1=(--updates 200 --eval-every 100 --smoke); a2=(--smoke --updates 200 --eval-every 100)
         t1=00:40:00; t2=00:50:00; tag=_smoke ;;
  full)  a1=(--updates 60000 --eval-every 10000); a2=()
         t1=${T1:-06:30:00}; t2=${T2:-03:30:00}; tag= ;;
  *) echo "usage: $0 smoke|full" >&2; exit 2 ;;
esac
s1=spline6_unet_wide_long${tag}_r1128
s2=traced_unet_wide_long${tag}_r1128
j1=$(sbatch --parsable --job-name="pd1-$E$tag" --time="$t1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
       cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --run-name "$s1" "${a1[@]}")
j2=$(sbatch --parsable --job-name="pd2-$E$tag" --time="$t2" --dependency="afterok:$j1" --output="$L/%x-%j.out" \
       --error="$L/%x-%j.err" cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" "${a2[@]}")
echo "$E$tag: stage 1 $j1 ($s1) -> stage 2 + adopted decoding $j2 ($s2)" | tee -a "experiments/parse_dvg_20261123/jobs_${1}.txt"
