#!/usr/bin/env bash
# Radius v1b (9 Dec 2026; docs/research/radius_20261208.md "v1b"): v1 with the region-balanced SDF loss (--sdf-balance),
# one arm (sdfb); the control is the existing ctl33 run (traced_unet_wide_long_fc33_ctl_r1208: same recipe and seed, no
# SDF loss). Stage 2 starts only if the stage-1 SDF channel reads the GT radius at the centreline better than the radius
# head (monitor_train MAE < 0.23 mm; GATE_MM). Smoke: 200 updates, gate reported but not enforced.
# usage (repo root): cluster/jean_zay/submit_radius_v1b_20261209.sh smoke|full
set -euo pipefail
E=PARSE-simp2-radius
L=experiments/radius_v0_20261208/logs
case "${1:?smoke|full}" in
  smoke) a1=(--updates 200 --eval-every 100 --smoke); a2=(--smoke --updates 200 --eval-every 100); t1=00:40:00; t2=00:50:00; tag=_smoke; ro=1 ;;
  full)  a1=(--updates 60000 --eval-every 10000); a2=(); t1=${T1:-04:20:00}; t2=${T2:-01:40:00}; tag=; ro= ;;
  *) echo "usage: $0 smoke|full" >&2; exit 2 ;;
esac
w=(--sdf-weight 1.0 --sdf-balance)
s1=spline6_unet_wide_long_fc33_sdfb${tag}_r1209; s2=traced_unet_wide_long_fc33_sdfb${tag}_r1209
j1=$(sbatch --parsable --job-name="rv1b-s1$tag" --time="$t1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
       cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --feature-channels 33 --run-name "$s1" "${w[@]}" "${a1[@]}")
j2=$(GATE_MM=0.23 GATE_REPORT_ONLY=$ro sbatch --parsable --export=ALL --job-name="rv1b-s2$tag" --time="$t2" --dependency="afterok:$j1" \
       cluster/jean_zay/radius_v1_stage2_20261208.slurm "$s1" "$s2" "${w[@]}" "${a2[@]}")
echo "sdfb$tag: stage 1 $j1 ($s1) -> stage 2 $j2 ($s2)" | tee -a experiments/radius_v0_20261208/jobs_v1b_${1}.txt
