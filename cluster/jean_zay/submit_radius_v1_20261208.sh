#!/usr/bin/env bash
# Radius v1 (8 Dec 2026; docs/research/radius_20261208.md "v1"): two arms, both 33 feature channels, the adopted recipe
# (stage 1 U-Net wide 60k updates, as submit_parse_dvg_20261128.sh; stage 2 7.5k with the joint radius head):
#   sdf  --sdf-weight 1.0 in both stages (last feature channel = truncated signed distance to the vessel wall)
#   ctl  no SDF loss (isolates the dense size target from the extra channel)
# usage (repo root): cluster/jean_zay/submit_radius_v1_20261208.sh smoke|full     (smoke: the sdf arm only)
set -euo pipefail
E=PARSE-simp2-radius
L=experiments/radius_v0_20261208/logs
case "${1:?smoke|full}" in
  smoke) a1=(--updates 200 --eval-every 100 --smoke); a2=(--smoke --updates 200 --eval-every 100); t1=00:40:00; t2=00:50:00; tag=_smoke; arms=(sdf) ;;
  full)  a1=(--updates 60000 --eval-every 10000); a2=(); t1=${T1:-07:40:00}; t2=${T2:-01:45:00}; tag=; arms=(sdf ctl) ;;
  *) echo "usage: $0 smoke|full" >&2; exit 2 ;;
esac
for arm in "${arms[@]}"; do
  w=(); [ "$arm" = sdf ] && w=(--sdf-weight 1.0)
  s1=spline6_unet_wide_long_fc33_${arm}${tag}_r1208; s2=traced_unet_wide_long_fc33_${arm}${tag}_r1208
  j1=$(sbatch --parsable --job-name="rv1-s1-$arm$tag" --time="$t1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
         cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --feature-channels 33 --run-name "$s1" "${w[@]}" "${a1[@]}")
  j2=$(sbatch --parsable --job-name="rv1-s2-$arm$tag" --time="$t2" --dependency="afterok:$j1" \
         cluster/jean_zay/radius_v1_stage2_20261208.slurm "$s1" "$s2" "${w[@]}" "${a2[@]}")
  echo "$arm$tag: stage 1 $j1 ($s1) -> stage 2 $j2 ($s2)" | tee -a experiments/radius_v0_20261208/jobs_v1_${1}.txt
done
