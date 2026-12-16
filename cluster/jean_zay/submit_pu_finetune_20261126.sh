#!/usr/bin/env bash
# PU node loss vs control (26 Nov 2026; docs/research/node_literature_20261126.md idea 1, option "mask from the model
# itself"). Run from the repo root. Per entry and arm: stage 1 fine-tuned 6000 updates from spline6_unet_wide_long_r1111
# (recipe of submit_sigma_finetune_20261113.sh: sigma 1.5, training window 3, batch 8, lr 3e-4, warm-up-gt 0), then
# stage 2 (pu_stage2_20261126.slurm, afterok). Arms differ ONLY by --pu-teacher (frozen spline6_unet_wide_long_r1111,
# c = 1, radius 2 mm) in both stages.
# usage: submit_pu_finetune_20261126.sh smoke|full <entry>... ; env ARMS (default "ctl pu")
set -euo pipefail
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
what="$1"; shift
case "$what" in
  smoke) u=200; e=100; t1=00:30:00; t2=00:45:00; tag=_smoke; sm=(--smoke); s2x=(--updates 200 --eval-every 100) ;;
  full)  u=6000; e=1500; t1=01:15:00; t2=03:00:00; tag=; sm=(); s2x=() ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
for d in "$@"; do
  teacher="$O/$d/spline6_unet_wide_long_r1111/model.pt"
  [ -f "$teacher" ] || { echo "missing $teacher" >&2; exit 3; }
  for arm in ${ARMS:-ctl pu}; do
    s1="spline6_unet_wide_ft_${arm}${tag}_r1126"; s2="traced_unet_wide_ft_${arm}${tag}_r1126"
    for r in "$s1" "$s2"; do [ -e "$O/$d/$r" ] && { echo "exists, not overwriting: $O/$d/$r" >&2; exit 3; }; done
    pu=(); [ "$arm" = pu ] && pu=(--pu-teacher "$teacher" --pu-c 1.0 --pu-radius-mm 2.0)
    j1=$(sbatch --parsable --job-name="pu1-$d-$arm$tag" --time=$t1 \
          --output=experiments/pu_finetune_20261126/logs/%x-%j.out --error=experiments/pu_finetune_20261126/logs/%x-%j.err \
          cluster/jean_zay/dense_graph.slurm "$d" --init-from "$O/$d/spline6_unet_wide_long_r1111/model.pt" --sigma 1.5 --nms 3 \
          --updates "$u" --batch 8 --lr 3e-4 --warmup-gt 0 --run-name "$s1" --eval-every "$e" --eval-at-start "${sm[@]}" "${pu[@]}")
    j2=$(sbatch --parsable --job-name="pu2-$d-$arm$tag" --time=$t2 --dependency=afterok:$j1 \
          cluster/jean_zay/pu_stage2_20261126.slurm "$d" "$s1" "$s2" "${sm[@]}" "${pu[@]}" "${s2x[@]}")
    echo "$d $arm: stage1 $j1 -> $O/$d/$s1 | stage2 $j2 -> $O/$d/$s2"
  done
done
