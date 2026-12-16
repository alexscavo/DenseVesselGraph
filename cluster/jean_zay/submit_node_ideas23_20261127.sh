#!/usr/bin/env bash
# Node ideas 2 (vote head + learned vote-density term) and 3 (terminal multiple-instance bag, 2 mm) (27 Nov 2026;
# docs/research/node_literature_20261126.md). Same recipe as submit_pu_finetune_20261126.sh: stage 1 fine-tuned 6000
# updates from spline6_unet_wide_long_r1111 (sigma 1.5, window 3, batch 8, lr 3e-4, warm-up-gt 0, seed 364505), then
# stage 2 (pu_stage2_20261126.slurm: 7500 updates + adopted-decoding evaluation), afterok. Each arm adds ONE flag, in both
# stages; the control is the 26 Nov run *_ft_ctl_r1126 (identical code path with the flags off).
# usage: submit_node_ideas23_20261127.sh smoke|full <entry>... ; env ARMS (default "vote bag")
set -euo pipefail
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
what="$1"; shift
case "$what" in
  smoke) u=200; e=100; t1=00:30:00; t2=00:45:00; tag=_smoke; sm=(--smoke); s2x=(--updates 200 --eval-every 100) ;;
  full)  u=6000; e=1500; t1=01:30:00; t2=03:30:00; tag=; sm=(); s2x=() ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
L=experiments/node_ideas_20261127/logs
for d in "$@"; do
  init="$O/$d/spline6_unet_wide_long_r1111/model.pt"
  [ -f "$init" ] || { echo "missing $init" >&2; exit 3; }
  for arm in ${ARMS:-vote bag}; do
    case "$arm" in vote) fl=(--vote) ;; bag) fl=(--terminal-bag-mm 2.0) ;; *) echo "unknown arm $arm" >&2; exit 2 ;; esac
    s1="spline6_unet_wide_ft_${arm}${tag}_r1127"; s2="traced_unet_wide_ft_${arm}${tag}_r1127"
    for r in "$s1" "$s2"; do [ -e "$O/$d/$r" ] && { echo "exists, not overwriting: $O/$d/$r" >&2; exit 3; }; done
    j1=$(sbatch --parsable --job-name="ni1-$d-$arm$tag" --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/dense_graph.slurm "$d" --init-from "$init" --sigma 1.5 --nms 3 \
          --updates "$u" --batch 8 --lr 3e-4 --warmup-gt 0 --run-name "$s1" --eval-every "$e" --eval-at-start "${sm[@]}" "${fl[@]}")
    j2=$(sbatch --parsable --job-name="ni2-$d-$arm$tag" --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/pu_stage2_20261126.slurm "$d" "$s1" "$s2" "${sm[@]}" "${fl[@]}" "${s2x[@]}")
    echo "$d $arm: stage1 $j1 -> $O/$d/$s1 | stage2 $j2 -> $O/$d/$s2"
  done
done
