#!/usr/bin/env bash
# Window exits pilot (3 Dec 2026; user: "test the retraining hypothesis before paying for it"; docs/research/
# parse_dvg_20261128.md). Does training without window exits as node targets teach the model real vessel ends?
# Recipe of submit_node_ideas23_20261127.sh on PARSE: stage 1 fine-tuned 6000 updates from the adopted stage 1
# spline6_unet_wide_long_r1128 (sigma 1.5, window 3, batch 8, lr 3e-4, warm-up-gt 0, default seed), then stage 2
# (pu_stage2_20261126.slurm: 7500 updates + evaluation with the adopted decoding), afterok. Two arms, same seed:
#   ctl     no flag (the fine-tune itself, the reference);
#   noexit  --exit-nodes ignore in both stages (dense_graph_20261030.EXIT_NODES).
# usage: submit_exit_finetune_20261203.sh smoke|full ; env ARMS (default "ctl noexit"), ENTRY (default PARSE-simp2;
# IXI-simp2 = the same recipe from IXI's adopted stage 1 spline6_unet_wide_long_r1111, as the 26 Nov IXI fine-tunes;
# walltimes ~1.3x the 26 Nov IXI ctl jobs 827102-3: 34 min / 1 h 50; logs experiments/exit_finetune_20261203/ixi/logs).
set -euo pipefail
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
d=${ENTRY:-PARSE-simp2}
case "$d" in
  PARSE-simp2) init_run=spline6_unet_wide_long_r1128; jp=; L=experiments/exit_finetune_20261203/logs; tf1=01:30:00; tf2=03:30:00 ;;
  IXI-simp2) init_run=spline6_unet_wide_long_r1111; jp=ixi-; L=experiments/exit_finetune_20261203/ixi/logs; tf1=00:50:00; tf2=02:30:00 ;;
  *) echo "unknown entry: $d" >&2; exit 2 ;;
esac
what="$1"
case "$what" in
  smoke) u=200; e=100; t1=00:30:00; t2=00:50:00; tag=_smoke; sm=(--smoke); s2x=(--updates 200 --eval-every 100) ;;
  full)  u=6000; e=1500; t1=$tf1; t2=$tf2; tag=; sm=(); s2x=() ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
mkdir -p "$L"
init="$O/$d/$init_run/model.pt"
[ -f "$init" ] || { echo "missing $init" >&2; exit 3; }
for arm in ${ARMS:-ctl noexit}; do
  case "$arm" in ctl) fl=() ;; noexit) fl=(--exit-nodes ignore) ;; *) echo "unknown arm $arm" >&2; exit 2 ;; esac
  s1="spline6_unet_wide_ft_${arm}${tag}_r1203"; s2="traced_unet_wide_ft_${arm}${tag}_r1203"
  for r in "$s1" "$s2"; do [ -e "$O/$d/$r" ] && { echo "exists, not overwriting: $O/$d/$r" >&2; exit 3; }; done
  j1=$(sbatch --parsable --job-name="ex1-$jp$arm$tag" --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/dense_graph.slurm "$d" --init-from "$init" --sigma 1.5 --nms 3 \
        --updates "$u" --batch 8 --lr 3e-4 --warmup-gt 0 --run-name "$s1" --eval-every "$e" --eval-at-start "${sm[@]}" "${fl[@]}")
  j2=$(sbatch --parsable --job-name="ex2-$jp$arm$tag" --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/pu_stage2_20261126.slurm "$d" "$s1" "$s2" "${sm[@]}" "${fl[@]}" "${s2x[@]}")
  echo "$d $arm: stage1 $j1 -> $O/$d/$s1 | stage2 $j2 -> $O/$d/$s2"
done
