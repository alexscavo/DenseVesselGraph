#!/usr/bin/env bash
# Graph-partitioned long-range offsets pilot (3 Dec 2026; user: "let's try the pilot for this new offset mechanism";
# docs/research/parse_dvg_20261128.md "Vessel ends"). One arm, goff = --offset-mode graph in both stages
# (dense_graph_20261030.OFFSET_MODE, dense_graph_traced_20261030.MODE['bridge']), same recipe and seed as the window-exit
# pilot (submit_exit_finetune_20261203.sh), whose ctl arm (traced_unet_wide_ft_ctl_r1203) is the control:
# stage 1 fine-tuned 6000 updates from the dataset's adopted stage 1 (sigma 1.5, window 3, batch 8, lr 3e-4,
# warm-up-gt 0), then stage 2 (pu_stage2_20261126.slurm: 7500 updates + evaluation with the adopted decoding), afterok.
# usage: submit_graph_offsets_20261203.sh smoke|full ; env ENTRY (PARSE-simp2 | IXI-simp2), TF1 / TF2 (full walltimes,
# set by the driver from the smoke's time per update), ARM (goff = --offset-mode graph, default; goffh = + --offset-head,
# 3 Dec evening), STAGE (both = stage 1 then stage 2 afterok, default; 1 = stage 1 only; 2 = stage 2 only, stage 1 done).
set -euo pipefail
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
d=${ENTRY:-PARSE-simp2}
case "$d" in
  PARSE-simp2) init_run=spline6_unet_wide_long_r1128; jp=p; L=experiments/graph_offsets_20261203/parse/logs ;;
  IXI-simp2) init_run=spline6_unet_wide_long_r1111; jp=i; L=experiments/graph_offsets_20261203/ixi/logs ;;
  *) echo "unknown entry: $d" >&2; exit 2 ;;
esac
case "$1" in
  smoke) u=200; e=100; t1=00:30:00; t2=00:50:00; tag=_smoke; sm=(--smoke); s2x=(--updates 200 --eval-every 100) ;;
  full)  u=6000; e=1500; t1=${TF1:?}; t2=${TF2:?}; tag=; sm=(); s2x=() ;;
  *) echo "unknown: $1" >&2; exit 2 ;;
esac
mkdir -p "$L"
init="$O/$d/$init_run/model.pt"
[ -f "$init" ] || { echo "missing $init" >&2; exit 3; }
arm=${ARM:-goff}; st=${STAGE:-both}
case "$arm" in goff) fl=(--offset-mode graph) ;; goffh) fl=(--offset-mode graph --offset-head) ;; *) echo "unknown arm $arm" >&2; exit 2 ;; esac
s1="spline6_unet_wide_ft_${arm}${tag}_r1203"; s2="traced_unet_wide_ft_${arm}${tag}_r1203"
chk=("$s2"); [ "$st" = 2 ] || chk+=("$s1")
for r in "${chk[@]}"; do [ -e "$O/$d/$r" ] && { echo "exists, not overwriting: $O/$d/$r" >&2; exit 3; }; done
if [ "$st" = 2 ]; then
  [ -f "$O/$d/$s1/model.pt" ] || { echo "missing stage 1 $O/$d/$s1" >&2; exit 3; }
  j2=$(sbatch --parsable --job-name="go2-$jp$arm$tag" --time=$t2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/pu_stage2_20261126.slurm "$d" "$s1" "$s2" "${sm[@]}" "${fl[@]}" "${s2x[@]}")
  echo "$d $arm: stage2 $j2 -> $O/$d/$s2"; exit 0
fi
j1=$(sbatch --parsable --job-name="go1-$jp$arm$tag" --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
      cluster/jean_zay/dense_graph.slurm "$d" --init-from "$init" --sigma 1.5 --nms 3 \
      --updates "$u" --batch 8 --lr 3e-4 --warmup-gt 0 --run-name "$s1" --eval-every "$e" --eval-at-start "${sm[@]}" "${fl[@]}")
if [ "$st" = 1 ]; then echo "$d $arm: stage1 $j1 -> $O/$d/$s1"; exit 0; fi
j2=$(sbatch --parsable --job-name="go2-$jp$arm$tag" --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
      cluster/jean_zay/pu_stage2_20261126.slurm "$d" "$s1" "$s2" "${sm[@]}" "${fl[@]}" "${s2x[@]}")
echo "$d $arm: stage1 $j1 -> $O/$d/$s1 | stage2 $j2 -> $O/$d/$s2"
