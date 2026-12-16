#!/usr/bin/env bash
# End fixes (15 Dec 2026, docs/research/end_fixes_20261215.md): arms A (--node-classes), B (--centreline-loss tversky_ds),
# AB on IXI-t1-iso0469 and PARSE-t2pilot. Same calls, arguments and seed as ctl (option_a / t2pilot / t1 recipe):
#   stage 1 dense_graph.slurm --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 --seed 364505
#           --sigma-radius-scale 0.5, 60k updates; stage 2 pu_stage2_20261126.slurm --radius-controls 6 --radius-weight 1.0
#           --sigma-radius-scale 0.5 (7.5k updates, then the flip-averaged evaluation); decode end_fixes_decode_gpu.slurm.
# usage (repo root):
#   end_fixes_20261215.sh smoke                      every arm x dataset: 200 updates per stage + a 1-volume decode --check
#   T1_IXI=hh:mm:ss T2_IXI=.. T3_IXI=.. T1_PARSE=.. T2_PARSE=.. T3_PARSE=.. end_fixes_20261215.sh full
#   end_fixes_20261215.sh ctl_parse                  re-decode PARSE ctl on the widened grid
set -euo pipefail
cd "$(dirname "$0")/../.."
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
W="experiments/end_fixes_20261215"; L="$W/logs"; mkdir -p "$L"
DEC="$SCRATCH/experiments/gnbm/end_fixes_20261215/decode"
cmd="${1:?smoke|full|ctl_parse}"
if [ "$cmd" = ctl_parse ]; then
  j=$(sbatch --parsable --job-name=ef-dec-ctl-parse --time="${T3_PARSE:-02:30:00}" cluster/jean_zay/end_fixes_decode_gpu.slurm parse \
        traced_unet_wide_t2_sig_r1210 "$DEC/parse/ctl" full)
  echo "$(date -Is) ctl_parse decode $j" | tee -a "$W/jobs.txt"; exit 0
fi
declare -A ENTRY=([ixi]=IXI-t1-iso0469 [parse]=PARSE-t2pilot)
declare -A FL=([A]="--node-classes" [B]="--centreline-loss tversky_ds" [AB]="--node-classes --centreline-loss tversky_ds")
case "$cmd" in
  smoke) tag=_smoke; s1x=(--updates 200 --eval-every 100 --eval-at-start --smoke); s2x=(--smoke --updates 200 --eval-every 100) ;;
  full)  tag=;       s1x=(--updates 60000 --eval-every 10000); s2x=() ;;
  *) echo "usage: smoke|full|ctl_parse" >&2; exit 2 ;;
esac
for ds in ixi parse; do
  E=${ENTRY[$ds]}; U=$(echo $ds | tr a-z A-Z)
  if [ "$cmd" = smoke ]; then t1=00:40:00; t2=00:50:00; t3=00:30:00; else
    v1="T1_$U"; v2="T2_$U"; v3="T3_$U"; t1=${!v1:?set $v1 from smoke}; t2=${!v2:?set $v2 from smoke}; t3=${!v3:?set $v3 from smoke}; fi
  for arm in A B AB; do
    s1="spline6_unet_wide_${arm}${tag}_r1215"; s2="traced_unet_wide_${arm}${tag}_r1215"; d="$DEC${tag}/$ds/$arm"
    for r in "$O/$E/$s1" "$O/$E/$s2" "$d"; do [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }; done
    read -ra F <<< "${FL[$arm]}"
    j1=$(sbatch --parsable --job-name="ef1-$ds-$arm$tag" --time="$t1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
          cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
          --seed 364505 --sigma-radius-scale 0.5 --run-name "$s1" "${F[@]}" "${s1x[@]}")
    j2=$(sbatch --parsable --job-name="ef2-$ds-$arm$tag" --time="$t2" --dependency="afterok:$j1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
          cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" --radius-controls 6 --radius-weight 1.0 --sigma-radius-scale 0.5 "${s2x[@]}")
    j3=$(sbatch --parsable --job-name="efd-$ds-$arm$tag" --time="$t3" --dependency="afterok:$j2" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
          cluster/jean_zay/end_fixes_decode_gpu.slurm "$ds" "$s2" "$d" "$cmd")
    echo "$(date -Is) $cmd $ds $arm: stage1 $j1 ($E/$s1) -> stage2 $j2 ($E/$s2) -> decode $j3 ($d)" | tee -a "$W/jobs.txt"
  done
done
