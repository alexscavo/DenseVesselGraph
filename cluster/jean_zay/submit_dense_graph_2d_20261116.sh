#!/usr/bin/env bash
# 2D twin of the current 3D recipe (16 Nov 2026). Run from the repo root.
# Stage 1 (scripts/dense_graph_2d_20261116.py): about 100 epochs capped at 60k updates (as 3D since 11 Nov 2026):
#   avwide 1385 crops -> 17.3k, reaver 256 -> 3.2k, octasynth 10648 -> 60k, avdrive 375 -> 4.7k, reta 2304 -> 28.8k
#   (plants / roads / leaves sources: 60k); U-Net wide; curve points every updates/6.
# Stage 2 (scripts/dense_graph_traced_2d_20261116.py): 7.5k updates, lr 3e-4, warm start from stage 1, --warmup-gt 0
#   (defaults = one K24 head, arc penalty 0.1, output compression 0.5 px, offsets radius 1.75), curve every 1500.
# Re-score: --evaluate-only --flip-average --flip-average-edges --nms 5 (the adopted 3D decoding).
# Entries: plan2d '<dataset>-simp2' (GT simplified at the 2-unit matching tolerance) or '<dataset>' (original GT).
#
# usage: submit_dense_graph_2d_20261116.sh smoke <entry>               (200 + 200 updates, curve every 100, then re-score)
#        submit_dense_graph_2d_20261116.sh full <entry>...              (stage 1 -> stage 2 -> re-score, chained afterok)
#        submit_dense_graph_2d_20261116.sh pretrain <source entry>          (stage 1 only on a source, 60k updates; = the
#                                                                           stage 1 of 'full', so octasynth-simp2 needs none;
#                                                                           AFTER=<cache build job> to wait for it)
#        submit_dense_graph_2d_20261116.sh pre <source entry> <entry>...  (pretraining test, 16 Nov: the 'full' target recipe,
#            identical except stage 1 warm-starts from $O/<source>/spline6_unet_wide_r1116/model.pt; runs pre-<source>_*;
#            AFTER=<pretrain job> to wait for it). Scratch arm = the 'full' runs.
#        env: T1 / T2 / T3 walltimes (defaults below; set from the smoke's measured speed)
set -euo pipefail
O="$SCRATCH/experiments/gnbm/dense_graph_2d_20261116"
LOGS=experiments/dense_graph_2d_20261116/logs
mkdir -p "$LOGS"
log="--output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err"
updates() { case "${1%-simp2}" in avwide) echo 17300 ;; reaver) echo 3200 ;; avdrive) echo 4700 ;; reta) echo 28800 ;; octasynth|plants|roads|leaves) echo 60000 ;; *) echo "unknown entry $1" >&2; exit 2 ;; esac; }
what="$1"; shift
init=(); dep=""; prefix=""
case "$what" in
  smoke) d="$1"; u1=200; u2=200; e1=100; e2=100; t1=${T1:-00:40:00}; t2=${T2:-00:40:00}; tag=_smoke; sm=--smoke; set -- "$d" ;;
  full) tag=; sm=; t1=${T1:-}; t2=${T2:-03:00:00} ;;
  pretrain)
    d="$1"; u=$(updates "$d"); s1=spline6_unet_wide_r1116
    [ -e "$O/$d/$s1" ] && { echo "exists, not overwriting: $O/$d/$s1" >&2; exit 3; }
    sbatch --parsable --job-name="d2-$d-pre" --time=${T1:-03:30:00} ${AFTER:+--dependency=afterok:$AFTER} $log cluster/jean_zay/dense_graph_2d.slurm "$d" \
      --updates "$u" --run-name "$s1" --eval-every $((u / 6))
    exit 0 ;;
  pre)
    src="$1"; shift; ck="$O/$src/spline6_unet_wide_r1116/model.pt"; what=full; tag=; sm=; t1=${T1:-}; t2=${T2:-03:00:00}
    [ -n "${AFTER:-}" ] && dep="--dependency=afterok:$AFTER" || [ -e "$ck" ] || { echo "no source checkpoint $ck" >&2; exit 3; }
    init=(--init-from "$ck"); prefix="pre-${src%-simp2}_" ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
for d in "$@"; do
  if [ "$what" = full ]; then u1=$(updates "$d"); u2=7500; e1=$((u1 / 6)); e2=1500; t1=${T1:-$( [ "$u1" -ge 60000 ] && echo 08:00:00 || echo 04:00:00 )}; fi
  s1="${prefix}spline6_unet_wide${tag}_r1116"; s2="${prefix}traced_unet_wide${tag}_r1116"; jn="${prefix:+-${prefix%_}}"
  [ -e "$O/$d/$s1" ] && { echo "exists, not overwriting: $O/$d/$s1" >&2; exit 3; }
  j1=$(sbatch --parsable --job-name="d2-$d-s1$tag$jn" --time=$t1 $dep $log cluster/jean_zay/dense_graph_2d.slurm "$d" \
         "${init[@]}" $sm --updates "$u1" --run-name "$s1" --eval-every "$e1")
  j2=$(sbatch --parsable --job-name="d2-$d-s2$tag$jn" --time=$t2 --dependency=afterok:$j1 $log cluster/jean_zay/dense_graph_traced_2d.slurm "$d" \
         $sm --updates "$u2" --warmup-gt 0 --lr 3e-4 --init-from "$O/$d/$s1/model.pt" --run-name "$s2" --eval-every "$e2")
  j3=$(sbatch --parsable --job-name="d2-$d-ev$tag$jn" --time=${T3:-01:00:00} --dependency=afterok:$j2 $log cluster/jean_zay/dense_graph_traced_2d.slurm "$d" \
         $sm --evaluate-only --run-name "$s2" --flip-average --flip-average-edges --nms 5)
  echo "$d: stage 1 $j1 ($u1 updates) -> stage 2 $j2 ($u2) -> re-score $j3"
done
