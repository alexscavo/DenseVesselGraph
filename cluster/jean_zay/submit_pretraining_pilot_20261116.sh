#!/usr/bin/env bash
# Pretraining pilot E4-pilot (16 Nov 2026; docs/research/journal_plan_20261104.md). Run from the repo root.
# Sequential regime, no domain-adaptation head: stage 1 pretrained on a rendered source (scripts/render_graph_sources_20261116.py,
# entry <Source>-simp2), then the target recipe of the reference run on a BRAVA budget entry, identical for every arm except
# --init-from: stage 1 = 100 epochs capped at 60k updates (b05 5.2k, b25 27.1k, full 60k; lr 1e-3), stage 2 = 7.5k updates,
# lr 3e-4, warm start from stage 1 (as submit_backbones_long_20261111.sh), then re-scored with the adopted decoding
# (--evaluate-only --flip-average --flip-average-edges --nms 5). Scratch at 100% = the existing reference
# spline6_unet_wide_long_r1111 -> traced_unet_wide_long_r1111 (same recipe, already re-scored).
# The pretraining run itself: 100 epochs capped at 60k updates on the source (12.5k plant patches -> 60k).
#
# usage: submit_pretraining_pilot_20261116.sh smoke <source entry>                 (pretrain smoke -> fine-tune smoke -> stage-2 smoke)
#        submit_pretraining_pilot_20261116.sh pretrain <source entry>              (prints the job id; AFTER=<source build job>)
#        submit_pretraining_pilot_20261116.sh target <arm> <budget entry>...       (arm: scratch, or a source entry; AFTER=<pretrain job>)
set -euo pipefail
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
LOGS=experiments/pretraining_pilot_20261116/logs
mkdir -p "$LOGS"
log="--output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err"
updates() { case "$1" in *-b05) echo 5200 ;; *-b25) echo 27100 ;; *) echo 60000 ;; esac; }
wall1() { case "$1" in 5200) echo 01:00:00 ;; 27100) echo 02:45:00 ;; *) echo 05:30:00 ;; esac; }
short() { echo "$1" | sed 's/-simp2//; s/BRAVA/B/'; }
what="$1"; shift
case "$what" in
  smoke)
    src="$1"
    p=$(sbatch --parsable --job-name="pp-smoke-pre" --time=00:30:00 $log cluster/jean_zay/dense_graph.slurm "$src" \
          --smoke --updates 200 --run-name pilot_pretrain_smoke_r1116)
    f=$(sbatch --parsable --job-name="pp-smoke-ft" --time=00:30:00 --dependency=afterok:$p $log cluster/jean_zay/dense_graph.slurm BRAVA-simp2-b05 \
          --smoke --updates 200 --init-from "$O/$src/pilot_pretrain_smoke_r1116/model.pt" --run-name pilot_smoke_s1_r1116)
    t=$(sbatch --parsable --job-name="pp-smoke-s2" --time=00:30:00 --dependency=afterok:$f $log cluster/jean_zay/dense_graph_traced.slurm BRAVA-simp2-b05 \
          --smoke --updates 200 --warmup-gt 0 --lr 3e-4 --init-from "$O/BRAVA-simp2-b05/pilot_smoke_s1_r1116/model.pt" --run-name pilot_smoke_traced_r1116)
    echo "smoke: pretrain $p -> fine-tune $f -> stage 2 $t" ;;
  pretrain)
    src="$1"; name=pilot_pretrain_r1116
    [ -e "$O/$src/$name" ] && { echo "exists, not overwriting: $O/$src/$name" >&2; exit 3; }
    sbatch --parsable --job-name="pp-pre-$src" --time=05:30:00 ${AFTER:+--dependency=afterok:$AFTER} $log cluster/jean_zay/dense_graph.slurm "$src" \
      --updates 60000 --run-name "$name" --eval-every 10000 ;;
  target)
    arm="$1"; shift
    if [ "$arm" = scratch ]; then init=(); tag=scratch; dep=""
    else init=(--init-from "$O/$arm/pilot_pretrain_r1116/model.pt"); tag=$(echo "${arm%%-*}" | tr 'A-Z' 'a-z'); dep="${AFTER:+--dependency=afterok:$AFTER}"; fi
    for d in "$@"; do
      u=$(updates "$d"); s1="pilot_${tag}_s1_r1116"; s2="pilot_${tag}_traced_r1116"
      [ -e "$O/$d/$s1" ] && { echo "exists, not overwriting: $O/$d/$s1" >&2; exit 3; }
      j1=$(sbatch --parsable --job-name="pp-$(short "$d")-$tag-s1" --time=$(wall1 $u) $dep $log cluster/jean_zay/dense_graph.slurm "$d" \
             "${init[@]}" --updates "$u" --run-name "$s1" --eval-every $((u / 6)))
      j2=$(sbatch --parsable --job-name="pp-$(short "$d")-$tag-s2" --time=02:20:00 --dependency=afterok:$j1 $log cluster/jean_zay/dense_graph_traced.slurm "$d" \
             --updates 7500 --warmup-gt 0 --lr 3e-4 --init-from "$O/$d/$s1/model.pt" --run-name "$s2" --eval-every 1500)
      j3=$(sbatch --parsable --job-name="pp-$(short "$d")-$tag-ev" --time=00:30:00 --dependency=afterok:$j2 $log cluster/jean_zay/dense_graph_traced.slurm "$d" \
             --evaluate-only --run-name "$s2" --flip-average --flip-average-edges --nms 5)
      echo "$d $tag: stage 1 $j1 ($u updates) -> stage 2 $j2 -> re-score $j3"
    done ;;
  *) echo "unknown: $what" >&2; exit 2 ;;
esac
