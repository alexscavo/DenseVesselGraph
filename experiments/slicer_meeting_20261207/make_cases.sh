#!/usr/bin/env bash
# Slicer cases for the meeting (7 Dec 2026): median-edge-F1 validation volume of PARSE and IXI at the frozen point.
set -eo pipefail
T=scripts/vessel_graph_tool.py
D=$SCRATCH/experiments/gnbm/stitching_20261112/fuse_decode_export_20261207
O=experiments/slicer_meeting_20261207
P=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources
I=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_20261105
for case in "parse 000247 PARSE-simp2 $P" "ixi 000071 IXI-simp2 $I"; do
  set -- $case; tag=$1; s=$2; e=$3; src=$4; dir=$O/${tag}_$s; mkdir -p $dir
  [ -n "$ONLY" ] && [ "$tag" != "$ONLY" ] && continue
  cp $D/$e/val/export/$e-$s.json $dir/${tag}_${s}_prediction.json
  $PY $T import-source $src/graphs/adaptive/$s --simplify 2.0 --image $src/seg/$s.nii.gz --out $dir/${tag}_${s}_gt_2mm.json
  for g in prediction gt_2mm; do
    $PY $T validate $dir/${tag}_${s}_$g.json
    $PY $T vtp $dir/${tag}_${s}_$g.json --lps --spacing 0.3 --out $dir/${tag}_${s}_$g.vtp
    $PY $T info $dir/${tag}_${s}_$g.json
  done
done
