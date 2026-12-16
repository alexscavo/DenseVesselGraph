#!/usr/bin/env bash
#SBATCH --job-name=graph-viz
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=experiments/graph_viz_20261214/logs/%x-%j.out
#SBATCH --error=experiments/graph_viz_20261214/logs/%x-%j.err
# Viewer files through the official chain (14 Dec 2026; user: the viz must come from the converter, not a side script):
#   decode (--save-controls --save-radius --bidirectional-edges, the locked runs' settings)
#   -> fuse_decode_export_20261207.py: densevesselgraph/2 hub .json = the scored graph (traced-only, 2 mm cleaning),
#      checks a (same decode as this week's, --frozen) and c (--gt: scores = graph_d1)
#   -> vessel_graph_tool.py: GT import (IXI radius = native-seg EDT ridge, as training / scorer), compare -> pred .vtp
#      (nodes + edges + radius + error vs GT), vtp -> GT .vtp. Both LPS ASCII (Slicer, NiiVue).
# Subjects: PARSE 000247 (locked PARSE-simp2 traced_unet_wide_t2_sig_r1210, 0.2 / 0.5) and IXI 000019 (locked
# IXI-t1-iso0469 traced_unet_wide_t1_iso_sig_r1211, 0.25 / 0.85; the median validation subject by edge F1).
# usage (DenseVesselGraph root): sbatch cluster/jean_zay/graph_viz_gpu_20261214.slurm
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/gviz-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

G=/lustre/fsn1/projects/rech/vnc/upz25mj
D="$SCRATCH/experiments/gnbm/graph_viz_20261214/decode"
W=experiments/graph_viz_20261214
PS="$G/datasets/PARSE2022_dvg_20261123/sources"
ISO="$G/datasets/IXI/sources_iso0469_20261211"
NAT="$G/datasets/IXI/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_restored_20261209"
VGT="$PY -u scripts/vessel_graph_tool.py"

echo "=== $(date +%T) decode PARSE 000247"
$PY -u scripts/direction1_volume_decode_20261202.py PARSE-simp2 traced_unet_wide_t2_sig_r1210 --split val --patients 000247 \
  --node-thresholds 0.2 --save-radius --bidirectional-edges --save-controls --out "$D/parse"
echo "=== $(date +%T) decode IXI 000019"
$PY -u scripts/direction1_volume_decode_20261202.py IXI-t1-iso0469 traced_unet_wide_t1_iso_sig_r1211 --source-root "$ISO" --split val \
  --patients 000019 --node-thresholds 0.25 --save-radius --bidirectional-edges --save-controls --out "$D/ixi"

echo "=== $(date +%T) hub export (checks a, c)"
$PY -u scripts/fuse_decode_export_20261207.py PARSE-simp2 --decode "$D/parse" --frozen "$SCRATCH/experiments/gnbm/bidir_eval_20261212/parse_sig/val" \
  --gt --patients 000247 --node-t 0.2 --edge-t 0.5 --out "$W/parse_000247" --summary "$W/parse_000247/export_check.json"
$PY -u scripts/fuse_decode_export_20261207.py IXI-t1-iso0469 --decode "$D/ixi" --source-root "$ISO" \
  --frozen "$SCRATCH/experiments/gnbm/stage1_ablations_20261214/decode/control/val" \
  --gt --patients 000019 --node-t 0.25 --edge-t 0.85 --out "$W/ixi_000019" --summary "$W/ixi_000019/export_check.json"

echo "=== $(date +%T) GT import"
$VGT import-source "$PS/graphs/adaptive/000247" --image "$PS/seg/000247.nii.gz" --dataset PARSE-simp2 --subject 000247 \
  --out "$W/parse_000247/gt-000247.json"
$VGT import-source "$ISO/graphs/adaptive/000019" --image "$ISO/seg/000019.nii.gz" --radius-from-seg "$NAT/seg/000019.nii.gz" \
  --dataset IXI-t1-iso0469 --subject 000019 --out "$W/ixi_000019/gt-000019.json"

echo "=== $(date +%T) viewer files"
for x in parse_000247:PARSE-simp2-000247:000247 ixi_000019:IXI-t1-iso0469-000019:000019; do
  IFS=: read -r tag hub pid <<< "$x"
  $VGT validate "$W/$tag/$hub.json"
  $VGT compare "$W/$tag/$hub.json" --ref "$W/$tag/gt-$pid.json" --lps --out "$W/$tag/${tag}_pred.vtp" --summary "$W/$tag/${tag}_pred_vs_gt.json"
  $VGT vtp "$W/$tag/gt-$pid.json" --lps --out "$W/$tag/${tag}_gt.vtp"
done
ln -sfn "$PS/raw/000247.nii.gz" "$W/parse_000247/parse_000247_raw.nii.gz"
ln -sfn "$PS/seg/000247.nii.gz" "$W/parse_000247/parse_000247_seg.nii.gz"
ln -sfn "$ISO/raw/000019.nii.gz" "$W/ixi_000019/ixi_000019_raw_iso0469.nii.gz"
ln -sfn "$ISO/seg/000019.nii.gz" "$W/ixi_000019/ixi_000019_seg_iso0469.nii.gz"
echo "=== $(date +%T) done"
