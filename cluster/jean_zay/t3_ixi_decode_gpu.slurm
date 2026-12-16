#!/usr/bin/env bash
#SBATCH --job-name=t3-ixi-dec
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/t3_aug_20261212/logs/%x-%j.out
#SBATCH --error=experiments/t3_aug_20261212/logs/%x-%j.err
# Track A (T3) IXI + TopBrain MRA fuse-and-decode (--save-radius --bidirectional-edges).
# usage:
#   sbatch t3_ixi_decode_gpu.slurm smoke      <entry> <run> <dec_root>
#   sbatch t3_ixi_decode_gpu.slurm full       <entry> <run> <dec_root> <tb_out_root>
#   sbatch t3_ixi_decode_gpu.slurm iso_sig_tb <entry> <run> <tb_out_root>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/t3id-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mode="${1:?smoke|full|iso_sig_tb}"; entry="$2"; run="$3"
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
RJ="$SCRATCH/experiments/gnbm/t3_aug_20261212/radius_joint"
ISO_SRC=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/sources_iso0469_20261211
GRID=(0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)

TB_PIDS="000000 000001 000004 000005 000006 000007 000009 000010 000015 000016 000017 000020 000021 000022 000024"
TB_NAT=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/mr
TB_0332=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrainMRA_t4v2_iso0332_20261212
TB_0469=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrainMRA_t4v2_iso0469_20261209

TRAIN16=$("$runtime_python" -c "
import csv, json, numpy as np
plan = json.load(open('experiments/multidataset_continuous/plan.json'))['datasets']['IXI-simp2']
idx = {r['sample_id']: r['patient_id'] for r in csv.DictReader(open('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/transfer_splines_k8_loops_20261105/patch_index.csv'))}
pids = sorted({idx[s] for s in plan['train_ids']})
sel = [pids[i] for i in np.linspace(0, len(pids) - 1, 16, dtype=int)]
print(' '.join(sel))
")

DEC_IXI() {
  echo "=== $(date +%T) IXI decode $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py "$entry" "$run" \
    --source-root "$ISO_SRC" --save-radius --bidirectional-edges --node-thresholds "${GRID[@]}" "$@"
}

DEC_TB() {
  local tb_out="$1"
  mkdir -p "$O/TopBrainMRA-simp2"
  ln -sfn "$O/$entry/$run" "$O/TopBrainMRA-simp2/$run"
  for tag_src in "tb_native=$TB_NAT" "tb_iso0332=$TB_0332" "tb_iso0469=$TB_0469"; do
    tag="${tag_src%%=*}"; tb_src="${tag_src#*=}"
    echo "=== $(date +%T) TopBrain MRA $tag ($run)"
    "$runtime_python" -u scripts/direction1_volume_decode_20261202.py TopBrainMRA-simp2 "$run" \
      --split train --patients $TB_PIDS --node-thresholds "${GRID[@]}" \
      --normalization legacy_mad_clip_v1_nonzero --save-radius --bidirectional-edges \
      --source-root "$tb_src" --out "$tb_out/$tag"
  done
}

case "$mode" in
  smoke)
    dec="$4"
    DEC_IXI --split val --subjects 1 --check --out "$dec/val"
    ;;
  full)
    dec="$4"; tb_out="$5"
    DEC_IXI --split val --out "$dec/val"
    DEC_IXI --split train --patients $TRAIN16 --out "$dec/train16"
    echo "=== $(date +%T) joint radius head on validation patches"
    if [ ! -e "$RJ/ixi_t3_aug/radius_eval.json" ]; then
      "$runtime_python" -u scripts/radius_head_20261208.py --joint --frozen "$O/$entry/$run" --entry "$entry" --output "$RJ/ixi_t3_aug"
    fi
    DEC_TB "$tb_out"
    ;;
  iso_sig_tb)
    tb_out="$4"
    DEC_TB "$tb_out"
    ;;
  *)
    echo "unknown mode: $mode" >&2; exit 2 ;;
esac
echo "=== $(date +%T) done"
