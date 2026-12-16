#!/usr/bin/env bash
#SBATCH --job-name=nr0-heat
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/node_recall_step0_20261215/logs/%x-%j.out
#SBATCH --error=experiments/node_recall_step0_20261215/logs/%x-%j.err
# Node-recall step 0 (15 Dec 2026, docs/research/node_recall_step0_20261215.md): heat dumps for D1 / D2.
# Fuse only (--maps-only --save-heat): the frozen models' flip-averaged node heat and every 5^3 NMS peak >= 0.02,
# with the decode settings of the reference decodes (IXI: bidir_eval_20261212/ixi_iso_sig = stage1_ablations
# control; PARSE: bidir_eval_20261212/parse_sig). Nodes and maps are a pure function of the fuse, so the saved peaks
# at score >= t equal the reference decodes' nodes at t (checked by the analysis script).
# usage: sbatch node_recall_heat_gpu.slurm <ixi|parse> <smoke|full>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/nr0h-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ds="${1:?ixi|parse}"; mode="${2:-full}"
OUT="$SCRATCH/experiments/gnbm/node_recall_step0_20261215/heat"
if [ "$ds" = ixi ]; then
  entry=IXI-t1-iso0469; run=traced_unet_wide_t1_iso_sig_r1211
  EXTRA=(--source-root /lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/sources_iso0469_20261211)
  TRAIN=(000000 000013 000024 000034 000045 000060 000069 000079 000093 000103 000112 000125 000135 000146 000157 000169)
  TRAIN_NAME=train16
else
  entry=PARSE-simp2; run=traced_unet_wide_t2_sig_r1210; EXTRA=()
  read -ra TRAIN <<< "$("$runtime_python" -c "import json; print(' '.join(json.load(open('experiments/thick_pilot_20261207/select.json'))['gate_patients']))")"
  TRAIN_NAME=gate
fi
DEC() {
  echo "=== $(date +%T) heat $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py "$entry" "$run" "${EXTRA[@]}" --maps-only --save-heat "$@"
}
if [ "$mode" = smoke ]; then
  DEC --split val --subjects 1 --out "$OUT/smoke/$ds/val"
else
  DEC --split val --out "$OUT/$ds/val"
  DEC --split train --patients "${TRAIN[@]}" --out "$OUT/$ds/$TRAIN_NAME"
fi
echo "=== $(date +%T) done"
