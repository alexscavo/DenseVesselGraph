#!/usr/bin/env bash
#SBATCH --job-name=s1abl-dec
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
#SBATCH --output=experiments/stage1_ablations_20261214/logs/%x-%j.out
#SBATCH --error=experiments/stage1_ablations_20261214/logs/%x-%j.err
# Stage-1 ablations (14 Dec 2026): IXI-t1-iso0469 fuse-and-decode with the settings of the control's decode
# (bidir_eval_20261212/ixi_iso_sig, job 1766010; t3_ixi_decode_gpu.slurm DEC_IXI): sources_iso0469_20261211,
# --save-radius --bidirectional-edges, node thresholds 0.15-0.50; the 26 validation volumes and the 16 train16 volumes.
# usage: sbatch stage1_ablations_decode_gpu.slurm <run> <out dir> <smoke|full>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/s1abld-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
entry=IXI-t1-iso0469; run="$1"; dec="$2"; mode="${3:-full}"
ISO_SRC=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/sources_iso0469_20261211
GRID=(0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)
# train16 = the 16 training volumes of the control's decode (t3_ixi_decode_gpu.slurm TRAIN16 rule; listed in its log)
TRAIN16=(000000 000013 000024 000034 000045 000060 000069 000079 000093 000103 000112 000125 000135 000146 000157 000169)
DEC() {
  echo "=== $(date +%T) decode $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py "$entry" "$run" \
    --source-root "$ISO_SRC" --save-radius --bidirectional-edges --node-thresholds "${GRID[@]}" "$@"
}
if [ "$mode" = smoke ]; then
  DEC --split val --subjects 1 --check --out "$dec/val"
else
  DEC --split val --out "$dec/val"
  DEC --split train --patients "${TRAIN16[@]}" --out "$dec/train16"
fi
echo "=== $(date +%T) done"
