#!/usr/bin/env bash
#SBATCH --job-name=radius-sdf-read
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=experiments/radius_label_20261209/logs/%x-%j.out
#SBATCH --error=experiments/radius_label_20261209/logs/%x-%j.err
# SDF channel readout at the GT centreline (9 Dec 2026; scripts/radius_sdf_readout_20261209.py). Smoke (16 patches per
# split) first, then the full monitor_train + validation readout of the v1 sdf model.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/rsr-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN="${RUN:-$SCRATCH/experiments/gnbm/dense_graph_20261030/PARSE-simp2-radius/traced_unet_wide_long_fc33_sdf_r1208}"; EXTRA=(${EXTRA:-}); TAG="${TAG:-}"
O=experiments/radius_label_20261209
echo "=== $(date +%T) smoke"
"$runtime_python" -u scripts/radius_sdf_readout_20261209.py --run "$RUN" --out "$O/sdf_readout${TAG}_smoke.json" --limit 16 --workers 10 "${EXTRA[@]}"
echo "=== $(date +%T) full"
"$runtime_python" -u scripts/radius_sdf_readout_20261209.py --run "$RUN" --out "$O/sdf_readout${TAG}.json" --workers 10 "${EXTRA[@]}"
echo "=== $(date +%T) done"
