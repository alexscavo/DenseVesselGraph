#!/usr/bin/env bash
#SBATCH --job-name=radius-where
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/radius_v0_20261208/logs/%x-%j.out
#SBATCH --error=experiments/radius_v0_20261208/logs/%x-%j.err
# Radius head v0, page v2 data (8 Dec 2026): image-space saliency, channel attribution and ablations on validation patches
# (scripts/radius_viz_data_20261208.py; descriptive only). Environment block copied from radius_head_20261208.slurm.
# usage: sbatch [--time=..] radius_viz_data_20261208.slurm [--smoke]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/rv-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "=== $(date +%T) radius where $*"
"$runtime_python" -u scripts/radius_viz_where_20261208.py --output "$SCRATCH/experiments/gnbm/radius_v0_20261208/viz" \
  --small-output experiments/radius_v0_20261208/viz --workers 10 "$@"
echo "=== $(date +%T) done"
