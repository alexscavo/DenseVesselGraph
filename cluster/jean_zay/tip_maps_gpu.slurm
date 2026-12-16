#!/usr/bin/env bash
#SBATCH --job-name=tip-maps
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=experiments/tip_viz_20261203/logs/%x-%j.out
#SBATCH --error=experiments/tip_viz_20261203/logs/%x-%j.err
# Vessel-end figures (3 Dec 2026): fused heat / centreline / image maps + single-window heat at GT nodes for the
# validation volumes (scripts/tip_maps_20261203.py, frozen model, fuse step of fuse-and-decode unchanged).
# Environment block copied from direction1_gpu.slurm. usage: sbatch [--time ...] tip_maps_gpu.slurm <entry> <run> --out DIR --ref DIR --patch-t T [args]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/tipmaps-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$runtime_python" -u scripts/tip_maps_20261203.py "$@"
echo "done $(date -Is)"
