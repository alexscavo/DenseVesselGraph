#!/usr/bin/env bash
#SBATCH --job-name=onboard-inspect
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/onboard_20261212/logs/%x-%j.out
#SBATCH --error=experiments/onboard_20261212/logs/%x-%j.err
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
mkdir -p "$SCRATCH/tmp/oi-$SLURM_JOB_ID"; export TMPDIR="$SCRATCH/tmp/oi-$SLURM_JOB_ID"
trap 'rm -rf -- "$TMPDIR"' EXIT
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true
"$PY" -u experiments/onboard_20261212/inspect_store_and_scratch.py
