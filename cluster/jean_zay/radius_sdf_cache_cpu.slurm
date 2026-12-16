#!/usr/bin/env bash
#SBATCH --job-name=radius-sdf
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/radius_v0_20261208/logs/%x-%j.out
#SBATCH --error=experiments/radius_v0_20261208/logs/%x-%j.err
# Radius v1 data (8 Dec 2026): truncated signed distance to the vessel wall per PARSE-simp2-radius patch, from the full-
# volume segmentation (scripts/radius_sdf_cache_20261208.py) into radius_cache_20261208/<split>/sdf/. Smoke (1 patient,
# login node): 59 patches, crop == patch seg, -SDF = GT radius at the guide points (median difference 0.00 voxel).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
"$PY" -u scripts/radius_sdf_cache_20261208.py --work experiments/radius_v0_20261208 --workers 38
