#!/usr/bin/env bash
#SBATCH --job-name=radius-cache
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=experiments/radius_v0_20261208/logs/%x-%j.out
#SBATCH --error=experiments/radius_v0_20261208/logs/%x-%j.err
# Radius head v0 data (8 Dec 2026): PARSE-simp2 targets + guide_radius_mm in a NEW cache folder, then the plan entry
# PARSE-simp2-radius (scripts/radius_cache_20261208.py). Nothing existing is modified. Smoke (1 patient, login node):
# 59 patches in 7 s, 0.6 GB, guide-to-sample distance <= 0.25 mm.
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
W=experiments/radius_v0_20261208
OUT=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/radius_cache_20261208
echo "=== $(date -Is) build"
"$PY" -u scripts/radius_cache_20261208.py build --work $W --out-cache $OUT --workers 16
echo "=== $(date -Is) plan"
"$PY" -u scripts/radius_cache_20261208.py plan --work $W --out-cache $OUT
echo "=== $(date -Is) done"
