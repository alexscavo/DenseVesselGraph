#!/usr/bin/env bash
#SBATCH --job-name=radius-cache-ixi
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=experiments/radius_ixi_20261209/logs/%x-%j.out
#SBATCH --error=experiments/radius_ixi_20261209/logs/%x-%j.err
# IXI radius cache (9 Dec 2026; scripts/radius_cache_ixi_20261209.py): smoke (2 patients, separate folder), then the
# full build and the plan entry IXI-simp2-radius.
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
W=experiments/radius_ixi_20261209
OUT=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/radius_cache_20261209
echo "=== $(date -Is) smoke"
"$PY" -u scripts/radius_cache_ixi_20261209.py build --work $W --out-cache ${OUT}_smoke --workers 2 --limit 2
echo "=== $(date -Is) build"
"$PY" -u scripts/radius_cache_ixi_20261209.py build --work $W --out-cache $OUT --workers 16
echo "=== $(date -Is) plan"
"$PY" -u scripts/radius_cache_ixi_20261209.py plan --work $W --out-cache $OUT
echo "=== $(date -Is) done"
