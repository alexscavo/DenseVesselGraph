#!/usr/bin/env bash
#SBATCH --job-name=fdx-export
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
#SBATCH --output=experiments/fuse_decode_export_20261207/logs/%x-%j.out
#SBATCH --error=experiments/fuse_decode_export_20261207/logs/%x-%j.err
# B-spline export of fuse-and-decode graphs with the decoder's own controls, plus checks a-c (7 Dec 2026;
# scripts/fuse_decode_export_20261207.py). usage (DenseVesselGraph root): sbatch cluster/jean_zay/fuse_decode_export_cpu.slurm [script args]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/fuse_decode_export_20261207.py "$@"
echo "=== $(date -Is) done"
