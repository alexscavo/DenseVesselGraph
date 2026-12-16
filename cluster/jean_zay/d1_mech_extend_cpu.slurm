#!/usr/bin/env bash
#SBATCH --job-name=d1-mech-ext
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost,cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Diagnostic only (3 Dec 2026): mechanical centreline extension (Q4) + undrawn twig map coverage (Q2).
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
[ -f scripts/d1_mech_extend_20261203.py ] || cd "$SLURM_SUBMIT_DIR/DenseVesselGraph" 2>/dev/null || cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/d1_mech_extend_20261203.py "$@"
echo "=== $(date -Is) done"
