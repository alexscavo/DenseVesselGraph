#!/usr/bin/env bash
#SBATCH --job-name=fh-select
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Learned patch-graph fusion head, step 4: thresholds on the training holdout, then validation (2 Dec 2026; scripts/fusion_head_select_20261202.py).
# usage (DenseVesselGraph root): sbatch cluster/jean_zay/fusion_head_select_cpu.slurm [script args]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/fusion_head_select_20261202.py "$@"
echo "=== $(date -Is) done"
