#!/usr/bin/env bash
#SBATCH --job-name=refine-select
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Learned edge re-scoring, option 2 (30 Nov 2026): thresholds on holdout TRAINING volumes, then paired validation scores
# (scripts/refine_select_score_20261130.py). usage (DenseVesselGraph root): sbatch ... <raw train rows> <raw val rows> <refined dir> <out json> <holdout patients...>
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/refine_select_score_20261130.py --raw-train "$1" --raw-val "$2" --refined "$3" --out "$4" --holdout "${@:5}"
echo "=== $(date -Is) done"
