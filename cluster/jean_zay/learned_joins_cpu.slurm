#!/usr/bin/env bash
#SBATCH --job-name=learned-joins
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Learned seam joins (1 Dec 2026): candidates, GT ceiling, classifier on training volumes, paired validation scores
# (scripts/learned_joins_20261201.py). usage (DenseVesselGraph root):
#   sbatch [--time=..] learned_joins_cpu.slurm <train rows> <val rows> <out json> "<fit ids>" "<holdout ids>" [val ids...]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
VAL=(); [ $# -gt 5 ] && VAL=(--val "${@:6}")
PYTHONNOUSERSITE=1 "$PY" -u scripts/learned_joins_20261201.py --train-rows "$1" --val-rows "$2" --out "$3" --fit $4 --holdout $5 ${SEARCH:+--search $SEARCH} "${VAL[@]}"
echo "=== $(date -Is) done"
