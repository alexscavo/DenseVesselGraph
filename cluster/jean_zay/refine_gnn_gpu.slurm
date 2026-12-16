#!/usr/bin/env bash
#SBATCH --job-name=refine-gnn
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Learned edge re-scoring, option 2 (30 Nov 2026): train the small graph network (with / without positional features) on
# holdout-split TRAINING volumes and re-score holdout + validation rows (scripts/refine_gnn_20261130.py). Torch only:
# module python, no staged runtime. usage (DenseVesselGraph root): sbatch ... <train feats> <val feats> <out dir> "<fit ids>" "<holdout ids>" [epochs]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=8 IDR_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/refine_gnn_20261130.py --train-features "$1" --val-features "$2" --out "$3" --fit $4 --holdout $5 --epochs "${6:-60}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "=== $(date -Is) done"
