#!/usr/bin/env bash
#SBATCH --job-name=stitch-rows
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/stitching_20261112/logs/%x-%j.out
#SBATCH --error=experiments/stitching_20261112/logs/%x-%j.err
# Whole-volume rows stitched and scored (scripts/stitch_volume_20261112.py --rows-dir), CPU, module python (the fsn1 venv
# is purged; 28 Nov). One call per argument string: sbatch stitch_rows_cpu.slurm "<args 1>" ["<args 2>" ...]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONNOUSERSITE=1 PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128
for args in "$@"; do
    echo "=== $(date -Is) $args"
    eval "\"$PY\" -u scripts/stitch_volume_20261112.py $args"
done
echo "=== $(date -Is) done"
