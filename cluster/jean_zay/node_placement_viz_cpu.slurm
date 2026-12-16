#!/usr/bin/env bash
#SBATCH --job-name=node-place-viz
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost,cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Diagnostic data-visualization asset generator for node placement on PARSE & IXI (3 Dec 2026, CPU).
# usage (from DenseVesselGraph root): sbatch cluster/jean_zay/node_placement_viz_cpu.slurm [--smoke]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
NCPU="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS="$NCPU" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$NCPU" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
[ -f scripts/node_placement_viz_20261203.py ] || cd "$SLURM_SUBMIT_DIR/DenseVesselGraph" 2>/dev/null || cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname) cpus=$NCPU"
PYTHONNOUSERSITE=1 "$PY" -u scripts/node_placement_viz_20261203.py "$@"
echo "=== $(date -Is) done"
