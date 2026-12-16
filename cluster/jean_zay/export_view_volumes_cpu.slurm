#!/usr/bin/env bash
#SBATCH --job-name=view-export
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Display geometry of PARSE validation volumes for the comparison page (30 Nov 2026; scripts/export_view_volumes_20261130.py).
# usage (DenseVesselGraph root): sbatch cluster/jean_zay/export_view_volumes_cpu.slurm <patient> ...
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR"
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
PYTHONNOUSERSITE=1 "$PY" -u scripts/export_view_volumes_20261130.py "$@" --entry "$E" \
    --export "$SCRATCH/experiments/gnbm/stitching_20261112/spline_export_20261128/$E-$RUN" \
    --trx "$SCRATCH/experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126/val_compare_L500.pkl" \
    --scores "experiments/parse_dvg_20261123/volume_edges_val_$RUN.json" --out experiments/parse_dvg_20261123/view_volumes
echo "=== $(date -Is) done"
