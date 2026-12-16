#!/usr/bin/env bash
#SBATCH --job-name=parse-volcurve
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# PARSE validation volumes (30 Nov 2026): our node / edge / centreline / Curve scores for Trexplorer Super's trees and
# for our stitched graphs, paired over the 8 volumes (scripts/parse_volume_edges_20261130.py; base Python of the
# pytorch module, as the stitcher; one volume per worker, about 2 min each).
# usage (DenseVesselGraph root): sbatch cluster/jean_zay/parse_volume_edges_cpu.slurm [run, default traced_unet_wide_long_r1128]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
RUN="${1:-traced_unet_wide_long_r1128}"; E=PARSE-simp2
EXPORT=$SCRATCH/experiments/gnbm/stitching_20261112/spline_export_20261128/$E-$RUN
TRX=$SCRATCH/experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/parse_volume_edges_20261130.py --entry "$E" --export "$EXPORT" --trx "$TRX/val_compare_L500.pkl" \
    --check "experiments/stitching_20261112/$E-$RUN-overlap-nms5-flipavg-edges-splines.json" \
    --out "experiments/parse_dvg_20261123/volume_edges_val_$RUN.json"
echo "=== $(date -Is) done"
