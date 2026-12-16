#!/usr/bin/env bash
#SBATCH --job-name=parse-volcmp
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# PARSE validation volumes, our model against Trexplorer Super on Trexplorer's own point metric (28 Nov 2026):
#   1. stitch our whole-volume rows (stitch_splines_20261117.py: core, Hungarian 2 mm, cleaned at 2 mm; exact spline
#      edges) and export one B-spline graph per volume; also our own volume scores against our 2 mm volume GT;
#   2. score both models with get_score_nx against the same target graphs (scripts/parse_volume_points_20261128.py),
#      in the Trexplorer environment as paper_metrics.py.
# usage (DenseVesselGraph root): sbatch parse_volume_compare_cpu.slurm [run, default traced_unet_wide_long_r1128]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
RUN="${1:-traced_unet_wide_long_r1128}"; E=PARSE-simp2
R=$SCRATCH/experiments/gnbm/stitching_20261112
EXPORT="$R/spline_export_20261128/$E-$RUN"
TRX=$SCRATCH/experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) 1. stitching"
PYTHONNOUSERSITE=1 "$PY" -u scripts/stitch_splines_20261117.py "$E" "$RUN" \
    --rows-dir "$R/rows/$E-$RUN-nms5-flipavg-edges" --tag nms5-flipavg-edges --export "$EXPORT"
echo "=== $(date -Is) 2. Trexplorer point metric, both models"
cd /lustre/fswork/projects/rech/vnc/upz25mj/projects/Graph-Competitors/Trexplorer-Super
source jean_zay/env.sh
trap trx_cleanup EXIT
python -u "$DVG/scripts/parse_volume_points_20261128.py" --export "$EXPORT" --trx "$TRX/val_compare_L500.pkl" \
    --out "$DVG/experiments/parse_dvg_20261123/volume_compare_val_$RUN.json"
echo "=== $(date -Is) done"
