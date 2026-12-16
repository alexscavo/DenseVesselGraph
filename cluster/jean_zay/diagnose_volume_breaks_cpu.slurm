#!/usr/bin/env bash
#SBATCH --job-name=diag-breaks
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Where our stitched PARSE validation graphs break (30 Nov 2026; scripts/diagnose_volume_breaks_20261130.py). Diagnostic only.
# usage (DenseVesselGraph root): sbatch cluster/jean_zay/diagnose_volume_breaks_cpu.slurm [subjects, 0 = all]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; cd "$DVG"
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2; N="${1:-0}"
EXPORT=$SCRATCH/experiments/gnbm/stitching_20261112/spline_export_20261128/$E-$RUN
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) $(hostname)"
PYTHONNOUSERSITE=1 "$PY" -u scripts/diagnose_volume_breaks_20261130.py --entry "$E" --subjects "$N" --export "$EXPORT" \
    --rows-dir "$SCRATCH/experiments/gnbm/stitching_20261112/rows/$E-$RUN-nms5-flipavg-edges" \
    --trx "$SCRATCH/experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126/val_compare_L500.pkl" \
    --out "experiments/parse_dvg_20261123/volume_breaks_val_${RUN}$([ "$N" != 0 ] && echo "-n$N").json"
echo "=== $(date -Is) done"
