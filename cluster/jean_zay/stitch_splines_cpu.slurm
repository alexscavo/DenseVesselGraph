#!/usr/bin/env bash
#SBATCH --job-name=stitch-splines
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=experiments/stitching_20261112/logs/%x-%j.out
#SBATCH --error=experiments/stitching_20261112/logs/%x-%j.err
# Volume stitching with exact B-spline edges vs the polyline stitcher (17 Nov 2026, CPU, saved full-grid rows)
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/spl-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
trap 'rm -rf -- "$probe_tmp"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=$SCRATCH/experiments/gnbm/stitching_20261112
for e in TopBrainCTA-simp2 BRAVA-simp2 IXI-simp2; do
    python -u scripts/stitch_splines_20261117.py "$e" traced_unet_wide_long_r1111 \
        --rows-dir "$R/rows/$e-traced_unet_wide_long_r1111-nms5-flipavg-edges" --tag nms5-flipavg-edges \
        --export "$R/spline_export_20261117/$e"
done
