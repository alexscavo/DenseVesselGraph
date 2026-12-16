#!/usr/bin/env bash
#SBATCH --job-name=rad-dist
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/scale_norm_20261209/logs/%x-%j.out
#SBATCH --error=experiments/scale_norm_20261209/logs/%x-%j.err
# Radius distribution of every dataset's training GT (9 Dec 2026; scripts/radius_distribution_20261209.py). prepost:
# the SyntheticMRI sources are only on STORE, which cpu_p1 nodes cannot read. usage: sbatch ... <script args>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH"' EXIT
source cluster/jean_zay/env.sh
mkdir -p "$SCRATCH/tmp/rd-$SLURM_JOB_ID"; export TMPDIR="$SCRATCH/tmp/rd-$SLURM_JOB_ID"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
"$PY" -u scripts/radius_distribution_20261209.py "$@"
