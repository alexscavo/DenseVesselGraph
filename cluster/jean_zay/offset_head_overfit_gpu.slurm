#!/usr/bin/env bash
#SBATCH --job-name=ohfit
#SBATCH --time=00:30:00
#SBATCH --output=experiments/graph_offsets_20261203/logs/%x-%j.out
#SBATCH --error=experiments/graph_offsets_20261203/logs/%x-%j.err
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
# Offset-head overfit diagnostic (3 Dec 2026 evening), staged GPU runtime as direction1_gpu.slurm. usage: sbatch ... "ENTRY RUN" ...

set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/ohfit-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for r in "$@"; do "$runtime_python" -u scripts/checks/offset_head_overfit_20261203.py $r; done
echo "done $(date -Is)"
