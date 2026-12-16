#!/usr/bin/env bash
#SBATCH --job-name=nr0-d1d2
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/node_recall_step0_20261215/logs/%x-%j.out
#SBATCH --error=experiments/node_recall_step0_20261215/logs/%x-%j.err
# Node-recall step 0 (15 Dec 2026): D1 + D2 analysis (scripts/node_recall_step0_20261215.py) on the heat dumps.
# usage: sbatch node_recall_d1d2_cpu.slurm <ixi|parse> <split> [<split> ...]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/nr0a-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
ds="${1:?ixi|parse}"; shift
workers=16; [ "$ds" = parse ] && workers=8
for split in "$@"; do
  echo "=== $(date +%T) $ds $split"
  "$PY" -W ignore -u scripts/node_recall_step0_20261215.py "$ds" --split "$split" --workers "$workers"
done
echo "=== $(date +%T) done"
