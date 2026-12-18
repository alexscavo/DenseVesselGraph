#!/usr/bin/env bash
#SBATCH --job-name=tubetk-evalgt
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/tubetk_prep_20261217/logs/%x-%j.out
#SBATCH --error=experiments/tubetk_prep_20261217/logs/%x-%j.err
# TubeTK evaluation GT with / without zero-length contraction (17 Dec 2026; scripts/checks/check_tubetk_eval_gt_20261217.py).
# usage: sbatch check_tubetk_eval_gt_cpu.slurm <tag> [--only sub-NormalXXX ...]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/tke-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
tag="${1:?tag}"; shift
"$PY" -W ignore -u scripts/checks/check_tubetk_eval_gt_20261217.py --work "$SCRATCH/tmp/tubetk_evalgt_check_$tag" \
  --out "experiments/tubetk_prep_20261217/check_eval_gt_$tag.json" --workers 20 "$@"
echo "=== $(date +%T) done"
