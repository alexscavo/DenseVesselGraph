#!/usr/bin/env bash
#SBATCH --job-name=tip-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/graph_offsets_20261203/logs/%x-%j.out
#SBATCH --error=experiments/graph_offsets_20261203/logs/%x-%j.err
# Test 1 of the tip_graph offset plan + the earlier default-path checks (4 Dec 2026), staged runtime.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES=
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${cmp_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
cmp_tmp="$SCRATCH/tmp/chk-$SLURM_JOB_ID"; mkdir -p "$cmp_tmp"; export TMPDIR="$cmp_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
"$runtime_python" -u scripts/checks/check_tip_offsets_20261204.py && "$runtime_python" -u scripts/checks/check_graph_offsets_20261203.py PARSE-simp2
