#!/usr/bin/env bash
#SBATCH --job-name=goff-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/graph_offsets_20261203/logs/%x-%j.out
#SBATCH --error=experiments/graph_offsets_20261203/logs/%x-%j.err
# CPU check of the graph-partitioned long-range offsets (3 Dec 2026), staged runtime as check_node_ideas23_cpu.slurm.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES=
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${cmp_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
cmp_tmp="$SCRATCH/tmp/chk-$SLURM_JOB_ID"; mkdir -p "$cmp_tmp"; export TMPDIR="$cmp_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
for d in PARSE-simp2 IXI-simp2; do echo "## $d"; "$runtime_python" -u scripts/checks/check_graph_offsets_20261203.py $d; done
