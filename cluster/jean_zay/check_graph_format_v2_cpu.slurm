#!/usr/bin/env bash
#SBATCH --job-name=gfmt-v2-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/graph_format_v2_20261207/logs/%x-%j.out
#SBATCH --error=/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/graph_format_v2_20261207/logs/%x-%j.err
# Checks a-d of the densevesselgraph/2 implementation (7 Dec 2026): scripts/checks/check_graph_format_v2_20261207.py.
# Staged runtime as check_tip_offsets_cpu.slurm. Outputs: $SCRATCH/experiments/gnbm/graph_format_v2_20261207/job-<id>/.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES=
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${cmp_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
cmp_tmp="$SCRATCH/tmp/chk-$SLURM_JOB_ID"; mkdir -p "$cmp_tmp"; export TMPDIR="$cmp_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
"$runtime_python" -u scripts/checks/check_graph_format_v2_20261207.py "$SCRATCH/experiments/gnbm/graph_format_v2_20261207/job-$SLURM_JOB_ID" "$@"
