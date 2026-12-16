#!/usr/bin/env bash
#SBATCH --job-name=t2-cache
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/t2pilot_20261210/logs/%x-%j.out
#SBATCH --error=experiments/t2pilot_20261210/logs/%x-%j.err
# T2 + thick-vessel pilot cache (10 Dec 2026; scripts/context_stream_20261210.py), staged runtime (pyvista-free import path
# of vessel_graph_tool; P.normalise imports torch). usage: sbatch t2pilot_cache_cpu.slurm smoke|full
#   smoke: first 2 patients into <cache>_smoke (a separate folder), for the CPU loader checks
#   full:  every patient of PARSE-t2pilot into <cache>, then the plan entry PARSE-t2pilot (plan.json backed up first)
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/t2c-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=experiments/t2pilot_20261210
OUT=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/t2pilot_cache_20261210
case "${1:?smoke|full}" in
  smoke) "$runtime_python" -u scripts/context_stream_20261210.py build --work $W --out-cache ${OUT}_smoke --workers 2 --limit 2 ;;
  full)  "$runtime_python" -u scripts/context_stream_20261210.py build --work $W --out-cache $OUT --workers 10
         "$runtime_python" -u scripts/context_stream_20261210.py plan --work $W --out-cache $OUT ;;
  *) echo "smoke|full" >&2; exit 2 ;;
esac
echo "=== $(date -Is) done"
