#!/usr/bin/env bash
#SBATCH --job-name=ctx-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/t2pilot_20261210/logs/%x-%j.out
#SBATCH --error=experiments/t2pilot_20261210/logs/%x-%j.err
# CPU checks of the T2 context stream (10 Dec 2026; scripts/checks/check_context_stream_20261210.py), staged runtime:
# old code vs current code on the default path (bit-identical), then the context-stream unit checks.
# usage: sbatch check_context_stream_cpu.slurm [T2 CACHE DIR for the loader checks]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${chk_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
chk_tmp="$SCRATCH/tmp/ctxchk-$SLURM_JOB_ID"; mkdir -p "$chk_tmp"; export TMPDIR="$chk_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
W=experiments/t2pilot_20261210
cache=(); tag=nocache; [ -n "${1:-}" ] && { cache=(--cache "$1"); tag=$(basename "$1"); }
C="$chk_tmp/outputs"; mkdir -p "$C"
echo "=== $(date -Is) old code"
"$runtime_python" -u scripts/checks/check_context_stream_20261210.py --side old --out "$C/old.pt" "${cache[@]}"
echo "=== $(date -Is) new code"
"$runtime_python" -u scripts/checks/check_context_stream_20261210.py --side new --out "$C/new.pt" "${cache[@]}" --report "$W/check_context_stream_${tag}.json"
echo "=== $(date -Is) compare"
"$runtime_python" -u scripts/checks/check_context_stream_20261210.py --compare "$C/old.pt" "$C/new.pt" --report "$W/check_context_stream_${tag}.json"
echo "=== $(date -Is) ALL CHECKS PASSED"
