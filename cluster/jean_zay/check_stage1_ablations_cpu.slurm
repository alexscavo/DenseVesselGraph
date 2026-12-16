#!/usr/bin/env bash
#SBATCH --job-name=s1abl-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=experiments/stage1_ablations_20261214/logs/%x-%j.out
#SBATCH --error=experiments/stage1_ablations_20261214/logs/%x-%j.err
# CPU checks of --warmup-knn-only / --warm-start-carry-heads (14 Dec 2026; scripts/checks/check_stage1_ablations_20261214.py),
# staged runtime: old trainer vs current trainer on the default path (bit-identical), the flag runs, unit checks.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${chk_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
chk_tmp="$SCRATCH/tmp/s1chk-$SLURM_JOB_ID"; mkdir -p "$chk_tmp"; export TMPDIR="$chk_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
W=experiments/stage1_ablations_20261214
R="$W/check_stage1_ablations_20261214.json"
C="$chk_tmp/outputs"; mkdir -p "$C"
CHK=scripts/checks/check_stage1_ablations_20261214.py
echo "=== $(date -Is) units"
"$runtime_python" -u $CHK units --report "$R"
echo "=== $(date -Is) old code, default path"
"$runtime_python" -u $CHK train --side old --out "$C/old"
echo "=== $(date -Is) new code, default path"
"$runtime_python" -u $CHK train --side new --out "$C/new"
echo "=== $(date -Is) new code, --warmup-knn-only"
"$runtime_python" -u $CHK train --side new --out "$C/knn" --warmup-knn-only
echo "=== $(date -Is) compare"
"$runtime_python" -u $CHK compare "$C/old" "$C/new" "$C/knn" --report "$R"
echo "=== $(date -Is) ALL CHECKS PASSED"
