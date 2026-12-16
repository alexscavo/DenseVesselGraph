#!/usr/bin/env bash
#SBATCH --job-name=ef-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=experiments/end_fixes_20261215/logs/%x-%j.out
#SBATCH --error=experiments/end_fixes_20261215/logs/%x-%j.err
# CPU checks of --node-classes (A) / --centreline-loss tversky_ds (B) (15 Dec 2026; scripts/checks/check_end_fixes_20261215.py):
# units, old vs new trainers on the default path (both stages, bit-identical), A / B / AB smoke runs of both stages.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${chk_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
chk_tmp="$SCRATCH/tmp/efchk-$SLURM_JOB_ID"; mkdir -p "$chk_tmp"; export TMPDIR="$chk_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
W=experiments/end_fixes_20261215
R="$W/check_end_fixes_20261215.json"
C="$chk_tmp/outputs"; mkdir -p "$C"
CHK=scripts/checks/check_end_fixes_20261215.py
run() { echo "=== $(date -Is) $*"; "$runtime_python" -u $CHK "$@"; }
run units --report "$R"
run train --stage 1 --side old --out "$C/s1_old"
run train --stage 1 --side new --out "$C/s1_new"
run train --stage 2 --side old --out "$C/s2_old"
run train --stage 2 --side new --out "$C/s2_new"
for f in A B AB; do
  run train --stage 1 --side new --flags $f --out "$C/s1_$f"
  run train --stage 2 --side new --flags $f --out "$C/s2_$f" --init "$C/s1_$f/IXI-t1-iso0469/chk/model.pt"
done
run compare --out "$C" --report "$R"
echo "=== $(date -Is) ALL CHECKS PASSED"
