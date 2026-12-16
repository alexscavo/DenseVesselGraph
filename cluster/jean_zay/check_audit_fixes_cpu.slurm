#!/usr/bin/env bash
#SBATCH --job-name=af-check
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=00:50:00
#SBATCH --output=experiments/audit_fixes_20261216/logs/%x-%j.out
#SBATCH --error=experiments/audit_fixes_20261216/logs/%x-%j.err
# Audit fixes (16 Dec 2026): unit checks, then the IXI / PARSE readouts on existing validation decodes with the
# pre-fix copies (old) and the current scripts (new); scripts/checks/check_audit_fixes_20261216.py.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/afc-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
C=scripts/checks/check_audit_fixes_20261216.py
"$PY" -W ignore -u $C unit
for m in old new; do echo "=== $(date +%T) $m"; "$PY" -W ignore -u $C compare --mode $m; done
"$PY" -W ignore -u $C report
echo "=== $(date +%T) done"
