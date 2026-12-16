#!/usr/bin/env bash
#SBATCH --job-name=pu-vessel-check
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/node_literature_20261126/logs/%x-%j.out
#SBATCH --error=experiments/node_literature_20261126/logs/%x-%j.err
# Check before idea 1 of docs/research/node_literature_20261126.md (26 Nov 2026): do the false node detections on the
# training monitor sit on vessel the GT does not label? Run from the repo root.
#   sbatch cluster/jean_zay/pu_vessel_check_20261126.slurm smoke    (IXI-simp2, 16 patches)
#   sbatch cluster/jean_zay/pu_vessel_check_20261126.slurm          (IXI-simp2, BRAVA-simp2, TopBrainCTA-simp2)
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/pu-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "${1:-}" = smoke ]; then
  "$runtime_python" -u scripts/pu_vessel_check_20261126.py IXI-simp2 --smoke
else
  for e in IXI-simp2 BRAVA-simp2 TopBrainCTA-simp2; do
    echo "=== $(date +%T) $e"
    "$runtime_python" -u scripts/pu_vessel_check_20261126.py "$e"
  done
fi
echo "=== $(date +%T) done"
