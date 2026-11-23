#!/usr/bin/env bash
#SBATCH --job-name=selection-diag
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/selection_diagnosis_20261117/logs/%x-%j.out
#SBATCH --error=experiments/selection_diagnosis_20261117/logs/%x-%j.err
# False-edge classes and a greedy redundancy-pruning rule on the adopted model (17 Nov 2026, CPU, saved rows)
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/sel-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
trap 'rm -rf -- "$probe_tmp"' EXIT
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for e in TopBrainCTA-simp2 IXI-simp2 BRAVA-simp2; do
    python -u scripts/selection_diagnosis_20261117.py "$e" traced_unet_wide_long_r1111 --workers 8
done
