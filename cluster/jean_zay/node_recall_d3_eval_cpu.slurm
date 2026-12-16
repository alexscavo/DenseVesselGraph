#!/usr/bin/env bash
#SBATCH --job-name=nr0-d3eval
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/node_recall_step0_20261215/logs/%x-%j.out
#SBATCH --error=experiments/node_recall_step0_20261215/logs/%x-%j.err
# Node-recall step 0, D3 readout (15 Dec 2026): each degraded arm vs the clean control (traced_unet_wide_optA_r1213),
# R1 = against the clean validation GT, R2 = against the arm's degraded validation GT (same rule, seed tag 'val').
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/nr0e-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
D=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI
OUT=experiments/node_recall_step0_20261215/d3
CMP() { echo "=== $(date +%T) $*"; "$PY" -W ignore -u scripts/pu_finetune_compare_20261126.py "$@" --workers 20 --outdir "$OUT" \
          --control-entry SyntheticMRI-simp2-radius --control-run traced_unet_wide_optA_r1213 --arm-run traced_unet_wide_optA_r1215; }
for arm in trunc truncdrop; do
  E=SyntheticMRI-deg$arm
  CMP "$E" --arm-tag "$arm" --out-suffix _R1
  CMP "$E" --arm-tag "$arm" --out-suffix _R2 \
      --gt-root-map "$D/radius_cache_20261212/val=$D/degraded_${arm}_val_20261215/val" "$D/degraded_${arm}_20261215/val=$D/degraded_${arm}_val_20261215/val"
done
echo "=== $(date +%T) done"
