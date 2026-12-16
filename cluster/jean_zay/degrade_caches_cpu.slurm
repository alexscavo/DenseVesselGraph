#!/usr/bin/env bash
#SBATCH --job-name=nr0-degrade
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=experiments/node_recall_step0_20261215/logs/%x-%j.out
#SBATCH --error=experiments/node_recall_step0_20261215/logs/%x-%j.err
# Node-recall step 0, D3 (15 Dec 2026): degraded-label copies of SyntheticMRI-simp2-radius
# (scripts/degrade_graph_caches_20261215.py; settings pre-registered in docs/research/node_recall_step0_20261215.md).
#   trunc       train degraded (truncation p 0.4, U(2, 8) mm), val linked clean        -> training entry
#   truncdrop   train degraded (truncation + omission p 0.5 of branches <= 1.0 mm), val linked clean -> training entry
#   *_val       val degraded with the same rule and seed tag 'val' (readout R2 only)
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/nr0d-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
D=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI
SRC=$D/radius_cache_20261212
TR=(--trunc-p 0.4 --trunc-min-mm 2 --trunc-max-mm 8)
DR=(--drop-p 0.5 --drop-radius-mm 1.0)
run() { echo "=== $(date +%T) $*"; "$PY" -W ignore -u scripts/degrade_graph_caches_20261215.py --source "$SRC" "$@"; }
run --output $D/degraded_trunc_20261215 --splits train --link-splits val "${TR[@]}" --seed-tag train
run --output $D/degraded_truncdrop_20261215 --splits train --link-splits val "${TR[@]}" "${DR[@]}" --seed-tag train
run --output $D/degraded_trunc_val_20261215 --splits val --link-splits "${TR[@]}" --seed-tag val
run --output $D/degraded_truncdrop_val_20261215 --splits val --link-splits "${TR[@]}" "${DR[@]}" --seed-tag val
echo "=== $(date +%T) done"
