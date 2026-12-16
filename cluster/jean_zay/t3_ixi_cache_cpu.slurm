#!/usr/bin/env bash
#SBATCH --job-name=t3-ixi-cache
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/t3_aug_20261212/logs/%x-%j.out
#SBATCH --error=experiments/t3_aug_20261212/logs/%x-%j.err
# Build IXI-t3-aug cache (0.3328 / 0.46875 / 0.6609 mm, 123 train patients + 1.0x val + TopBrain MRA 0.332 mm).
# Each step is skipped if already complete. Original datasets are only read.
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/t3ic-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

W=experiments/t3_aug_20261212
mkdir -p "$W/logs"
I=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI
TB_0332=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrainMRA_t4v2_iso0332_20261212
TR_03328="$I/sources_train123_03328_20261212"
TR_06609="$I/sources_train123_06609_20261212"
OUT_CACHE="$I/t3_aug_cache_20261212"

echo "=== $(date -Is) 1. Resample IXI train123 (0.3328 & 0.6609 mm) + TopBrain MRA (0.332 mm)"
"$PY" -u scripts/t3_aug_data_20261212.py ixi-resample --work "$W" \
  --train-03328 "$TR_03328" --train-06609 "$TR_06609" --tb-0332 "$TB_0332" --workers 20

build_scale() {
  local tag="$1" src="$2"
  local idx="$I/index_t3_${tag}_20261212"
  local sel="$I/selection_t3_${tag}_20261212.csv"
  local pat="$I/patches_t3_${tag}_20261212"
  local spl="$I/splines_t3_${tag}_20261212"
  local simp="$I/simp2_t3_${tag}_20261212"
  local rad="$I/rad_t3_${tag}_20261212"

  echo "=== $(date -Is) [$tag] 2a. Index 64^3 patches"
  if [[ -f "$idx/generation_summary.json" ]]; then
    echo "already complete"
  else
    "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$src" --split-output "$src/patient_split.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --workers 24 --output-dir "$idx" --index-only
  fi

  echo "=== $(date -Is) [$tag] 2b. Select & materialize (4600 active buffer)"
  if [[ -f "$pat/active_train_index.csv" ]]; then
    echo "already complete"
  else
    "$PY" -u scripts/t3_aug_data_20261212.py ixi-select --index-dir "$idx" --selection "$sel" --train-select 4600
    "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$src" --split-output "$src/patient_split.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --workers 24 --output-dir "$pat" --selection "$sel"
    "$PY" -u scripts/t3_aug_data_20261212.py active-index --selection "$sel" --patches "$pat"
  fi

  echo "=== $(date -Is) [$tag] 2c. K8 loop-subdivided splines (4300 limit)"
  if [[ -f "$spl/READY" ]]; then
    echo "already complete"
  else
    rm -rf "$spl"
    "$PY" -u scripts/prepare_transfer_splines.py --source "$src" --patches "$pat" --output "$spl" \
      --subdivide-loops --train-only --train-limit 4300
  fi

  echo "=== $(date -Is) [$tag] 2d. 2.0 mm GT graph simplification"
  if [[ -f "$simp/simplify_manifest.json" ]]; then
    echo "already complete"
  else
    rm -rf "$simp"
    "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$spl" --output "$simp" --min-edge-mm 2.0 --splits train --workers 32
  fi

  echo "=== $(date -Is) [$tag] 2e. Native-mask EDT world-mm radii"
  if [[ -f "$W/ixi_radius_${tag}.json" && -d "$rad/train/spline" ]]; then
    echo "already complete"
  else
    rm -rf "$rad"
    "$PY" -u scripts/t3_aug_data_20261212.py ixi-radius --simp-dir "$simp" --sources "$src" \
      --out-cache "$rad" --summary "$W/ixi_radius_${tag}.json" --workers 20
  fi
}

build_scale "03328" "$TR_03328"
build_scale "06609" "$TR_06609"

echo "=== $(date -Is) 3. Combine 3 scales into IXI-t3-aug cache"
if [[ -f "$W/ixi_t3_cache.json" && -d "$OUT_CACHE/train/spline" ]]; then
  echo "already complete"
else
  rm -rf "$OUT_CACHE"
  "$PY" -u scripts/t3_aug_data_20261212.py ixi-combine --work "$W" \
    --cache-071 "$I/rad_t3_03328_20261212" \
    --cache-141 "$I/rad_t3_06609_20261212" \
    --out-cache "$OUT_CACHE"
fi

echo "=== $(date -Is) IXI-t3-aug CACHE DONE"
