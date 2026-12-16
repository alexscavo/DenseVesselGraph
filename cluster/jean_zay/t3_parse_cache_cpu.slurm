#!/usr/bin/env bash
#SBATCH --job-name=t3-parse-cache
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --output=experiments/t3_aug_20261212/logs/%x-%j.out
#SBATCH --error=experiments/t3_aug_20261212/logs/%x-%j.err
# Build PARSE-t3-aug cache (0.355 / 0.500 / 0.705 mm, 57 non-gate train patients + 1.0x val + 15 gate resampled).
# Each step is skipped if already complete. Original PARSE data is only read.
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/t3pc-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

W=experiments/t3_aug_20261212
mkdir -p "$W/logs"
B=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123
TR_0355="$B/sources_train57_0355_20261212"
TR_0705="$B/sources_train57_0705_20261212"
GT_0355="$B/sources_gate_0355_20261212"
GT_0705="$B/sources_gate_0705_20261212"
OUT_CACHE="$B/t3_aug_cache_20261212"

echo "=== $(date -Is) 1. Resample PARSE train57 + gate15 to 0.355 mm and 0.705 mm"
"$PY" -u scripts/t3_aug_data_20261212.py parse-resample --work "$W" \
  --train-0355 "$TR_0355" --train-0705 "$TR_0705" \
  --gate-0355 "$GT_0355" --gate-0705 "$GT_0705" \
  --workers-fine 10 --workers-coarse 20

build_scale() {
  local tag="$1" src="$2" gen_w="$3" rad_w="$4"
  local idx="$B/index_t3_${tag}_20261212"
  local sel="$B/selection_t3_${tag}_20261212.csv"
  local pat="$B/patches_t3_${tag}_20261212"
  local spl="$B/splines_t3_${tag}_20261212"
  local simp="$B/simp2_t3_${tag}_20261212"
  local rad="$B/rad_t3_${tag}_20261212"

  echo "=== $(date -Is) [$tag] 2a. Index 64^3 patches"
  if [[ -f "$idx/generation_summary.json" ]]; then
    echo "already complete"
  else
    "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$src" --split-output "$src/patient_split.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --intensity-window -1000 700 --workers "$gen_w" --output-dir "$idx" --index-only
  fi

  echo "=== $(date -Is) [$tag] 2b. Select & materialize (2600 artery + 808 empty buffer)"
  if [[ -f "$pat/active_train_index.csv" ]]; then
    echo "already complete"
  else
    "$PY" -u scripts/t3_aug_data_20261212.py parse-select --index-dir "$idx" --selection "$sel" --artery 2600 --empty 808
    "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$src" --split-output "$src/patient_split.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --intensity-window -1000 700 --workers "$gen_w" --output-dir "$pat" --selection "$sel"
    "$PY" -u scripts/t3_aug_data_20261212.py active-index --selection "$sel" --patches "$pat"
  fi

  echo "=== $(date -Is) [$tag] 2c. K8 loop-subdivided splines"
  if [[ -f "$spl/READY" ]]; then
    echo "already complete"
  else
    rm -rf "$spl"
    "$PY" -u scripts/prepare_transfer_splines.py --source "$src" --patches "$pat" --output "$spl" \
      --subdivide-loops --train-only --train-limit 0
  fi

  echo "=== $(date -Is) [$tag] 2d. 2.0 mm GT graph simplification"
  if [[ -f "$simp/simplify_manifest.json" ]]; then
    echo "already complete"
  else
    rm -rf "$simp"
    "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$spl" --output "$simp" --min-edge-mm 2.0 --splits train --workers 32
  fi

  echo "=== $(date -Is) [$tag] 2e. Native-GT world-mm radii"
  if [[ -f "$W/parse_radius_${tag}.json" && -d "$rad/train/spline" ]]; then
    echo "already complete"
  else
    rm -rf "$rad"
    "$PY" -u scripts/t3_aug_data_20261212.py parse-radius --simp-dir "$simp" --sources "$src" \
      --out-cache "$rad" --summary "$W/parse_radius_${tag}.json" --workers "$rad_w"
  fi
}

build_scale "0355" "$TR_0355" 10 12
build_scale "0705" "$TR_0705" 20 20

echo "=== $(date -Is) 3. Combine 3 scales into PARSE-t3-aug cache"
if [[ -f "$W/parse_t3_cache.json" && -d "$OUT_CACHE/train/spline" ]]; then
  echo "already complete"
else
  rm -rf "$OUT_CACHE"
  "$PY" -u scripts/t3_aug_data_20261212.py parse-combine --work "$W" \
    --cache-071 "$B/rad_t3_0355_20261212" --sel-071 "$B/selection_t3_0355_20261212.csv" \
    --cache-141 "$B/rad_t3_0705_20261212" --sel-141 "$B/selection_t3_0705_20261212.csv" \
    --out-cache "$OUT_CACHE"
fi

echo "=== $(date -Is) PARSE-t3-aug CACHE DONE"
