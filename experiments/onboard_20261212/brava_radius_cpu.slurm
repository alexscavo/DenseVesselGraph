#!/usr/bin/env bash
#SBATCH --job-name=brava-rad-nz
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/onboard_20261212/logs/%x-%j.out
#SBATCH --error=experiments/onboard_20261212/logs/%x-%j.err
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/bravarad-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
trap 'rm -rf -- "$c_tmp"' EXIT
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

W=experiments/onboard_20261212
mkdir -p "$W/logs"

BRAVA_BASE=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava_restored_20261212
SRC="$BRAVA_BASE/sources"
IDX="$BRAVA_BASE/index"
SEL="$BRAVA_BASE/selection_active.csv"
PATCH="$BRAVA_BASE/patches"
SPL="$BRAVA_BASE/splines"
SIMP="$BRAVA_BASE/simp2"
CACHE="$BRAVA_BASE/cache"

echo "=== $(date -Is) 1. Index 64^3 patch grid (nonzero MAD for skull-stripped BRAVA MRA)"
if [[ -f "$IDX/generation_summary.json" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$SRC" --split-output "$SRC/patient_split.csv" \
    --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
    --nonzero-mad --workers 32 --output-dir "$IDX" --index-only
fi

echo "=== $(date -Is) 2. Select & materialize all active patches"
if [[ -f "$PATCH/active_train_index.csv" && -f "$PATCH/active_val_index.csv" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/onboard_topbrain_20261212.py select-active --index-dir "$IDX" --selection "$SEL" --train-limit 0 --val-limit 0
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$SRC" --split-output "$SRC/patient_split.csv" \
    --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
    --nonzero-mad --workers 32 --output-dir "$PATCH" --selection "$SEL"
  "$PY" -u scripts/onboard_topbrain_20261212.py active-index --selection "$SEL" --patches "$PATCH"
fi

echo "=== $(date -Is) 3. K8 loop-subdivided spline targets (all active train+val)"
if [[ -f "$SPL/READY" ]]; then
  echo "already complete"
else
  rm -rf "$SPL"
  "$PY" -u scripts/prepare_transfer_splines.py --source "$SRC" --patches "$PATCH" --output "$SPL" \
    --subdivide-loops --train-limit 0
fi

echo "=== $(date -Is) 4. 2.0 mm GT graph simplification"
if [[ -f "$SIMP/simplify_manifest.json" ]]; then
  echo "already complete"
else
  rm -rf "$SIMP"
  "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$SPL" --output "$SIMP" --min-edge-mm 2.0 --workers 32
fi

echo "=== $(date -Is) 5. Native SWC physical guide_radius_mm + node_radius_mm"
if [[ -f "$W/brava_radius_cache.json" && -d "$CACHE/train/spline" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/onboard_brava_synthetic_20261212.py brava-radius \
    --work "$W" --base-cache "$SIMP" --sources-dir "$SRC" \
    --patch-index "$SPL/patch_index.csv" --out-cache "$CACHE" --workers 32
fi

echo "=== $(date -Is) 6. Write BRAVA-simp2-radius plan entry JSON"
"$PY" -u scripts/onboard_brava_synthetic_20261212.py plan-entry \
  --base-entry BRAVA-simp2 --new-entry BRAVA-simp2-radius --out-cache "$CACHE" \
  --design "BRAVA train+val (39+8, restored from STORE Brava.tar.zst, 0.619 mm native, SWC-derived GT), 64^3 patches (stride 40, pad 0, legacy_mad_clip_v1_nonzero since 47/47 hit P99.5 under legacy MAD), K8 loop-subdivided, simplified at 2.0 mm, plus guide_radius_mm & node_radius_mm from native SWC physical radii in mm (12 Dec 2026, Track B)" \
  --out-json "$W/plan_entry_BRAVA-simp2-radius.json"
echo "=== $(date -Is) ALL DONE"
