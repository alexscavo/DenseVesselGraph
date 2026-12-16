#!/usr/bin/env bash
#SBATCH --job-name=tb-ct-iso0484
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
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/tbct-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

W=experiments/onboard_20261212
mkdir -p "$W/logs"
NAT=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/ct
BASE=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/iso0484_ct_20261212
SRC="$BASE/sources"
IDX="$BASE/index"
SEL="$BASE/selection_active.csv"
PATCH="$BASE/patches"
SPL="$BASE/splines"
SIMP="$BASE/simp2"
CACHE="$BASE/cache"

echo "=== $(date -Is) 1. Resample TopBrain CTA train+val (20) to 0.484375^3 mm"
if [[ -f "$W/topbrain_ct_iso0484_resample.json" && -f "$SRC/patient_split.csv" ]]; then
  echo "already complete"
else
  rm -rf "$SRC"
  "$PY" -u scripts/onboard_topbrain_20261212.py resample \
    --work "$W" --tag topbrain_ct_iso0484 --base-entry TopBrainCTA-simp2 \
    --native-src "$NAT" --out-sources "$SRC" --vox 0.484375 0.484375 0.484375 --expected-patients 20 --workers 20
fi

echo "=== $(date -Is) 2. Index 64^3 patch grid (CT HU window -100..400)"
if [[ -f "$IDX/generation_summary.json" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$SRC" --split-output "$SRC/patient_split.csv" \
    --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
    --intensity-window -100 400 --workers 32 --output-dir "$IDX" --index-only
fi

echo "=== $(date -Is) 3. Select & materialize all active patches"
if [[ -f "$PATCH/active_train_index.csv" && -f "$PATCH/active_val_index.csv" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/onboard_topbrain_20261212.py select-active --index-dir "$IDX" --selection "$SEL" --train-limit 0 --val-limit 0
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$SRC" --split-output "$SRC/patient_split.csv" \
    --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
    --intensity-window -100 400 --workers 32 --output-dir "$PATCH" --selection "$SEL"
  "$PY" -u scripts/onboard_topbrain_20261212.py active-index --selection "$SEL" --patches "$PATCH"
fi

echo "=== $(date -Is) 4. K8 loop-subdivided spline targets (all active train+val)"
if [[ -f "$SPL/READY" ]]; then
  echo "already complete"
else
  rm -rf "$SPL"
  "$PY" -u scripts/prepare_transfer_splines.py --source "$SRC" --patches "$PATCH" --output "$SPL" \
    --subdivide-loops --train-limit 0
fi

echo "=== $(date -Is) 5. 2.0 mm GT graph simplification"
if [[ -f "$SIMP/simplify_manifest.json" ]]; then
  echo "already complete"
else
  rm -rf "$SIMP"
  "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$SPL" --output "$SIMP" --min-edge-mm 2.0 --workers 32
fi

echo "=== $(date -Is) 6. Native-mask EDT guide_radius_mm + node_radius_mm"
if [[ -f "$W/topbrain_ct_iso0484_cache.json" && -d "$CACHE/train/spline" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/onboard_topbrain_20261212.py iso-radius \
    --work "$W" --tag topbrain_ct_iso0484 --native-src "$NAT" \
    --simp-dir "$SIMP" --iso-sources "$SRC" --out-cache "$CACHE" --workers 20
fi

echo "=== $(date -Is) 7. Write plan entry JSON"
"$PY" -u scripts/onboard_topbrain_20261212.py plan-entry \
  --base-entry TopBrainCTA-simp2 --new-entry TopBrainCTA-iso0484 --out-cache "$CACHE" \
  --design "TopBrainCTA train+val (15+5) resampled to 0.484375^3 mm (axis-preserving, t4_resample_20261209), 64^3 patches (stride 40, pad 0, window_-100_400_v1), K8 loop-subdivided, simplified at 2.0 mm, plus guide_radius_mm & node_radius_mm sampled in world mm from native CT mask EDT ridge (12 Dec 2026, Track B)" \
  --out-json "$W/plan_entry_TopBrainCTA-iso0484.json"
echo "=== $(date -Is) ALL DONE"
