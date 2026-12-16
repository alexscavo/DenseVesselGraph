#!/usr/bin/env bash
#SBATCH --job-name=brava-synth-prep
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/onboard_20261212/logs/%x-%j.out
#SBATCH --error=experiments/onboard_20261212/logs/%x-%j.err
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/bsprep-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
trap 'rm -rf -- "$c_tmp"' EXIT
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

W=experiments/onboard_20261212
mkdir -p "$W/logs"

BRAVA_ORIG=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava_restored_20261212/orig
BRAVA_SRC=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava_restored_20261212/sources
SYN_PREP=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/radius_cache_20261212_prep
SYN_CACHE=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/radius_cache_20261212
SYN_IDX="$SYN_PREP/syntheticMRI/transfer_source_k8_25k_loops_20261105/patch_index.csv"

echo "=== $(date -Is) 1. Untar Brava.tar.zst from STORE -> $BRAVA_ORIG"
if [[ -d "$BRAVA_ORIG/Brava/brains" && -d "$BRAVA_ORIG/Brava/swc_files" && -d "$BRAVA_ORIG/Brava/mask_hull" ]]; then
  echo "already extracted"
else
  mkdir -p "$BRAVA_ORIG"
  tar --zstd -xf "$STORE/datasets-originals-20261105/Brava.tar.zst" -C "$BRAVA_ORIG"
fi

echo "=== $(date -Is) 2. Prepare BRAVA 47 train+val sources + norm audit + radius_distribution"
if [[ -f "$W/brava_norm_audit.json" && -f "$W/brava_radius_distribution.json" && -f "$BRAVA_SRC/source_manifest.json" ]]; then
  echo "already complete"
else
  rm -rf "$BRAVA_SRC"
  "$PY" -u scripts/onboard_brava_synthetic_20261212.py brava-prepare \
    --work "$W" --orig-dir "$BRAVA_ORIG" --out-sources "$BRAVA_SRC" --workers 16
fi

echo "=== $(date -Is) 3. Extract SyntheticMRI patch_index.csv from STORE archive"
if [[ -f "$SYN_IDX" ]]; then
  echo "already extracted"
else
  mkdir -p "$SYN_PREP"
  tar --zstd -xf "$STORE/datasets-derived-20261105/syntheticMRI-transfer_source_k8_25k_loops_20261105.tar.zst" \
    -C "$SYN_PREP" syntheticMRI/transfer_source_k8_25k_loops_20261105/patch_index.csv
fi

echo "=== $(date -Is) 4. Build SyntheticMRI-simp2-radius cache"
if [[ -f "$W/synthetic_radius_cache.json" && -d "$SYN_CACHE/train/spline" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/onboard_brava_synthetic_20261212.py synth-radius \
    --work "$W" --store-src "$STORE/datasets/syntheticMRI" \
    --patch-index "$SYN_IDX" --out-cache "$SYN_CACHE" --workers 16
fi

echo "=== $(date -Is) 5. Write SyntheticMRI plan entry JSON"
"$PY" -u scripts/onboard_brava_synthetic_20261212.py plan-entry \
  --base-entry SyntheticMRI-simp2 --new-entry SyntheticMRI-simp2-radius --out-cache "$SYN_CACHE" --keep-base-ids \
  --design "SyntheticMRI-simp2 (1.000^3 mm native, 64^3 patches, pad 5 / crop 54, stride 40, legacy_mad_clip_v1, K8 loop-subdivided, simplified at 2.0 mm) plus guide_radius_mm & node_radius_mm from native mask EDT ridge in mm (12 Dec 2026, Track B)" \
  --out-json "$W/plan_entry_SyntheticMRI-simp2-radius.json"
echo "=== $(date -Is) ALL DONE"
