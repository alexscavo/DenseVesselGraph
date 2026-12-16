#!/usr/bin/env bash
#SBATCH --job-name=t1-ixi-cache
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --output=experiments/t1_ixi_20261211/logs/%x-%j.out
#SBATCH --error=experiments/t1_ixi_20261211/logs/%x-%j.err
# Build both T1 IXI caches (IXI-t1-native + IXI-t1-iso0469) on $SCRATCH/datasets/IXI/ and add plan.json entries.
# Each step is skipped if its output is already complete. Originals under $SCRATCH/datasets/IXI are only read.
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/t1c-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

W=experiments/t1_ixi_20261211
mkdir -p "$W/logs"
I=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI
NAT_CACHE="$I/t1_native_cache_20261211"
ISO_SRC="$I/sources_iso0469_20261211"
ISO_IDX="$I/index_iso0469_20261211"
ISO_SEL="$I/selection_iso0469_20261211.csv"
ISO_PATCH="$I/patches_iso0469_20261211"
ISO_SPL="$I/splines_iso0469_20261211"
ISO_SIMP="$I/simp2_iso0469_20261211"
ISO_CACHE="$I/t1_iso0469_cache_20261211"

echo "=== $(date -Is) 1. IXI-t1-native cache"
if [[ -f "$W/t1_native_cache.json" && -d "$NAT_CACHE/train/spline" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/t1_ixi_data_20261211.py native --work "$W" --out-cache "$NAT_CACHE" --workers 20
fi

echo "=== $(date -Is) 2. Resample IXI train+val to 0.46875^3 mm"
if [[ -f "$W/t1_iso0469_resample.json" && -f "$ISO_SRC/provenance.json" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/t1_ixi_data_20261211.py resample --work "$W" --out-sources "$ISO_SRC" --workers 20
fi

echo "=== $(date -Is) 3. Index 64^3 patch grid on iso0469"
if [[ -f "$ISO_IDX/generation_summary.json" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$ISO_SRC" --split-output "$ISO_SRC/patient_split.csv" \
    --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
    --workers 32 --output-dir "$ISO_IDX" --index-only
fi

echo "=== $(date -Is) 4. Select & materialize active patches for iso0469"
if [[ -f "$ISO_PATCH/active_train_index.csv" && -f "$ISO_PATCH/active_val_index.csv" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/t1_ixi_data_20261211.py select-active --index-dir "$ISO_IDX" --selection "$ISO_SEL" \
    --train-select 4500 --val-select 3200
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$ISO_SRC" --split-output "$ISO_SRC/patient_split.csv" \
    --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
    --workers 32 --output-dir "$ISO_PATCH" --selection "$ISO_SEL"
  "$PY" -u scripts/t1_ixi_data_20261211.py active-index --selection "$ISO_SEL" --patches "$ISO_PATCH"
fi

echo "=== $(date -Is) 5. K8 loop-subdivided spline targets (4096 train / 2961 val)"
if [[ -f "$ISO_SPL/READY" ]]; then
  echo "already complete"
else
  # Ensure xyzt_units='mm' on resampled seg/raw headers (required by prepare_transfer_splines.py)
  "$PY" -u -c "
import nibabel as nib
from pathlib import Path
from multiprocessing import Pool
def fix(p):
    img = nib.load(str(p))
    if img.header.get_xyzt_units()[0] != 'mm':
        img.header.set_xyzt_units('mm')
        nib.save(img, str(p))
        return 1
    return 0
paths = list(Path('$ISO_SRC/seg').glob('*.nii.gz')) + list(Path('$ISO_SRC/raw').glob('*.nii.gz'))
with Pool(20) as pool:
    n = sum(pool.map(fix, paths))
print(f'fixed xyzt_units=mm on {n}/{len(paths)} files', flush=True)
"
  rm -rf "$ISO_SPL"
  "$PY" -u scripts/prepare_transfer_splines.py --source "$ISO_SRC" --patches "$ISO_PATCH" --output "$ISO_SPL" \
    --subdivide-loops --train-limit 4096 --val-limit 2961
fi

echo "=== $(date -Is) 6. 2.0 mm GT graph simplification"
if [[ -f "$ISO_SIMP/simplify_manifest.json" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$ISO_SPL" --output "$ISO_SIMP" --min-edge-mm 2.0 --workers 32
fi

echo "=== $(date -Is) 7. Native-mask EDT guide_radius_mm + node_radius_mm for iso0469"
if [[ -f "$W/t1_iso0469_cache.json" && -d "$ISO_CACHE/train/spline" ]]; then
  echo "already complete"
else
  "$PY" -u scripts/t1_ixi_data_20261211.py iso-radius --work "$W" --simp-dir "$ISO_SIMP" \
    --iso-sources "$ISO_SRC" --out-cache "$ISO_CACHE" --workers 20
fi

echo "=== $(date -Is) 8. Add plan.json entries"
"$PY" -u scripts/t1_ixi_data_20261211.py plan --work "$W" --native-cache "$NAT_CACHE" --iso-cache "$ISO_CACHE"
echo "=== $(date -Is) ALL DONE"
