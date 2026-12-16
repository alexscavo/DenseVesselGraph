#!/usr/bin/env bash
#SBATCH --job-name=parse-dvg-caches
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# PARSE 2022 training data for our model, steps 3-4 of the 23 Nov plan (run 28 Nov 2026), each step skipped when its
# output is already complete:
#   1. patch files for the selected ids only (selection_4096_1024_e25.csv: 3072 artery + 1024 empty training patches,
#      768 + 256 validation patches; no test patch gets a file), same generator settings as the index grid
#      (parse_dvg_patches_cpu.slurm: 64^3, stride 40, no pad, window [-1000, 700] HU);
#   2. active_{train,val}_index.csv (only the selected rows), read by prepare_transfer_splines.py;
#   3. K8 spline targets with loop subdivision, every compatible selected patch (as every cache since 5 Nov);
#   4. GT simplified at 2 mm (scripts/simplify_graph_caches_20261110.py), the GT definition of every dataset since 11 Nov.
# Plan entries (PARSE-loops, PARSE-simp2) are added afterwards on the login node.
# usage (repo root): sbatch cluster/jean_zay/parse_dvg_caches_cpu.slurm
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
# The fsn1 venv (vascular-graph-extraction-h100-torch231, also reached through $WORK/venvs) lost most of its source
# files to the SCRATCH purge (28 Nov: pyvista/_plot.py etc. gone; numpy/scipy/nibabel only import because the module
# provides them). Use the module's own interpreter plus a fresh pyvista 0.46.3 / vtk 9.5.2 / scooby 0.11.2 install.
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true
BASE=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123
# (whole volumes need no patch files: scripts/predict_volume_grid_20261112.py crops the normalised volumes itself)
SEL="$BASE/selection_4096_1024_e25.csv"; PATCHES="$BASE/patches"
SPL="$BASE/transfer_splines_k8_loops_20261128"; SIMP="$BASE/transfer_splines_k8_loops_simp2mm_20261128"
echo "=== $(date -Is) 1. patch files"
# the active indexes are only written after every selected patch was checked on disk (step 2)
if [[ -f "$PATCHES/active_train_index.csv" && -f "$PATCHES/active_val_index.csv" ]]; then echo "already complete"; else
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$BASE/sources" --split-output "$BASE/sources/patient_split.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --intensity-window -1000 700 --workers 32 --output-dir "$PATCHES" --selection "$SEL"
fi
echo "=== $(date -Is) 2. active index"
"$PY" -u scripts/parse_dvg_selection_20261123.py active --selection "$SEL" --patches "$PATCHES"
echo "=== $(date -Is) 3. spline targets"
if [[ -f "$SPL/READY" ]]; then echo "already complete"; else
  [[ -e "$SPL" ]] && { echo "partial $SPL exists: inspect and remove it first" >&2; exit 1; }
  "$PY" -u scripts/prepare_transfer_splines.py --source "$BASE/sources" --patches "$PATCHES" --output "$SPL" \
      --subdivide-loops --train-limit 0
fi
echo "=== $(date -Is) 4. 2 mm simplification"
if [[ -f "$SIMP/simplify_manifest.json" ]]; then echo "already complete"; else
  "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$SPL" --output "$SIMP" --min-edge-mm 2.0 --workers 40
fi
echo "=== $(date -Is) done"
