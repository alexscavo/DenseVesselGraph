#!/usr/bin/env bash
#SBATCH --job-name=parse-dvg-patches
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=04:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# PARSE 2022 patches for our model from the same data as the Trexplorer Super baseline (23 Nov 2026):
# sources = scripts/prepare_parse_trexplorer_sources_20261123.py; window [-1000, 700] HU; 64^3, stride 40, no pad.
# usage: sbatch ... index          -> <base>/index_grid  (full patch_index.csv, no patch files)
#        sbatch ... select <csv>   -> <base>/patches     (files only for the listed sample ids)
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/vascular-graph-extraction-h100-torch231/bin/python
BASE=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123
common=(--root "$BASE/sources" --split-output "$BASE/sources/patient_split.csv" --resume
        --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40
        --intensity-window -1000 700 --workers 16)
case "$1" in
  index)  "$PY" -u scripts/generate_synthetic_mri_dataset.py "${common[@]}" --output-dir "$BASE/index_grid" --index-only ;;
  select) "$PY" -u scripts/generate_synthetic_mri_dataset.py "${common[@]}" --output-dir "$BASE/patches" --selection "$2" ;;
  *) echo "usage: index | select <csv>" >&2; exit 2 ;;
esac
