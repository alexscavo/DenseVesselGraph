#!/usr/bin/env bash
#SBATCH --job-name=parse-build
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_search_20261218/logs/%x-%j.out
#SBATCH --error=experiments/parse_search_20261218/logs/%x-%j.err
# PARSE-search57 build (18 Dec 2026; scripts/prepare_parse_search_20261218.py). Each step skipped when complete.
# Reads PARSE2022_dvg_20261123 (sources, index_grid) only; writes under $B (SCRATCH).
# usage: [SMOKE=1] sbatch [--time=...] parse_search_build_cpu.slurm
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/psb-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true
D=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123
if [[ "${SMOKE:-0}" == 1 ]]; then B=$D/search57_20261218_smoke; SM=--smoke; else B=$D/search57_20261218; SM=""; fi
X=scripts/prepare_parse_search_20261218.py
step() { echo "=== $(date -Is) $*"; }
mkdir -p "$B"
step "1. sources (57 / 23 / 20)"
[[ -f $B/sources/patient_split.csv ]] && echo "already complete" || "$PY" -u $X sources --out "$B" $SM
step "2. grid index relabelled"
[[ -f $B/index/patch_index.csv ]] && echo "already complete" || "$PY" -u $X index --out "$B"
step "3. selection"
[[ -f $B/selection.json ]] && echo "already complete" || "$PY" -u $X select --out "$B" $SM
step "4. patch files + active index"
if [[ -f $B/patches/active_train_index.csv && -f $B/patches/active_val_index.csv ]]; then echo "already complete"; else
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$B/sources" --split-output "$B/sources/patient_split.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --intensity-window -1000 700 --workers 32 --output-dir "$B/patches" --selection "$B/selection.csv"
  "$PY" -u scripts/parse_dvg_selection_20261123.py active --selection "$B/selection.csv" --patches "$B/patches"
fi
step "5. K8 loop-subdivided spline targets (all selected)"
[[ -f $B/splines/READY ]] && echo "already complete" || { rm -rf "$B/splines"; "$PY" -u scripts/prepare_transfer_splines.py --source "$B/sources" --patches "$B/patches" --output "$B/splines" --subdivide-loops --train-limit 0; }
step "6. 2.0 mm simplification"
[[ -f $B/simp2/simplify_manifest.json ]] && echo "already complete" || "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$B/splines" --output "$B/simp2" --min-edge-mm 2.0 --workers 32
step "7. radius fields"
[[ -f $B/radius_cache.json && -d $B/cache/train/spline ]] && echo "already complete" || "$PY" -u $X radius --out "$B" --workers 16
if [[ -z "$SM" ]]; then step "8. plan.json entry"; "$PY" -u $X plan --out "$B"; fi
du -sh "$B" || true
step "ALL DONE"
