#!/usr/bin/env bash
#SBATCH --job-name=tubetk-build
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/tubetk_prep_20261217/logs/%x-%j.out
#SBATCH --error=experiments/tubetk_prep_20261217/logs/%x-%j.err
# TubeTK-iso0513 build (18 Dec 2026; scripts/prepare_tubetk_iso0513_20261218.py, docs/research/tubetk_preparation_20261216.md).
# Each step is skipped when its output is complete. Reads the restored TubeTK folder only; writes under $BASE (SCRATCH).
# usage: sbatch tubetk_iso0513_build_cpu.slurm            (full: 97 subjects, adds the plan.json entry)
#        SMOKE=1 sbatch tubetk_iso0513_build_cpu.slurm    (3 subjects, 1 per split, separate folder, no plan entry)
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${c_tmp:-$JOBSCRATCH}"' EXIT
cd "$SLURM_SUBMIT_DIR"
source cluster/jean_zay/env.sh
c_tmp="$SCRATCH/tmp/tkb-$SLURM_JOB_ID"; mkdir -p "$c_tmp"; export TMPDIR="$c_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true

D=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets
if [[ "${SMOKE:-0}" == 1 ]]; then B=$D/TubeTK_iso0513_20261216_smoke; ONLY="--only sub-Normal002 sub-Normal008 sub-Normal099"; SM=--smoke
else B=$D/TubeTK_iso0513_20261216; ONLY=""; SM=""; fi
X="scripts/prepare_tubetk_iso0513_20261218.py"
SRC=$B/sources_iso0513; IDX=$B/index_iso0513; SEL=$B/selection_iso0513.csv; PAT=$B/patches_iso0513
SPL=$B/splines_iso0513; SIMP=$B/simp2_iso0513; CACHE=$B/cache_iso0513
GEN="--root $SRC --split-output $SRC/patient_split.csv --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 --nonzero-mad --workers 32"
mkdir -p "$B/logs"
step() { echo "=== $(date -Is) $*"; }

step "1. per-subject import (5 Nov import + evaluation tree)"
"$PY" -u $X import --base "$B" --workers 20 $ONLY            # completed subjects are reused (complete.json, eval_tree.npz)
step "2. stage + family-safe split"
[[ -f $B/sources/patient_split.csv ]] && echo "already complete" || "$PY" -u $X stage --base "$B" $SM
step "3. resample to 0.513393 mm isotropic"
[[ -f $SRC/provenance.json ]] && echo "already complete" || "$PY" -u $X resample --base "$B" --workers 20
step "4. 64^3 patch grid index"
[[ -f $IDX/generation_summary.json ]] && echo "already complete" || "$PY" -u scripts/generate_synthetic_mri_dataset.py $GEN --output-dir "$IDX" --index-only
step "5. all graph-positive train / val patches"
if [[ -f $PAT/active_train_index.csv && -f $PAT/active_val_index.csv ]]; then echo "already complete"; else
  "$PY" -u $X select-active --base "$B" --index-dir "$IDX" --selection "$SEL"
  "$PY" -u scripts/generate_synthetic_mri_dataset.py $GEN --output-dir "$PAT" --selection "$SEL"
  "$PY" -u $X active-index --base "$B" --selection "$SEL" --patches "$PAT"
fi
step "6. K8 loop-subdivided spline targets (all patches)"
[[ -f $SPL/READY ]] && echo "already complete" || { rm -rf "$SPL"; "$PY" -u scripts/prepare_transfer_splines.py --source "$SRC" --patches "$PAT" --output "$SPL" --subdivide-loops --train-limit 0; }
step "7. 2.0 mm simplification"
[[ -f $SIMP/simplify_manifest.json ]] && echo "already complete" || "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$SPL" --output "$SIMP" --min-edge-mm 2.0 --workers 32
step "8. tree radii into the cache"
[[ -f $B/radius_cache.json && -d $CACHE/train/spline ]] && echo "already complete" || "$PY" -u $X radius --base "$B" --simp-dir "$SIMP" --out-cache "$CACHE" --workers 20
if [[ -z "$SM" ]]; then step "9. plan.json entry"; "$PY" -u $X plan --base "$B" --cache "$CACHE"; fi
du -sh "$B" || true
step "ALL DONE"
