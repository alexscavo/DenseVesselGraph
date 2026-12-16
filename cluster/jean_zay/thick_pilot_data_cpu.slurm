#!/usr/bin/env bash
#SBATCH --job-name=tp-data
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/thick_pilot_20261207/logs/%x-%j.out
#SBATCH --error=experiments/thick_pilot_20261207/logs/%x-%j.err
# Thick-vessel pilot data (7 Dec 2026): the extra grid patches chosen by thick_pilot_data_20261207.py select, built with
# EXACTLY the PARSE cache pipeline (cluster/jean_zay/parse_dvg_caches_cpu.slurm settings) into NEW folders, then the
# combined pilot cache (+ node_radius_mm) and the plan entries. Only training patients' patches; nothing existing is
# modified (the generator gets a copy of the patient split file).
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
cd "$SLURM_SUBMIT_DIR"
BASE=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123
W=experiments/thick_pilot_20261207
PATCHES="$BASE/patches_thick_20261207"; SPL="$BASE/transfer_splines_k8_loops_thick_20261207"; SIMP="$BASE/transfer_splines_k8_loops_simp2mm_thick_20261207"
OUT="$BASE/thickpilot_cache_20261207"
pids=$(tail -n +2 $W/extra_selection.csv | tr -d "\r" | cut -d, -f4 | sort -u)
args=(); for p in $pids; do args+=(--patient-id "$p"); done
cp "$BASE/sources/patient_split.csv" "$W/patient_split_copy.csv"
(
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN PYTHONDONTWRITEBYTECODE=1
  module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
  PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
  export PYTHONPATH=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/pyvista-cpu-20261128 PYTHONNOUSERSITE=1 PYVISTA_OFF_SCREEN=true
  echo "=== $(date -Is) 1. patch files ($(echo $pids | wc -w) patients)"
  "$PY" -u scripts/generate_synthetic_mri_dataset.py --root "$BASE/sources" --split-output "$W/patient_split_copy.csv" \
      --resume --allow-existing-split-proportions --patch-size 64 64 64 --pad 0 0 0 --maximum-stride 40 40 40 \
      --intensity-window -1000 700 --workers 32 --output-dir "$PATCHES" --selection "$W/extra_selection.csv" "${args[@]}"
  cmp -s "$BASE/sources/patient_split.csv" "$W/patient_split_copy.csv" && echo "split file unchanged" || echo "NOTE: generator rewrote the split COPY (original untouched)"
  echo "=== $(date -Is) 2. active index"
  "$PY" -u - "$W/extra_selection.csv" "$PATCHES" <<'EOF'
import csv, sys
from pathlib import Path
sel = {r['sample_id'] for r in csv.DictReader(open(sys.argv[1]))}
p = Path(sys.argv[2]); rows = list(csv.DictReader(open(p / 'patch_index.csv')))
keep = [r for r in rows if r['sample_id'] in sel]
missing = [r['sample_id'] for r in keep if not (p / 'train' / 'raw' / f"{r['sample_id']}_data.nii.gz").is_file()]
assert len(keep) == len(sel) and not missing, (len(keep), len(sel), missing[:5])
for split, rs in (('train', keep), ('val', [])):
    with open(p / f'active_{split}_index.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rs)
print('train', len(keep), 'active rows')
EOF
  echo "=== $(date -Is) 3. spline targets"
  "$PY" -u scripts/prepare_transfer_splines.py --source "$BASE/sources" --patches "$PATCHES" --output "$SPL" --subdivide-loops --train-limit 0 --train-only
  echo "=== $(date -Is) 4. 2 mm simplification"
  "$PY" -u scripts/simplify_graph_caches_20261110.py --source "$SPL" --output "$SIMP" --min-edge-mm 2.0 --workers 40 --splits train
)
echo "=== $(date -Is) 5. combined cache + plan entries"
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH"' EXIT
source cluster/jean_zay/env.sh
mkdir -p "$SCRATCH/tmp/tpd-$SLURM_JOB_ID"; export TMPDIR="$SCRATCH/tmp/tpd-$SLURM_JOB_ID"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
"$PY" -u scripts/thick_pilot_data_20261207.py combine --work $W --patches-new "$PATCHES" --cache-new "$SIMP" --out-cache "$OUT"
"$PY" -u scripts/thick_pilot_data_20261207.py plan --work $W --out-cache "$OUT"
echo "=== $(date -Is) done"
