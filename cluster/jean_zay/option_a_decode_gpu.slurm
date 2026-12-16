#!/usr/bin/env bash
#SBATCH --job-name=optA-dec
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --output=experiments/option_a_20261213/logs/%x-%j.out
#SBATCH --error=experiments/option_a_20261213/logs/%x-%j.err
# Option A multi-dataset whole-volume fuse-and-decode (--save-radius --bidirectional-edges).
# usage: sbatch option_a_decode_gpu.slurm <entry> <run> <dec_root> <smoke|full>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/optadec-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

entry="$1"; run="$2"; dec="$3"; mode="${4:-full}"
if [ "$entry" = "SyntheticMRI-simp2-radius" ]; then
  GRID=(0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75)
else
  GRID=(0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)
fi
SYN_SRC="/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/sources_tv_20261213"

# Verify normalization and compute deterministic train_sel & val patient lists (never touching any test split)
readarray -t META < <("$runtime_python" -c "
import json
from pathlib import Path
import numpy as np

entry = '$entry'
plan = json.loads(Path('experiments/multidataset_continuous/plan.json').read_text())['datasets'][entry]
tr_pids = sorted({s.split('_')[1] for s in plan['train_ids']})
va_pids = sorted({s.split('_')[1] for s in plan['val_ids']})
assert not (set(tr_pids) & set(va_pids)), (entry, 'train/val overlap')

orig = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
gen = json.loads((orig / 'generation_config.json').read_text())
norm = gen['normalization']
expected = {
    'TopBrainCTA-iso0484': 'window_-100_400_v1',
    'TopBrainMRA-iso0332': 'legacy_mad_clip_v1_nonzero',
    'BRAVA-simp2-radius': 'legacy_mad_clip_v1_nonzero',
    'SyntheticMRI-simp2-radius': 'legacy_mad_clip_v1',
}[entry]
assert norm == expected, (entry, norm, expected)

if entry in ('TopBrainCTA-iso0484', 'TopBrainMRA-iso0332'):
    tr_sel = tr_pids
else:
    tr_sel = [tr_pids[i] for i in np.linspace(0, len(tr_pids) - 1, 16, dtype=int)]

src = '$SYN_SRC' if entry == 'SyntheticMRI-simp2-radius' else gen['source_root']
print(norm)
print(src)
print(' '.join(tr_sel))
print(' '.join(va_pids))
")

NORM="${META[0]}"
SRC_ROOT="${META[1]}"
read -r -a TRAIN_PIDS <<< "${META[2]}"
read -r -a VAL_PIDS <<< "${META[3]}"

echo "=== $(date +%T) entry=$entry run=$run mode=$mode norm=$NORM src=$SRC_ROOT train_sel=${#TRAIN_PIDS[@]} val=${#VAL_PIDS[@]}"

DEC() {
  echo "=== $(date +%T) decode $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py "$entry" "$run" \
    --source-root "$SRC_ROOT" --normalization "$NORM" \
    --save-radius --bidirectional-edges --node-thresholds "${GRID[@]}" "$@"
}

if [ "$mode" = smoke ]; then
  DEC --split val --patients "${VAL_PIDS[0]}" --check --out "$dec/$entry/val"
else
  DEC --split val --patients "${VAL_PIDS[@]}" --out "$dec/$entry/val"
  DEC --split train --patients "${TRAIN_PIDS[@]}" --out "$dec/$entry/train_sel"
fi
echo "=== $(date +%T) done"
