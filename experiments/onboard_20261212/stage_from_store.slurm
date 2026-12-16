#!/usr/bin/env bash
#SBATCH --job-name=stage-store
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost,archive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:15:00
#SBATCH --output=experiments/onboard_20261212/logs/%x-%j.out
#SBATCH --error=experiments/onboard_20261212/logs/%x-%j.err
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
cd "$SLURM_SUBMIT_DIR"

W=experiments/onboard_20261212
mkdir -p "$W/logs"

BRAVA_ORIG=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava_restored_20261212/orig
SYN_PREP=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/radius_cache_20261212_prep
SYN_IDX="$SYN_PREP/syntheticMRI/transfer_source_k8_25k_loops_20261105/patch_index.csv"

echo "=== $(date -Is) 1. Untar Brava.tar.zst -> $BRAVA_ORIG"
if [[ -d "$BRAVA_ORIG/Brava/brains" && -d "$BRAVA_ORIG/Brava/swc_files" && -d "$BRAVA_ORIG/Brava/mask_hull" ]]; then
  echo "already extracted"
else
  mkdir -p "$BRAVA_ORIG"
  zstd -T4 -dc "$STORE/datasets-originals-20261105/Brava.tar.zst" | tar -xf - -C "$BRAVA_ORIG"
fi

echo "=== $(date -Is) 2. Extract SyntheticMRI patch_index.csv"
if [[ -f "$SYN_IDX" ]]; then
  echo "already extracted"
else
  mkdir -p "$SYN_PREP"
  tar --zstd -xf "$STORE/datasets-derived-20261105/syntheticMRI-transfer_source_k8_25k_loops_20261105.tar.zst" \
    -C "$SYN_PREP" syntheticMRI/transfer_source_k8_25k_loops_20261105/patch_index.csv
fi

echo "=== $(date -Is) 3. Stage SyntheticMRI train+val seg volumes (zero test)"
mkdir -p "$SYN_PREP/seg"
python3 -u -c "
import csv, json, shutil
from pathlib import Path
e = json.loads(Path('experiments/multidataset_continuous/plan.json').read_text())['datasets']['SyntheticMRI-simp2']
wanted = set(e['train_ids']) | set(e['val_ids'])
pids = sorted({int(r['patient_id']) for r in csv.DictReader(open('$SYN_IDX')) if r['sample_id'] in wanted})
src = Path('$STORE/datasets/syntheticMRI/seg')
dst = Path('$SYN_PREP/seg')
for pid in pids:
    s = src / f'{pid}.nii.gz'
    d = dst / f'{pid}.nii.gz'
    if not d.is_file():
        shutil.copy2(s, d)
print(f'staged {len(pids)} train+val SyntheticMRI seg volumes into {dst}')
"
echo "=== $(date -Is) STORE STAGE DONE"
