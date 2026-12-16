#!/usr/bin/env bash
#SBATCH --job-name=optA-stage-syn
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost,archive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --time=00:20:00
#SBATCH --output=experiments/option_a_20261213/logs/%x-%j.out
#SBATCH --error=experiments/option_a_20261213/logs/%x-%j.err
# Stage ONLY the 77 train+val SyntheticMRI subjects (zero test split) from STORE into
# $SCRATCH/datasets/syntheticMRI/sources_tv_20261213 with 6-digit zero-padded patient IDs
# matching plan.json['datasets']['SyntheticMRI-simp2-radius'].
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
cd "$SLURM_SUBMIT_DIR"

mkdir -p experiments/option_a_20261213/logs
OUT="/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/sources_tv_20261213"
PREP_SEG="/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/radius_cache_20261212_prep/seg"

if [[ -f "$OUT/READY" ]]; then
  echo "already staged: $OUT"
  exit 0
fi

python3 -u -c "
import csv, json, shutil
from pathlib import Path

plan = json.loads(Path('experiments/multidataset_continuous/plan.json').read_text())['datasets']['SyntheticMRI-simp2-radius']
tr_pids = sorted({s.split('_')[1] for s in plan['train_ids']})
va_pids = sorted({s.split('_')[1] for s in plan['val_ids']})
assert len(tr_pids) == 64 and len(va_pids) == 13, (len(tr_pids), len(va_pids))
assert not (set(tr_pids) & set(va_pids))

store = Path('/lustre/fsstor/projects/rech/vnc/upz25mj/datasets/syntheticMRI')
prep_seg = Path('$PREP_SEG')
out = Path('$OUT')
for d in ('raw', 'seg', 'graphs'):
    (out / d).mkdir(parents=True, exist_ok=True)

split_rows = []
for split, pids in (('train', tr_pids), ('val', va_pids)):
    for pid6 in pids:
        n = str(int(pid6))
        src_raw = store / 'raw' / f'{n}.nii.gz'
        src_seg = prep_seg / f'{n}.nii.gz'
        if not src_seg.is_file():
            src_seg = store / 'seg' / f'{n}.nii.gz'
        src_gr = store / 'graphs' / n
        assert src_raw.is_file(), f'missing {src_raw}'
        assert src_seg.is_file(), f'missing {src_seg}'
        assert (src_gr / 'graph.vvg').is_file(), f'missing {src_gr}'

        dst_raw = out / 'raw' / f'{pid6}.nii.gz'
        dst_seg = out / 'seg' / f'{pid6}.nii.gz'
        dst_gr = out / 'graphs' / pid6
        if not dst_raw.is_file():
            shutil.copy2(src_raw, dst_raw)
        if not dst_seg.is_file():
            shutil.copy2(src_seg, dst_seg)
        if not (dst_gr / 'graph.vvg').is_file():
            dst_gr.mkdir(parents=True, exist_ok=True)
            for fn in ('nodes.csv', 'edges.csv', 'graph.vvg'):
                shutil.copy2(src_gr / fn, dst_gr / fn)
        split_rows.append((pid6, split))

with (out / 'patient_split.csv').open('w', newline='') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow(['patient_id', 'split'])
    w.writerows(split_rows)

(out / 'READY').write_text(f'train={len(tr_pids)} val={len(va_pids)}\n')
print(f'Staged {len(tr_pids)} train + {len(va_pids)} val SyntheticMRI subjects to {out}', flush=True)
"
echo "=== $(date -Is) DONE"
