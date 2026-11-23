#!/usr/bin/env bash
#SBATCH --job-name=parse-stamp-mm
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Stamp mm units on the 0.5 mm PARSE volumes created on 23 Nov (header unit field only; voxel data and affine unchanged,
# verified after writing), as was done for TopBrain in topbrain_splines_cpu.slurm. Needed by prepare_transfer_splines.py.
set -eo pipefail
export OMP_NUM_THREADS=1 IDR_DEBUG=WARN
cd "$SLURM_SUBMIT_DIR"
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/vascular-graph-extraction-h100-torch231/bin/python
"$PY" - <<'PYEOF'
import glob, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, nibabel as nib
def stamp(f):
    img = nib.load(f)
    if img.header.get_xyzt_units()[0] == 'mm':
        return f, 'already'
    data = np.asanyarray(img.dataobj); h = img.header.copy(); h.set_xyzt_units('mm')
    tmp = f.replace('.nii.gz', '.tmp.nii.gz'); nib.save(nib.Nifti1Image(data, img.affine, h), tmp)
    chk = nib.load(tmp)
    assert np.array_equal(np.asanyarray(chk.dataobj), data) and np.allclose(chk.affine, img.affine) and chk.get_data_dtype() == img.get_data_dtype()
    os.replace(tmp, f); return f, 'stamped'
files = sorted(glob.glob('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_resampled05_20261123/*/*.nii.gz'))
with ProcessPoolExecutor(10) as ex:
    res = list(ex.map(stamp, files))
from collections import Counter
print(len(files), 'files', Counter(r[1] for r in res), flush=True)
PYEOF
