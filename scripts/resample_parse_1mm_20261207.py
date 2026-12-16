#!/usr/bin/env python3
"""Test 2 input (7 Dec 2026, CPU): PARSE validation volumes at 1 mm, written to a NEW folder (originals untouched).

Each 1 mm voxel is the exact 2x2x2 block of 0.5 mm voxels: raw = block mean (float32), seg = block max (any artery).
New affine = old affine @ [[2,0,0,0.5],[0,2,0,0.5],[0,0,2,0.5],[0,0,0,1]] (the block centre), so world coordinates are
unchanged; an odd last plane is dropped. Then the frozen model runs on these volumes with the same patch grid
(64^3 voxels = 64 mm now): a pure scale test, nothing retrained (the model was trained at 0.5 mm only).
usage: resample_parse_1mm_20261207.py OUT_ROOT PATIENT...
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
B = np.array([[2, 0, 0, 0.5], [0, 2, 0, 0.5], [0, 0, 2, 0.5], [0, 0, 0, 1.0]])


def block(x, op):
    d, h, w = (s // 2 * 2 for s in x.shape)
    x = x[:d, :h, :w].reshape(d // 2, 2, h // 2, 2, w // 2, 2)
    return op(x, axis=(1, 3, 5))


def main():
    out = Path(sys.argv[1])
    for k in ('raw', 'seg'):
        (out / k).mkdir(parents=True, exist_ok=True)
    for p in sys.argv[2:]:
        for k, op, dt in (('raw', np.mean, np.float32), ('seg', np.max, np.uint8)):
            img = nib.load(str(SRC / k / f'{p}.nii.gz'))
            x = np.asarray(img.dataobj, dtype=np.float32)
            y = block(x, op).astype(dt)
            aff = img.affine @ B
            new = nib.Nifti1Image(y, aff)
            new.set_qform(aff, 1)
            new.set_sform(aff, 1)
            nib.save(new, str(out / k / f'{p}.nii.gz'))
            print(p, k, x.shape, '->', y.shape, 'zooms', new.header.get_zooms()[:3], flush=True)
            del x, y
    (out / 'README.txt').write_text(__doc__)


if __name__ == '__main__':
    main()
