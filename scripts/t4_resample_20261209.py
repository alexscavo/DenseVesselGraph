#!/usr/bin/env python3
"""T4 inputs (9 Dec 2026; docs/research/scale_normalisation_20261209.md, test T4): TopBrain MRA training volumes resampled
to other voxel sizes, written to NEW source roots (the restored native root is only read).

v2 (9 Dec, external review, verified): v1 used nibabel.processing.resample_to_output, which reorients to RAS (native is
LPS: x / y mirrored) and enlarges the box; v2 keeps the native axis DIRECTIONS and the same physical box. New affine:
each voxel-axis column of the native affine rescaled to the target size; origin moved so the outer voxel faces coincide;
shape = round(native extent / target size). raw: linear (float32); seg: nearest (uint8);
graphs/adaptive/<pid> = links to the native GT graphs (world coordinates, unchanged).
usage: t4_resample_20261209.py NATIVE_ROOT OUT_ROOT SX SY SZ PID...
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


def target_grid(img, vox):
    a = img.affine
    old = np.linalg.norm(a[:3, :3], axis=0)
    new = np.asarray(vox, float)
    dirs = a[:3, :3] / old
    aff = np.eye(4)
    aff[:3, :3] = dirs * new
    corner = a[:3, 3] - dirs @ (0.5 * old)               # outer face of voxel 0
    aff[:3, 3] = corner + dirs @ (0.5 * new)
    shape = tuple(int(max(1, round(n * o / v))) for n, o, v in zip(img.shape[:3], old, new))
    return shape, aff


def main():
    native, out = Path(sys.argv[1]), Path(sys.argv[2])
    vox = tuple(float(x) for x in sys.argv[3:6])
    for k in ('raw', 'seg', 'graphs/adaptive'):
        (out / k).mkdir(parents=True, exist_ok=True)
    native_scales = []
    for pid in sys.argv[6:]:
        for k, order, dt in (('raw', 1, np.float32), ('seg', 0, np.uint8)):
            img = nib.load(str(native / k / f'{pid}.nii.gz'))
            if k == 'seg':
                native_scales.append(float(np.prod(np.linalg.norm(img.affine[:3, :3], axis=0)) ** (1.0 / 3.0)))
            x = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine)
            shape, aff = target_grid(img, vox)
            r = resample_from_to(x, (shape, aff), order=order)
            y = nib.Nifti1Image(np.asarray(r.dataobj).astype(dt), aff)
            y.set_qform(aff, 1); y.set_sform(aff, 1)
            assert nib.aff2axcodes(aff) == nib.aff2axcodes(img.affine), (pid, k, nib.aff2axcodes(img.affine), nib.aff2axcodes(aff))
            nib.save(y, str(out / k / f'{pid}.nii.gz'))
            print(pid, k, img.shape, np.round(img.header.get_zooms()[:3], 3), nib.aff2axcodes(img.affine), '->', y.shape,
                  np.round(y.header.get_zooms()[:3], 3), nib.aff2axcodes(aff), flush=True)
        link = out / 'graphs' / 'adaptive' / pid
        if not link.exists():
            os.symlink(os.path.realpath(native / 'graphs' / 'adaptive' / pid), link)
    prov = {'resampled_from': str(native), 'target_voxel_mm': list(vox)}
    native_prov = native / 'provenance.json'
    if native_prov.is_file() and 'radius in mm' in native_prov.read_text():
        prov['radius_unit'] = 'radius in mm'
    elif native_scales:
        prov['native_voxel_radius_scale_mm'] = float(np.median(native_scales))
    (out / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
    (out / 'README.txt').write_text(__doc__ + f'\nnative root: {native}\nvoxel sizes: {vox}\n')


if __name__ == '__main__':
    main()
