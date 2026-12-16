#!/usr/bin/env python3
"""Signed-distance targets for radius v1 (8 Dec 2026; docs/research/radius_20261208.md "v1").

For every training and validation patch of PARSE-simp2-radius: the truncated signed distance to the vessel wall of the
FULL-volume segmentation (sources/seg, 0.5 mm), cropped to the patch, in voxels: negative inside (|value| at the
centreline ~ radius), positive outside, clipped to [-CLIP_IN, +CLIP_OUT] and divided by SCALE, stored float16 as
<radius cache>/<split>/sdf/<id>_sdf.npy. Computed on a box with a MARGIN-voxel margin around the patch (MARGIN > both
clips, so every value inside the patch equals the full-volume value). Checks: the cropped segmentation equals the patch
seg file voxel for voxel; -SDF at the GT guide points vs guide_radius_mm. Nothing existing is modified.
usage: radius_sdf_cache_20261208.py --work DIR [--workers N] [--limit N]
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
CACHE = BASE / 'radius_cache_20261208'
INDEX = BASE / 'patches/patch_index.csv'
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
CLIP_IN, CLIP_OUT, SCALE, MARGIN, SIZE = 32.0, 8.0, 8.0, 34, 64


def box_sdf(m):
    from scipy.ndimage import distance_transform_edt
    if not m.any():
        return np.full(m.shape, CLIP_OUT, np.float32)
    if m.all():
        return np.full(m.shape, -CLIP_IN, np.float32)
    return (distance_transform_edt(~m) - distance_transform_edt(m)).astype(np.float32)


def patient_job(job):
    import nibabel as nib
    patient, items = job
    vol = np.asarray(nib.load(str(BASE / 'sources/seg' / f'{patient}.nii.gz')).dataobj) > 0
    shape = np.array(vol.shape)
    stats = []
    for sid, split, start in items:
        start = np.array(start)
        lo, hi = np.maximum(start - MARGIN, 0), np.minimum(start + SIZE + MARGIN, shape)
        box = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        o = start - lo
        d = box_sdf(box)[o[0]:o[0] + SIZE, o[1]:o[1] + SIZE, o[2]:o[2] + SIZE]
        crop = box[o[0]:o[0] + SIZE, o[1]:o[1] + SIZE, o[2]:o[2] + SIZE]
        patch = np.asarray(nib.load(str(CACHE / split / 'seg' / f'{sid}_seg.nii.gz')).dataobj) > 0
        assert crop.shape == patch.shape == (SIZE,) * 3 and np.array_equal(crop, patch), f'{sid}: crop != patch seg'
        out = (np.clip(d, -CLIP_IN, CLIP_OUT) / SCALE).astype(np.float16)
        np.save(CACHE / split / 'sdf' / f'{sid}_sdf.npy', out)
        z = np.load(CACHE / split / 'spline' / f'{sid}.npz')
        if len(z['guides']):
            idx = np.clip(np.round(z['guides'].reshape(-1, 3) * SIZE).astype(int), 0, SIZE - 1)
            v = -d[idx[:, 0], idx[:, 1], idx[:, 2]]
            r = z['guide_radius_mm'].reshape(-1) / 0.5
            stats.append((float(np.median(v - r)), float((v > 0).mean()), int(len(v))))
    return patient, len(items), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    plan = json.loads(PLAN.read_text())['datasets']['PARSE-simp2-radius']
    index = {r['sample_id']: r for r in csv.DictReader(INDEX.open())}
    by_patient = defaultdict(list)
    for split, ids in (('train', plan['train_ids']), ('val', plan['val_ids'])):
        (CACHE / split / 'sdf').mkdir(exist_ok=True)
        for s in ids:
            r = index[s]
            by_patient[r['patient_id']].append((s, split, (int(r['start_d']), int(r['start_h']), int(r['start_w']))))
    jobs = sorted(by_patient.items())[:a.limit or None]
    allstats, n = [], 0
    with Pool(a.workers) as pool:
        for k, (patient, count, stats) in enumerate(pool.imap_unordered(patient_job, jobs)):
            n += count
            allstats += stats
            print(f'{k + 1}/{len(jobs)} {patient}: {count} patches', flush=True)
    s = np.array([x[0] for x in allstats])
    res = dict(definition=__doc__, patients=len(jobs), patches=n, clip_in=CLIP_IN, clip_out=CLIP_OUT, scale=SCALE, margin=MARGIN,
               guide_check=dict(patches_with_edges=len(allstats), median_of_patch_median_minus_sdf_minus_radius_vox=float(np.median(s)) if len(s) else None,
                                p10=float(np.percentile(s, 10)) if len(s) else None, p90=float(np.percentile(s, 90)) if len(s) else None,
                                guide_inside_mask_median=float(np.median([x[1] for x in allstats])) if allstats else None))
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / ('sdf_cache_smoke.json' if a.limit else 'sdf_cache.json')).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'definition'}, indent=1))


if __name__ == '__main__':
    main()
