#!/usr/bin/env python3
"""Radius targets for the IXI-simp2 patches (9 Dec 2026; user: "Can you try to use the best head for now on ixi?";
docs/research/radius_20261208.md "IXI").

IXI graphs carry no radius (vedo_original centrelines of the annotated masks), so the label is computed from the mask,
with the same definition as PARSE's Kimimaro radius (distance from a skeleton voxel to the nearest background voxel of
the binary mask; checked on PARSE: -SDF at the guide points = Kimimaro radius, median difference 0.00 voxel):
  guide_radius_mm (E, 64) float32 = max, over the 3x3x3 voxels around the nearest voxel of each guide point, of the
  Euclidean distance transform of the FULL-volume mask (vascular_graph_sources/.../seg, true anisotropic spacing,
  0.47 x 0.47 x 0.8 mm), i.e. the value on the medial ridge next to the GT centreline point.
build  New cache folder (nothing existing is modified): raw / seg / vtp symlink the IXI-simp2 cache files (resolved), and
       spline/<id>.npz = the IXI-simp2 targets plus guide_radius_mm. Checks: each patch crop of the full mask equals
       the patch seg file voxel for voxel; share of guide voxels inside the mask; ridge vs direct EDT value.
plan   Plan entry IXI-simp2-radius = IXI-simp2 with root = the new cache (same ids); plan.json backed up first.
usage: radius_cache_ixi_20261209.py build|plan --work DIR --out-cache DIR [--workers N] [--limit N]
"""
import argparse
import os
import csv
import json
import shutil
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
IXI = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI')
BASE_CACHE = IXI / 'transfer_splines_k8_loops_simp2mm_20261110'
INDEX = IXI / 'transfer_splines_k8_loops_20261105/patch_index.csv'  # the patches IXI-simp2 simplifies (same ids)
SEG = IXI / 'vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_20261105/seg'
# 9 Dec 2026: 120 of the 170 labelsTr files the SEG symlinks point to were purged from SCRATCH; restored from STORE
# (IXI.tar.zst) into a new folder by cluster/jean_zay/restore_ixi_labels_prepost.slurm. Used only for broken links;
# the crop check (patch crop == patch seg file) confirms they are the masks the patches were cut from.
RESTORED = IXI / 'labelsTr_restored_20261209'


def mask_path(patient):
    link = SEG / f'{patient}.nii.gz'
    if link.exists():
        return link
    alt = RESTORED / Path(os.readlink(link)).name
    assert alt.exists(), (link, alt)
    return alt
ENTRY, NEW_ENTRY, SIZE = 'IXI-simp2', 'IXI-simp2-radius', 64


def patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    patient, items, out = job
    img = nib.load(str(mask_path(patient)))
    vol = np.asarray(img.dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)  # mm to the nearest background voxel centre
    ridge = maximum_filter(edt, size=3)
    shape = np.array(vol.shape)
    stats = dict(inside=[], direct=[], radius={'train': [], 'val': []}, mismatch=0)
    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = BASE_CACHE / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        start = np.array(start)
        assert (start >= 0).all() and (start + SIZE <= shape).all(), (s, start, shape)
        crop = vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        patch = np.asarray(nib.load(str(BASE_CACHE / split / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            stats['mismatch'] += 1
        d = dict(np.load(BASE_CACHE / split / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)
        if len(g):
            idx = np.clip(np.round(start + g.reshape(-1, 3) * SIZE).astype(int), 0, shape - 1)
            r = ridge[idx[:, 0], idx[:, 1], idx[:, 2]]
            d['guide_radius_mm'] = r.reshape(len(g), 64).astype(np.float32)
            stats['inside'].append(vol[idx[:, 0], idx[:, 1], idx[:, 2]])
            stats['direct'].append(edt[idx[:, 0], idx[:, 1], idx[:, 2]] - r)
            stats['radius'][split].append(r)
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)
        np.savez(out / split / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    return patient, len(items), zooms, stats['mismatch'], cat(stats['inside']), cat(stats['direct']), {k: cat(v) for k, v in stats['radius'].items()}


def build(a):
    plan = json.loads(PLAN.read_text())['datasets'][ENTRY]
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    index = {r['sample_id']: r for r in csv.DictReader(INDEX.open())}
    by_patient = defaultdict(list)
    for split, ids in (('train', plan['train_ids']), ('val', plan['val_ids'])):
        for s in ids:
            row = index[s]
            assert row['split'] == split, (s, row['split'], split)
            by_patient[row['patient_id']].append((s, split, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for split in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / split / k).mkdir(parents=True)
    jobs = [(p, items, out) for p, items in sorted(by_patient.items())]
    if a.limit:
        jobs = jobs[:a.limit]
    inside, direct, radii, zooms, mismatch, n = [], [], {'train': [], 'val': []}, set(), 0, 0
    with Pool(a.workers) as pool:
        for k, (patient, count, z, mm, ins, dr, rad) in enumerate(pool.imap_unordered(patient_job, jobs)):
            n += count; mismatch += mm; zooms.add(z); inside.append(ins); direct.append(dr)
            for s in radii:
                radii[s].append(rad[s])
            print(f'{k + 1}/{len(jobs)} {patient}: {count} patches, crop mismatches {mm}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (BASE_CACHE / f).exists():
            shutil.copy(BASE_CACHE / f, out / f)
    ins, dr = np.concatenate(inside), np.concatenate(direct)
    q = lambda x, ps: {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}
    res = dict(definition=__doc__, out=str(out), patients=len(jobs), patches=n, spacings_mm=sorted(zooms),
               crop_mismatches=mismatch, guide_points=int(len(ins)), guide_voxel_inside_mask=float(ins.mean()),
               direct_minus_ridge_mm=q(dr, (1, 10, 50, 90)))
    for s in radii:
        x = np.concatenate(radii[s]) if radii[s] else np.zeros(0)
        res[f'radius_mm_{s}'] = dict(q(x, (1, 10, 25, 50, 75, 90, 99, 100)), points=int(len(x)), zero_share=float((x <= 0).mean()) if len(x) else None)
    name = 'radius_cache_smoke.json' if a.limit else 'radius_cache.json'
    (a.work / name).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'definition'}, indent=1))
    if mismatch:
        raise SystemExit(f'{mismatch} patch crops differ from their seg files')


def add_plan(a):
    doc = json.loads(PLAN.read_text())
    if NEW_ENTRY in doc['datasets']:
        raise SystemExit(f'{NEW_ENTRY} already in the plan')
    shutil.copy(PLAN, a.work / 'plan.json.backup')
    e = dict(doc['datasets'][ENTRY])
    e.update(root=str(a.out_cache), design=e['design'] + '; plus guide_radius_mm (per guide point, mm, from the mask EDT) for '
             'the radius head (9 Dec 2026, scripts/radius_cache_ixi_20261209.py)')
    doc['datasets'][NEW_ENTRY] = e
    PLAN.write_text(json.dumps(doc, indent=1) + '\n')
    print('plan entry added', NEW_ENTRY, len(e['train_ids']), len(e['val_ids']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('build', 'plan'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out-cache', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0, help='smoke: first N patients only')
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    dict(build=build, plan=add_plan)[a.cmd](a)
