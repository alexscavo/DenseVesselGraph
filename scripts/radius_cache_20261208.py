#!/usr/bin/env python3
"""Radius targets for the PARSE-simp2 patches (8 Dec 2026; radius head v0, docs/research/radius_20261208.md).

build  New cache folder (nothing existing is modified): for every training and validation patch of PARSE-simp2,
       raw / seg / vtp are symlinks to the base cache and spline/<id>.npz = the base targets plus
         guide_radius_mm  (E, 64) float32: at each of the 64 guide points of every GT edge, the radius (mm) of the
                          nearest raw GT sample (Trexplorer centrelines with per-point radius, sampled every 0.5 mm by
                          vessel_graph_tool; the same lookup as node_radius_mm of the thick pilot).
       Patch voxel = start (patches/patch_index.csv) + 64 * normalised guide point. Records the guide-to-sample
       distance (how well the lookup fits) and the training radius distribution (the head's initial bias).
plan   Plan entry PARSE-simp2-radius = PARSE-simp2 with root = the new cache (same ids); plan.json backed up first.
usage: radius_cache_20261208.py build|plan --work DIR --out-cache DIR [--workers N]
"""
import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
INDEX = BASE / 'patches/patch_index.csv'
BASE_CACHE = BASE / 'transfer_splines_k8_loops_simp2mm_20261128'
ENTRY, NEW_ENTRY, SIZE = 'PARSE-simp2', 'PARSE-simp2-radius', 64


def patient_job(job):
    from scipy.spatial import cKDTree
    from thick_pilot_data_20261207 import gt_samples
    patient, items, out = job
    q, r, aff = gt_samples(patient)
    tree = cKDTree(q)
    dists, radii = [], {'train': [], 'val': []}
    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            (out / split / k / name).symlink_to((BASE_CACHE / split / k / name).resolve())
        d = dict(np.load(BASE_CACHE / split / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)  # (E, 64, 3) normalised patch coordinates
        if len(g):
            vox = np.asarray(start, float) + g.reshape(-1, 3) * SIZE
            world = vox @ aff[:3, :3].T + aff[:3, 3]
            dist, j = tree.query(world)
            d['guide_radius_mm'] = r[j].reshape(len(g), 64).astype(np.float32)
            dists.append(dist)
            radii[split].append(r[j])
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)
        np.savez(out / split / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    return patient, cat(dists), {k: cat(v) for k, v in radii.items()}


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
    dists, radii = [], {'train': [], 'val': []}
    with Pool(a.workers) as pool:
        for n, (patient, dist, rad) in enumerate(pool.imap_unordered(patient_job, jobs)):
            dists.append(dist)
            for k in radii:
                radii[k].append(rad[k])
            print(f'{n + 1}/{len(jobs)} {patient}: guide-to-sample distance max {dist.max() if len(dist) else 0:.3f} mm', flush=True)
    for f in ('generation_config.json', 'source_manifest.json'):
        if (BASE_CACHE / f).exists():
            shutil.copy(BASE_CACHE / f, out / f)
    dist = np.concatenate(dists)
    q = lambda x, ps: {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}
    res = dict(definition=__doc__, out=str(out), patients=len(jobs), patches=sum(len(j[1]) for j in jobs),
               guide_points=int(len(dist)), guide_to_sample_mm=dict(q(dist, (50, 90, 99, 99.9, 100)),
                                                                     over_0p5=float((dist > 0.5).mean()), over_1=float((dist > 1.0).mean())))
    for k in radii:
        x = np.concatenate(radii[k]) if radii[k] else np.zeros(0)
        res[f'radius_mm_{k}'] = dict(q(x, (1, 10, 25, 50, 75, 90, 99, 100)), points=int(len(x)), mean_log=float(np.log(x).mean()) if len(x) else None)
    (a.work / 'radius_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'definition'}, indent=1))


def add_plan(a):
    doc = json.loads(PLAN.read_text())
    if NEW_ENTRY in doc['datasets']:
        raise SystemExit(f'{NEW_ENTRY} already in the plan')
    shutil.copy(PLAN, a.work / 'plan.json.backup')
    e = dict(doc['datasets'][ENTRY])
    e.update(root=str(a.out_cache), design=e['design'] + '; plus guide_radius_mm (per guide point, mm) for the radius head '
             '(8 Dec 2026, scripts/radius_cache_20261208.py)')
    doc['datasets'][NEW_ENTRY] = e
    PLAN.write_text(json.dumps(doc, indent=1) + '\n')
    print('plan entry added', NEW_ENTRY, len(e['train_ids']), len(e['val_ids']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('build', 'plan'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out-cache', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='smoke: first N patients only')
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    dict(build=build, plan=add_plan)[a.cmd](a)
