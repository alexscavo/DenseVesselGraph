#!/usr/bin/env python3
"""How biased is the IXI radius-label procedure? Tested on PARSE, where reference radii exist (9 Dec 2026, CPU).

IXI labels (scripts/radius_cache_ixi_20261209.py): Euclidean distance transform (EDT, mm, true spacing) of the full
mask, then a 3x3x3 maximum filter ("ridge"), read at the nearest voxel of each GT guide point. The filter is there
because IXI's centreline points are not on the EDT ridge (IXI build: direct - ridge median -0.137 mm, p10 -0.458 mm).
Here the same procedure is applied to PARSE masks (sources/seg, 0.5 mm isotropic) at the guide points of the PARSE
radius cache (radius_cache_20261208, guide_radius_mm = the PARSE GT radius, Kimimaro; on PARSE EDT at the guide points
= that radius, median difference 0.00 voxel, per the IXI cache docstring), for two point sets:
  on_ridge  the GT guide points as they are (PARSE skeleton points): measures the filter's pure upward bias;
  shifted   each point moved by one random voxel in its 26-neighbourhood (a simple model of off-ridge centrelines):
            measures how well direct EDT and the filtered value recover the radius.
Errors (label - GT radius, mm), by GT radius bin and for points within 2 mm of a patch junction (degree >= 3,
not a boundary node) vs the rest. Training patients only (the first 8 of the radius cache's training patches).
usage: radius_label_bias_parse_20261209.py --out JSON [--patients N]
"""
import argparse
import csv
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
CACHE = BASE / 'radius_cache_20261208' / 'train' / 'spline'
INDEX = BASE / 'patches' / 'patch_index.csv'
SIZE = 64
BINS = [0, 0.5, 1, 2, 3, 5, 100]


def patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    from scipy.spatial import cKDTree
    pid, items, seed = job
    img = nib.load(str(BASE / 'sources' / 'seg' / f'{pid}.nii.gz'))
    vol = np.asarray(img.dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)
    ridge = maximum_filter(edt, size=3)
    shape = np.array(vol.shape)
    rng = np.random.default_rng(seed)
    nb = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
    out = defaultdict(list)
    for s, start in items:
        d = np.load(CACHE / f'{s}.npz', allow_pickle=False)
        g, r = d['guides'].astype(float), d['guide_radius_mm'].astype(float)
        if not len(g):
            continue
        idx = np.clip(np.round(start + g.reshape(-1, 3) * SIZE).astype(int), 0, shape - 1)
        sh = np.clip(idx + nb[rng.integers(0, len(nb), len(idx))], 0, shape - 1)
        nodes, edges = d['nodes'].astype(float) * SIZE, d['edges']
        deg = np.bincount(edges.ravel(), minlength=len(nodes)) if len(edges) else np.zeros(len(nodes), int)
        junction = nodes[(deg >= 3) & ~d['boundary']]
        pts = g.reshape(-1, 3) * SIZE
        near = (cKDTree(junction).query(pts)[0] * zooms[0] <= 2.0) if len(junction) else np.zeros(len(pts), bool)
        out['gt'].append(r.ravel())
        out['near_junction'].append(near)
        for name, v in (('on_ridge', idx), ('shifted', sh)):
            out[f'{name}_direct'].append(edt[v[:, 0], v[:, 1], v[:, 2]])
            out[f'{name}_filtered'].append(ridge[v[:, 0], v[:, 1], v[:, 2]])
    return pid, {k: np.concatenate(v) for k, v in out.items()}


def stats(err):
    return dict(n=int(err.size), bias_mm=float(err.mean()), median_mm=float(np.median(err)), mae_mm=float(np.abs(err).mean()),
                p10=float(np.percentile(err, 10)), p90=float(np.percentile(err, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--patients', type=int, default=8)
    a = ap.parse_args()
    have = {p.stem for p in CACHE.glob('*.npz')}
    rows = [r for r in csv.DictReader(INDEX.open()) if r['sample_id'] in have]
    by = defaultdict(list)
    for r in rows:
        by[r['patient_id']].append((r['sample_id'], np.array([int(r['start_d']), int(r['start_h']), int(r['start_w'])])))
    pats = sorted(by)[:a.patients]
    with Pool(min(4, len(pats))) as pool:
        res = pool.map(patient_job, [(p, by[p], 261209 + i) for i, p in enumerate(pats)])
    cat = {k: np.concatenate([x[1][k] for x in res]) for k in res[0][1]}
    gt, near = cat['gt'], cat['near_junction'].astype(bool)
    ok = gt > 0
    out = dict(definition=__doc__, patients=pats, patches=sum(len(by[p]) for p in pats), points=int(ok.sum()), variants={})
    for v in ('on_ridge_direct', 'on_ridge_filtered', 'shifted_direct', 'shifted_filtered'):
        err = cat[v] - gt
        x = dict(all=stats(err[ok]), near_junction=stats(err[ok & near]), away_from_junction=stats(err[ok & ~near]), by_radius={})
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = ok & (gt >= lo) & (gt < hi)
            if m.any():
                x['by_radius'][f'{lo}-{hi}'] = dict(stats(err[m]), rel_bias=float((err[m] / gt[m]).mean()))
        out['variants'][v] = x
        print(f'{v:18s} all: bias {x["all"]["bias_mm"]:+.3f} mm, MAE {x["all"]["mae_mm"]:.3f} | near junction bias {x["near_junction"]["bias_mm"]:+.3f} '
              f'(n {x["near_junction"]["n"]}) | away {x["away_from_junction"]["bias_mm"]:+.3f}', flush=True)
        print('   by GT radius: ' + ' | '.join(f'{k} mm {b["bias_mm"]:+.3f} ({100 * b["rel_bias"]:+.0f}%)' for k, b in x['by_radius'].items()), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
