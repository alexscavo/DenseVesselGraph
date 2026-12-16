#!/usr/bin/env python3
"""How much of the real vessels do we recover per patch (no stitching) vs over the whole volume? (2 Dec 2026, CPU;
validation, diagnostic only; user question.) Same 8 validation volumes, same GT (2 mm simplified, sampled every
0.5 mm), "recovered" = a predicted curve within 1.5 mm (the scorer's centreline tolerance).
  union      every kept edge of every overlap-grid patch, whole curve inside its window, no stitching, no core cut
             (per-patch rows of the adopted decoding): how much of the tree ANY patch draws;
  own window each patch alone: of the GT inside its own 64^3 window, the share its own kept edges cover; reported by
             the GT point's distance to the nearest window face (0-6, 6-12, 12-20, 20-32 voxels; the core of a patch
             starts 12 voxels in), pooled over all patches that contain GT;
  d1         Direction 1 traced-only graph (its training-chosen point), on exactly the same GT points (for 'own window':
             the same GT points of each window, so both are measured on identical samples);
  stitched   the current spline stitcher at the same operating point as the union (what stitching keeps).
Operating points: per-patch 0.20 / 0.75 (re-chosen on training volumes) and 0.30 / 0.80 (the run's own); Direction 1
0.20 / 0.70 (its own); also the union at Direction 1's 0.20 / 0.70 so that thresholds are matched.
usage: patch_vs_volume_recall_20261202.py --rows DIR --d1 DIR --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from diagnose_volume_breaks_20261130 import sample_graph  # noqa: E402

SIZE, TOL = 64, 1.5
FACE_BINS = [0, 6, 12, 20, 33]
POINTS = [(0.2, 0.75), (0.3, 0.8), (0.2, 0.7)]
CTX = {}


def patch_curves(row, t, e, A):
    if row['edge_scores'] is None or not len(row['pairs']):
        return np.zeros((0, 3))
    keep = row['node_scores'] >= t
    ok = keep[row['pairs'][:, 0]] & keep[row['pairs'][:, 1]] & (row['edge_scores'] >= e)
    if not ok.any():
        return np.zeros((0, 3))
    st = np.asarray(row['start'], float)
    C = np.asarray(row['curves'], float)[ok] * SIZE + st  # (k, 64, 3) voxels
    return np.concatenate([S.densify(c @ A.T, 0.5) for c in C])


def one(patient):
    a = CTX['a']
    gt, tree, A = M.gt_of(patient)
    Ainv = np.linalg.inv(A)
    V, _ = sample_graph(*gt)
    Vv = V @ Ainv.T
    d1 = M.graph_d1(a.d1, patient, 0.2, 0.7, {}, traced_only=True)
    d1pts = np.concatenate([S.densify(np.asarray(p, float), 0.5) for _, _, p in d1[1]])
    d1_cov = np.isfinite(cKDTree(d1pts).query(V, distance_upper_bound=TOL)[0])
    res = dict(patient=patient, gt_samples=int(len(V)), d1_recall=float(d1_cov.mean()))
    cache = {}
    for t, e in POINTS:
        key = f'{t:g}/{e:g}'
        if t not in cache:
            cache.clear()
            cache[t] = pickle.loads((a.rows / 'overlap' / f'{patient}-node{t:g}.pkl').read_bytes())
        rows = cache[t]
        allpts, own = [], dict(gt=np.zeros(len(FACE_BINS) - 1), patch=np.zeros(len(FACE_BINS) - 1), d1=np.zeros(len(FACE_BINS) - 1))
        for r in rows:
            st = np.asarray(r['start'], float)
            inside = np.all((Vv >= st - 0.5) & (Vv < st + SIZE - 0.5), axis=1)
            pc = patch_curves(r, t, e, A)
            if len(pc):
                allpts.append(pc)
            if not inside.any():
                continue
            fd = np.minimum(Vv[inside] - (st - 0.5), (st + SIZE - 0.5) - Vv[inside]).min(1)
            b = np.clip(np.searchsorted(FACE_BINS, fd, side='right') - 1, 0, len(FACE_BINS) - 2)
            cov = np.isfinite(cKDTree(pc).query(V[inside], distance_upper_bound=TOL)[0]) if len(pc) else np.zeros(int(inside.sum()), bool)
            own['gt'] += np.bincount(b, minlength=len(FACE_BINS) - 1)
            own['patch'] += np.bincount(b, weights=cov, minlength=len(FACE_BINS) - 1)
            own['d1'] += np.bincount(b, weights=d1_cov[inside], minlength=len(FACE_BINS) - 1)
        union = np.concatenate(allpts) if allpts else np.zeros((0, 3))
        u_cov = np.isfinite(cKDTree(union).query(V, distance_upper_bound=TOL)[0]) if len(union) else np.zeros(len(V), bool)
        u_prec = float(np.mean(np.isfinite(tree.query(union, distance_upper_bound=TOL)[0]))) if len(union) else 0.0
        st_graph = M.graph_baseline(a.rows, patient, t, e, {})
        sp = np.concatenate([S.densify(np.asarray(p, float), 0.5) for _, _, p in st_graph[1]])
        s_cov = np.isfinite(cKDTree(sp).query(V, distance_upper_bound=TOL)[0])
        res[key] = dict(union_recall=float(u_cov.mean()), union_precision=u_prec, union_mm=float(len(union) * 0.5),
                        stitched_recall=float(s_cov.mean()), union_not_stitched=float(np.mean(u_cov & ~s_cov)),
                        d1_not_union=float(np.mean(d1_cov & ~u_cov)), union_not_d1=float(np.mean(u_cov & ~d1_cov)),
                        own_window={k: v.tolist() for k, v in own.items()})
    print(patient, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'own_window'}) for k, v in res.items()}), flush=True)
    return patient, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']),
                 meta={str(a.rows): S.load_meta(a.rows / 'overlap')})
    CTX.update(a=a)
    patients = sorted(M.CTX['meta'][str(a.rows)])
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(patients))) as pool:
        per = dict(pool.map(one, patients))
    w = np.asarray([per[p]['gt_samples'] for p in patients], float)
    summ = dict(d1_recall=float(np.average([per[p]['d1_recall'] for p in patients], weights=w)))
    for t, e in POINTS:
        key = f'{t:g}/{e:g}'
        s = {k: float(np.average([per[p][key][k] for p in patients], weights=w))
             for k in ('union_recall', 'stitched_recall', 'union_not_stitched', 'd1_not_union', 'union_not_d1')}
        s['union_precision'] = float(np.mean([per[p][key]['union_precision'] for p in patients]))
        own = {k: np.sum([per[p][key]['own_window'][k] for p in patients], axis=0) for k in ('gt', 'patch', 'd1')}
        s['own_window_by_face_distance'] = {f'{FACE_BINS[i]}-{FACE_BINS[i + 1]} vox': dict(patch=float(own['patch'][i] / own['gt'][i]), d1=float(own['d1'][i] / own['gt'][i]))
                                            for i in range(len(FACE_BINS) - 1)}
        s['own_window_all'] = dict(patch=float(own['patch'].sum() / own['gt'].sum()), d1=float(own['d1'].sum() / own['gt'].sum()))
        summ[key] = s
    a.out.write_text(json.dumps(dict(definition=__doc__, patients=patients, summary=summ, per_volume=per), indent=1, default=float) + '\n')
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == '__main__':
    main()
