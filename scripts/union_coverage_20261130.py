#!/usr/bin/env python3
"""How much of the GT tree do the overlapping patches see before stitching? (30 Nov 2026, CPU, diagnostic only.)

For each PARSE validation volume, with the adopted rows (thresholds 0.30 / 0.80): every KEPT patch edge (64-sample
curve, whole patch, mm), split into the part inside its patch's core (what the stitcher keeps) and the part outside
it (thrown away; another patch owns that region). GT = 2 mm simplified tree sampled every 0.5 mm, as the diagnosis.
Reports, at 1.5 mm: share of the GT covered by the final stitched graph, by the core parts, by the whole kept curves
(union over patches), and by the outside parts only where the final graph does not cover the GT; and the share of
kept-curve samples on the GT for the core and the outside parts (a precision proxy: 64 samples per curve, not
length-weighted). usage: union_coverage_20261130.py --export DIR --rows-dir DIR --out FILE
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
import stitch_volume_20261112 as S  # noqa: E402
from diagnose_volume_breaks_20261130 import sample_graph  # noqa: E402
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402
from parse_volume_edges_20261130 import ours  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

TOL, SIZE = 1.5, 64
CTX = {}


def one(patient):
    a, meta, nt, et = CTX['a'], CTX['meta'], CTX['nt'], CTX['et']
    (pn, pe), A, _ = ours(a.export / f'{a.entry}-{patient}.json')
    final = np.concatenate([sample_polyline_by_arclength(np.asarray(p, float), 0.5) for _, _, p in pe])
    g, _, _ = S.volume_gt_dense(CTX['source_root'], patient)
    simplify(g, 2.0)
    V, _ = sample_graph(*g.graph())
    bounds = S.core_bounds(meta[patient]['starts'])
    core, out = [], []
    for r in pickle.loads((a.rows_dir / 'overlap' / f'{patient}-node{nt:g}.pkl').read_bytes()):
        if r['edge_scores'] is None or not len(r['pairs']):
            continue
        keep = r['node_scores'] >= nt
        ok = keep[r['pairs'][:, 0]] & keep[r['pairs'][:, 1]] & (r['edge_scores'] >= et)
        if not ok.any():
            continue
        st = np.asarray(r['start'], float)
        vox = (np.asarray(r['curves'], float)[ok] * SIZE + st).reshape(-1, 3)
        lo = np.array([bounds[k][int(st[k])][0] for k in range(3)])
        hi = np.array([bounds[k][int(st[k])][1] for k in range(3)])
        inside = np.all(vox >= lo, 1) & np.all(vox < hi, 1)
        core.append(vox[inside] @ A.T)
        out.append(vox[~inside] @ A.T)
    core, out = np.concatenate(core), np.concatenate(out)
    near = lambda pts, ref: np.isfinite(cKDTree(ref).query(pts, distance_upper_bound=TOL)[0])  # noqa: E731
    f, c, o = near(V, final), near(V, core), near(V, out)
    tg = cKDTree(V)
    on = lambda pts: float(np.mean(np.isfinite(tg.query(pts, distance_upper_bound=TOL)[0])))  # noqa: E731
    res = dict(patient=patient, gt_by_final=float(f.mean()), gt_by_core=float(c.mean()), gt_by_union=float((c | o).mean()),
               gt_by_outside_not_final=float((o & ~f).mean()), core_samples_on_gt=on(core), outside_samples_on_gt=on(out),
               core_samples=int(len(core)), outside_samples=int(len(out)))
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--rows-dir', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    meta = S.load_meta(a.rows_dir / 'overlap')
    th = meta[sorted(meta)[0]]['decoding']['record_thresholds']
    CTX.update(a=a, meta=meta, source_root=source_root, nt=th['node'], et=th['edge'])
    with mp.get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))) as pool:
        per = pool.map(one, sorted(meta))
    mean = {k: float(np.mean([r[k] for r in per])) for k in per[0] if k != 'patient'}
    a.out.write_text(json.dumps(dict(definition=__doc__, thresholds=th, mean=mean, per_volume=per), indent=1) + '\n')
    print('MEAN', json.dumps(mean), flush=True)


if __name__ == '__main__':
    main()
