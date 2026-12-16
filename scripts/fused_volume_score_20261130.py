#!/usr/bin/env python3
"""Option 1 vs the stitcher on the same model output (30 Nov 2026, CPU): paired volume scores.

  S  the current spline stitcher (stitch_splines_20261117: patch_splines -> stitch -> 2 mm cleaning -> export_graph)
     on per-patch rows of a decoding (--rows-dir);
  F  the fused decode of scripts/fused_volume_decode_20261130.py (--fused): global nodes protected (as the stitcher's
     predicted nodes), crossing points unprotected (as its cut points), every kept edge chained along its curve, then
     the same 2 mm cleaning (simplify, scale 2).
Both scored by stitch_volume_20261112.score (vertex polylines, = the stitcher's 'vertices' scores) against the same
2 mm GT; plus, at 1.5 mm, the share of the predicted length on the GT that lies in the largest piece (connected
length), and for F the degree of the crossing points before cleaning (2 = joined across the window face, 1 = an edge
on one side only). Paired bootstrap over volumes (2000 resamples). Validation volumes only measure; nothing is chosen.
usage: fused_volume_score_20261130.py --rows-dir DIR --fused DIR --out FILE [--entry PARSE-simp2]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

TOL = 1.5
KEYS = ['node_precision', 'node_recall', 'node_f1', 'edge_precision', 'edge_recall', 'edge_f1', 'centreline_precision', 'centreline_recall',
        'beta0_abs_error', 'beta1_abs_error', 'nodes_per_volume', 'edges_per_volume']
CTX = {}


def connected_share(graph, gt_tree):
    nodes, edges = graph
    if not edges:
        return 0.0, 0
    p = np.asarray([(u, v) for u, v, _ in edges])
    m = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(len(nodes), len(nodes)))
    n, lab = connected_components(m, directed=False)
    length = np.zeros(n)
    for u, _, poly in edges:
        q = sample_polyline_by_arclength(np.asarray(poly, float), 0.5)
        on = np.isfinite(gt_tree.query(q, distance_upper_bound=TOL)[0])
        length[lab[u]] += 0.5 * on.sum()
    return float(length.max() / length.sum()) if length.sum() else 0.0, int(n)


def one(patient):
    a, meta = CTX['a'], CTX['meta']
    g, A, _ = S.volume_gt_dense(CTX['source_root'], patient)
    simplify(g, 2.0)
    gt = g.graph()
    gt_tree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in gt[1]]))
    # S: the stitcher on the rows
    th = meta[patient].get('decoding', {}).get('record_thresholds') or CTX['thresholds']
    rows = pickle.loads((a.rows_dir / 'overlap' / f"{patient}-node{th['node']:g}.pkl").read_bytes())
    patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, th['node'], th['edge'])) for r in rows]
    gs, spl, _ = SS.stitch(patches, meta[patient]['starts'], A)
    simplify(gs, SS.SCALE)
    nodes, edges, _ = SS.export_graph(gs, spl)
    s_graph = (nodes, [(x, y, p) for x, y, p, _ in edges])
    # F: the fused decode
    doc = pickle.loads((a.fused / f'{patient}.pkl').read_bytes())
    assert np.allclose(np.asarray(doc['A']), A), patient
    assert doc['thresholds'] == dict(node=th['node'], edge=th['edge']), (doc['thresholds'], th)
    gf = S.Volume()
    ids = [gf.add(np.asarray(p, float), boundary=bool(pr)) for p, pr in zip(doc['nodes_mm'], doc['protected'])]
    deg = Counter()
    for i, j, _, _, c in doc['edges']:
        deg[i] += 1
        deg[j] += 1
        if i != j:
            gf.chain(ids[i], [np.asarray(q, float) for q in c[1:-1]], ids[j])
    cross_deg = Counter(min(deg[k], 3) for k in range(doc['n_global'], len(ids)))
    simplify(gf, SS.SCALE)
    f_graph = gf.graph()
    res = {}
    for name, graph in (('S', s_graph), ('F', f_graph)):
        sc = S.score(graph, gt)
        share, pieces = connected_share(graph, gt_tree)
        res[name] = dict(score={k: int(v) for k, v in sc.items()}, largest_piece_share=share, pieces=pieces)
    res['F_info'] = dict(crossing_degree={str(k): v for k, v in sorted(cross_deg.items())}, n_global=doc['n_global'], n_crossing=doc['n_crossing'],
                         kept_edges=len(doc['edges']), pairs_two_windows=doc['pairs_two_windows'], seconds=doc['seconds'])
    print(patient, ' | '.join(f"{n}: node F1 {2 * r['score']['node_tp'] / max(1, r['score']['nodes'] + r['score']['gt_nodes']):.3f} edge F1 "
                              f"{2 * r['score']['edge_tp'] / max(1, r['score']['edges'] + r['score']['gt_edges']):.3f} cl P/R "
                              f"{r['score']['cl_pred_ok'] / max(1, r['score']['cl_pred']):.3f}/{r['score']['cl_gt_ok'] / max(1, r['score']['cl_gt']):.3f} "
                              f"b0 {r['score']['beta0']} b1 {r['score']['beta1']} largest {r['largest_piece_share']:.3f}" for n, r in res.items() if n != 'F_info'),
          res['F_info']['crossing_degree'], flush=True)
    return patient, res


def paired(per, B=2000, seed=261130):
    pts = sorted(per)
    pool = lambda arm, idx: S.pooled([per[pts[i]][arm]['score'] for i in idx])  # noqa: E731
    share = lambda arm, idx: float(np.mean([per[pts[i]][arm]['largest_piece_share'] for i in idx]))  # noqa: E731
    base_idx = list(range(len(pts)))
    keys = KEYS + ['largest_piece_share']
    val = lambda arm, idx: {**{k: pool(arm, idx)[k] for k in KEYS}, 'largest_piece_share': share(arm, idx)}  # noqa: E731
    base = {k: val('F', base_idx)[k] - val('S', base_idx)[k] for k in keys}
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(len(pts), size=len(pts))
        f, s = val('F', idx), val('S', idx)
        for k in keys:
            boot[k].append(f[k] - s[k])
    better = {}
    for k in keys:
        one_ = lambda arm, p: val(arm, [pts.index(p)])[k]  # noqa: E731
        better[k] = sum(one_('F', p) > one_('S', p) for p in pts)
    return {k: dict(point=float(base[k]), ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))], f_higher=int(better[k]))
            for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows-dir', type=Path, required=True)
    ap.add_argument('--fused', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    meta = S.load_meta(a.rows_dir / 'overlap')
    patients = sorted(p for p in meta if (a.fused / f'{p}.pkl').exists())
    first = pickle.loads((a.fused / f'{patients[0]}.pkl').read_bytes())
    CTX.update(a=a, meta=meta, source_root=source_root, thresholds=first['thresholds'])
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(patients))) as pool:
        per = dict(pool.map(one, patients))
    pooled = {arm: {**S.pooled([per[p][arm]['score'] for p in patients]),
                    'largest_piece_share': float(np.mean([per[p][arm]['largest_piece_share'] for p in patients]))} for arm in ('S', 'F')}
    comp = paired(per) if len(patients) > 1 else None
    out = dict(definition=__doc__, rows_dir=str(a.rows_dir), fused=str(a.fused), patients=patients, pooled=pooled, f_minus_s=comp, per_volume=per)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for arm, r in pooled.items():
        print(f"POOLED {arm}: node P/R/F1 {r['node_precision']:.3f}/{r['node_recall']:.3f}/{r['node_f1']:.3f} edge P/R/F1 {r['edge_precision']:.3f}/"
              f"{r['edge_recall']:.3f}/{r['edge_f1']:.3f} cl P/R {r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} "
              f"|b1| {r['beta1_abs_error']:.1f} largest piece {r['largest_piece_share']:.3f} nodes {r['nodes_per_volume']:.0f} edges {r['edges_per_volume']:.0f}", flush=True)
    if comp:
        print('F - S', ' '.join(f"{k} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({d['f_higher']}/{len(patients)})" for k, d in comp.items()), flush=True)


if __name__ == '__main__':
    main()
