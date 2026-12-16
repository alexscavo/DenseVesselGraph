#!/usr/bin/env python3
"""Our volume node / edge / curve scores for Trexplorer Super on the PARSE validation volumes, paired with our model
(30 Nov 2026).

Trexplorer's paper has no edge or curve metric of ours (its branch metric, parse_volume_branches_20261129.py, is the
closest to edges; its point metric, parse_volume_points_20261128.py, to curves). Here both models go through OUR scorers:
  node F1      one-to-one matching within 2 mm               } stitch_volume_20261112.score, unchanged (as in
  edge F1      both ends matched to the two ends of a GT edge } stitch_splines_20261117.py); each GT edge used once;
  centreline   precision / recall at 1.5 mm (0.5 mm samples)  } components (beta0) and independent loops (beta1);
  curve        our patch tables' Curve precision / recall / F1 (metrics/common_vessel_metrics.py, common_curve_*):
               every branch (chain between vertices of degree != 2) sampled every 0.25 mm by arc length
               (sample_polyline_by_arclength); a sample is supported when its exact distance to the other graph's
               continuous polylines is <= 1 mm; pooled over samples (and over volumes, as over patches there).
               Branches are regrouped on a Volume because contract_degree_two rejects the parallel edges and one-edge
               rings that stitched volumes can have; the distance test uses a KD-tree of segment midpoints and is
               checked against point_to_polyline_distance on 2,000 random samples per direction (curve_check_mismatch).
GT: the subject's full graph simplified at 2 mm ('gt2', stitch_volume_20261112.volume_gt(.., 2.0)) and unsimplified
  ('orig', volume_gt(.., None)).
Trexplorer: its predicted tree (Graph-Competitors .../jean_zay/val_compare_20261128.py dump; voxel frame of the NIfTI,
  checked here: the dump's target points lie on our GT polylines) -> mm with the volume's A = affine[:3, :3], as the GT
  -> nodes = points of degree != 2, edges = the chains between them (Volume.graph(), as for the GT). Variants:
  'gtrule'     the GT's own 2 mm simplification (simplify_graph_caches_20261110.simplify, nothing protected): forks
               closer than 2 mm merge, end stubs shorter than 2 mm go. Main comparison (the most favourable to
               Trexplorer, which was trained on the unsimplified trees);
  'protected'  the 2 mm cleaning our stitched graphs get (its forks and ends protected, as our stitcher protects
               predicted nodes: boundary=True);
  'raw'        no cleaning.
Ours: the exported stitched graphs (stitch_splines_20261117.py --export; record thresholds from monitor_train), edges as
  spline polylines at 0.1 mm: exactly the stitcher's 'spline' scores (checked against its saved pooled scores, --check).
Comparisons (pooled over volumes, as the stitcher; ours - Trexplorer paired over the volumes, bootstrap 2000, seed
  261130): gt2: ours vs Trexplorer gtrule / protected / raw; orig: ours vs Trexplorer raw.
Validation volumes only; the test volumes are not touched.
usage (DenseVesselGraph root, base Python of the pytorch module, CPU):
  parse_volume_edges_20261130.py --export DIR --trx PKL --out JSON [--check STITCHER_JSON] [--subjects N]
"""
import argparse
import itertools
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
from metrics.representation_geometry import point_to_polyline_distance, sample_polyline_by_arclength  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402
from stitch_splines_20261117 import spline_polyline  # noqa: E402

SCALE = 2.0
CURVE_STEP, CURVE_TOL, CHECK_N = 0.25, 1.0, 2000  # common_vessel_metrics: sample_spacing_mm, curve_threshold_mm
RATES = ['node_precision', 'node_recall', 'node_f1', 'edge_precision', 'edge_recall', 'edge_f1', 'centreline_precision',
         'centreline_recall', 'curve_precision', 'curve_recall', 'curve_f1']
ERRORS = ['beta0_abs_error', 'beta1_abs_error']
COUNTS = ['nodes_per_volume', 'edges_per_volume', 'beta0_per_volume', 'beta1_per_volume']
TRX = (('trx_raw', False, False), ('trx_protected', True, True), ('trx_gtrule', False, True))
PAIRS = (('gt2', 'trx_gtrule'), ('gt2', 'trx_protected'), ('gt2', 'trx_raw'), ('orig', 'trx_raw'))
CTX = {}


def xyz(v):
    import torch
    return np.asarray(torch.as_tensor(v).cpu(), float).reshape(3)


def tree_volume(G, A, protect):
    """Trexplorer's point graph as a stitcher Volume in mm; protect: its forks and ends marked as our stitcher marks
    predicted nodes."""
    U = G.to_undirected()
    g = S.Volume()
    ids = {n: g.add(xyz(a['position']) @ A.T, boundary=protect and U.degree(n) != 2) for n, a in U.nodes(data=True)}
    for u, v in U.edges():
        g.link(ids[u], ids[v])
    return g


def ours(path):
    doc = json.loads(path.read_text())
    nodes = np.asarray([n['xyz'] for n in doc['nodes']], float).reshape(-1, 3)
    edges = [(e['u'], e['v'], spline_polyline(np.asarray(e['spline']['knots'], float), np.asarray(e['spline']['controls'], float)))
             for e in doc['edges']]
    return (nodes, edges), np.asarray(doc['voxel_to_mm'], float), doc['thresholds']


# ------------------------------------------------------------------------------------------------ curve metric
def branch_polylines(graph):
    """The graph's polylines grouped into branches (chains between vertices of degree != 2; anchor-free rings whole),
    as contract_degree_two groups them for the Curve metric."""
    nodes, edges = graph
    g = S.Volume()
    ids = [g.add(p) for p in nodes]
    for a, b, p in edges:
        g.chain(ids[a], list(np.asarray(p, float)[1:-1]), ids[b])
    branches, rings = g.branches()
    return ([np.asarray([g.pos[k] for k in path]) for _, _, path in branches] +
            [np.asarray([g.pos[k] for k in ring + ring[:1]]) for ring in rings])


def samples(lines):
    return np.concatenate([sample_polyline_by_arclength(c, CURVE_STEP) for c in lines]) if lines else np.zeros((0, 3))


def near(points, lines, tol=CURVE_TOL):
    """Exact test 'distance to the continuous polylines <= tol' (the formula of point_to_polyline_distance). Segments
    are split to <= 1 mm first (S.densify keeps every vertex: same curves), so a segment within tol of a point has its
    midpoint within tol + 0.5 mm; only those candidates are evaluated."""
    pieces = [S.densify(np.asarray(c, float), 1.0) for c in lines]
    pieces = [p for p in pieces if len(p) > 1] + [np.repeat(p, 2, axis=0) for p in pieces if len(p) == 1]
    if not len(points) or not pieces:
        return np.zeros(len(points), bool)
    A = np.concatenate([p[:-1] for p in pieces])
    V = np.concatenate([np.diff(p, axis=0) for p in pieces])
    L2 = np.einsum('ij,ij->i', V, V)
    cand = cKDTree(A + V / 2).query_ball_point(points, tol + float(np.sqrt(L2.max())) / 2 + 1e-9)
    n = np.fromiter(map(len, cand), int, len(cand))
    qi = np.repeat(np.arange(len(points)), n)
    si = np.fromiter(itertools.chain.from_iterable(cand), int, int(n.sum()))
    W = points[qi] - A[si]
    t = np.clip(np.divide(np.einsum('ij,ij->i', W, V[si]), L2[si], out=np.zeros(len(si)), where=L2[si] > 0), 0.0, 1.0)
    R = W - t[:, None] * V[si]
    best = np.full(len(points), np.inf)
    np.minimum.at(best, qi, np.einsum('ij,ij->i', R, R))
    return np.sqrt(best) <= tol


def brute(points, lines, tol=CURVE_TOL):
    return np.min(np.stack([point_to_polyline_distance(points, c) for c in lines]), axis=0) <= tol


def curve_counts(pred_lines, pred_pts, gt_lines, gt_pts, rng):
    p_ok, g_ok = near(pred_pts, gt_lines), near(gt_pts, pred_lines)
    miss = 0
    for pts, ok, lines in ((pred_pts, p_ok, gt_lines), (gt_pts, g_ok, pred_lines)):
        if len(pts) and lines:
            i = rng.choice(len(pts), min(CHECK_N, len(pts)), replace=False)
            miss += int((brute(pts[i], lines) != ok[i]).sum())
    return dict(curve_pred=len(pred_pts), curve_pred_ok=int(p_ok.sum()), curve_gt=len(gt_pts), curve_gt_ok=int(g_ok.sum()),
                curve_check_mismatch=miss)


def pooled(rows):
    out = S.pooled(rows)
    t = {k: sum(r[k] for r in rows) for k in ('curve_pred', 'curve_pred_ok', 'curve_gt', 'curve_gt_ok', 'curve_check_mismatch')}
    p, r = t['curve_pred_ok'] / max(1, t['curve_pred']), t['curve_gt_ok'] / max(1, t['curve_gt'])
    out.update(curve_precision=p, curve_recall=r, curve_f1=2 * p * r / (p + r) if p + r else 0.0, curve_check_mismatch=t['curve_check_mismatch'])
    return out


# ------------------------------------------------------------------------------------------------ per volume
def one(patient):
    G, T = CTX['trx'][patient]
    g, A, full = S.volume_gt_dense(CTX['source_root'], patient)
    ref = np.concatenate([np.asarray(p, float) for p in full.edge_polylines])
    frame = float(cKDTree(ref).query(np.stack([xyz(a['position']) for _, a in T.nodes(data=True)]))[0].max())
    if frame > 0.01:
        raise SystemExit(f'{patient}: Trexplorer target points {frame:.3f} voxel from our GT: frames differ')
    gt = dict(orig=g.graph())  # = volume_gt(.., None): no simplification call
    gt_ops = simplify(g, SCALE)[0]
    gt['gt2'] = g.graph()      # = volume_gt(.., 2.0)
    mine, M, thresholds = ours(CTX['export'] / f"{CTX['entry']}-{patient}.json")
    if not np.allclose(M, A):
        raise SystemExit(f'{patient}: export voxel_to_mm {M.tolist()} != GT affine {A.tolist()}')
    preds, ops = dict(ours=mine), {}
    for name, protect, clean in TRX:
        v = tree_volume(G, A, protect)
        if clean:
            ops[name] = dict(simplify(v, SCALE)[0])
        preds[name] = v.graph()
    s = {f'{m}|gt2': S.score(p, gt['gt2']) for m, p in preds.items()}
    s.update({f'{m}|orig': S.score(preds[m], gt['orig']) for m in ('ours', 'trx_raw')})
    lines = {m: branch_polylines(p) for m, p in preds.items()}
    lines.update({f'gt:{n}': branch_polylines(v) for n, v in gt.items()})
    pts = {k: samples(v) for k, v in lines.items()}
    rng = np.random.default_rng(int(patient))
    for key in s:
        m, n = key.split('|')
        s[key].update(curve_counts(lines[m], pts[m], lines[f'gt:{n}'], pts[f'gt:{n}'], rng))
    s = {k: {q: int(x) for q, x in r.items()} for k, r in s.items()}
    info = dict(frame_check_max_voxel=frame, thresholds=thresholds, trexplorer_points=G.number_of_nodes(), trexplorer_simplify_ops=ops,
                gt_simplify_ops=dict(gt_ops), curve_samples={k: len(v) for k, v in pts.items()})
    print(patient, ' | '.join(f"{k}: node F1 {2 * r['node_tp'] / max(1, r['nodes'] + r['gt_nodes']):.3f} edge F1 "
                              f"{2 * r['edge_tp'] / max(1, r['edges'] + r['gt_edges']):.3f} curve P/R {r['curve_pred_ok'] / max(1, r['curve_pred']):.3f}/"
                              f"{r['curve_gt_ok'] / max(1, r['curve_gt']):.3f} ({r['nodes']} nodes, {r['edges']} edges, check mismatches "
                              f"{r['curve_check_mismatch']})" for k, r in s.items()), flush=True)
    return patient, s, info


def paired(per, x, y, B=2000, seed=261130):
    pts = sorted(per)
    rng = np.random.default_rng(seed)
    keys = RATES + ERRORS + COUNTS
    px, py = pooled([per[p][x] for p in pts]), pooled([per[p][y] for p in pts])
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(len(pts), size=len(pts))
        bx, by = pooled([per[pts[i]][x] for i in idx]), pooled([per[pts[i]][y] for i in idx])
        for k in keys:
            boot[k].append(bx[k] - by[k])
    out = {}
    for k in keys:
        out[k] = dict(point=float(px[k] - py[k]), ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))])
        if k in RATES + ERRORS:
            d = np.array([pooled([per[p][x]])[k] - pooled([per[p][y]])[k] for p in pts])
            out[k]['ours_better'] = int((d > 0).sum() if k in RATES else (d < 0).sum())
    out['volumes'] = len(pts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--check', type=Path, help="the stitcher's saved scores (its pooled 'spline' = ours|gt2 here)")
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    d = pickle.loads(a.trx.read_bytes())
    patients = [f'{i:06d}' for i in d['ids']]
    trx = dict(zip(patients, zip(d['preds'], d['targets'])))
    patients = patients[:a.subjects] if a.subjects else patients
    CTX.update(trx=trx, source_root=source_root, export=a.export, entry=a.entry)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    print(f'{len(patients)} validation volumes, Trexplorer dump epoch {d["epoch"]} limits {d["limits"]}, export {a.export}', flush=True)
    with mp.get_context('fork').Pool(min(workers, len(patients))) as pool:
        res = pool.map(one, patients)
    per = {p: s for p, s, _ in res}
    infos = {p: i for p, _, i in res}
    names = sorted(next(iter(per.values())))
    pooled_all = {n: pooled([per[p][n] for p in sorted(per)]) for n in names}
    comparisons = {f'{gt}: ours - {m}': paired(per, f'ours|{gt}', f'{m}|{gt}') for gt, m in PAIRS}
    check = None
    if a.check and a.check.exists():
        ref = json.loads(a.check.read_text())['pooled']['spline']
        check = {k: dict(stitcher=ref[k], here=pooled_all['ours|gt2'][k]) for k in ('node_f1', 'edge_f1', 'centreline_precision', 'centreline_recall')}
        check['equal'] = bool(all(abs(v['stitcher'] - v['here']) < 1e-9 for v in check.values()))
        print('check against the stitcher (ours|gt2 = its pooled spline scores):', check, flush=True)
    for n in names:
        r = pooled_all[n]
        print(f"POOLED {n}: node P/R/F1 {r['node_precision']:.3f}/{r['node_recall']:.3f}/{r['node_f1']:.3f} edge P/R/F1 "
              f"{r['edge_precision']:.3f}/{r['edge_recall']:.3f}/{r['edge_f1']:.3f} centreline P/R {r['centreline_precision']:.3f}/"
              f"{r['centreline_recall']:.3f} curve P/R/F1 {r['curve_precision']:.3f}/{r['curve_recall']:.3f}/{r['curve_f1']:.3f} "
              f"(check mismatches {r['curve_check_mismatch']}) nodes {r['nodes_per_volume']:.0f} (GT {r['gt_nodes_per_volume']:.0f}) edges "
              f"{r['edges_per_volume']:.0f} (GT {r['gt_edges_per_volume']:.0f}) |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f}", flush=True)
    for name, c in comparisons.items():
        print(name, ' '.join(f"{k} {c[k]['point']:+.3f} [{c[k]['ci95'][0]:+.3f}, {c[k]['ci95'][1]:+.3f}] ({c[k]['ours_better']}/{c['volumes']})"
                             for k in RATES), flush=True)
    out = dict(definition=__doc__, entry=a.entry, export=str(a.export), trexplorer_dump=str(a.trx), trexplorer_epoch=d['epoch'],
               trexplorer_limits=d['limits'], patients=sorted(per), check=check, pooled=pooled_all, comparisons=comparisons,
               per_volume=per, info=infos)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
