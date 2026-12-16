#!/usr/bin/env python3
"""Operating point on TRAINING volumes, then paired validation scores (2 Dec 2026, CPU; docs/research/
parse_dvg_20261128.md, "New stitching approaches"). One run per method (--arm):
  baseline  the current spline stitcher (stitch_splines_20261117: patch_splines -> stitch -> 2 mm cleaning ->
            export_graph) on per-patch rows of the adopted decoding, at node threshold t / edge threshold e;
  d1        Direction 1 (scripts/direction1_volume_decode_20261202.py): global nodes protected, every candidate with
            P(edge) >= e chained along its curve, the same 2 mm cleaning (simplify, scale 2);
  d1_traced Direction 1 without the model's 16-NN fallback: only pairs whose geodesic regions touch (traced), as the
            user asked for the centreline-guided stitcher (the 16-NN straight shortcuts made most of d1's loops);
  cl_connect / cl_fill  the centreline-guided stitcher (scripts/centreline_stitch_20261202.py, arms (a) / (b)) on the
            same per-patch rows, reading the averaged centreline maps of Direction 1 (--maps-train / --maps-val);
  cl_current  the same code with the current 2 mm rule (must reproduce 'baseline' exactly: a check).
  d1_fill   Direction 1 traced-only at its chosen point + the stretches the per-patch graphs drew and Direction 1 did not,
            where the averaged map supports them (graph_d1_fill); the grid chooses the PATCH node / edge thresholds
            (--train / --val = per-patch rows dirs, --maps-train / --maps-val = Direction 1 outputs).
1. Training (24 volumes): every (t, e) of the grid is scored (stitch_volume_20261112.score against the 2 mm GT, as
   every earlier volume table); the operating point = the highest pooled edge F1 (ties: node F1). Validation is never
   used for this choice.
2. Validation (8 volumes): the method at its chosen point, and the CURRENT pipeline (current stitcher on the adopted
   rows at the run's own 0.30 / 0.80) as reference; optionally the arm of another run's output (--vs, e.g. the
   re-chosen baseline). Scores: node / edge / centreline as before, Betti errors, largest-piece share of the on-tree
   length (1.5 mm), and APLS on whole volumes (below). Paired bootstrap over the 8 volumes (2000 resamples).
APLS (user, 2 Dec: the journal metric; metrics/vessel_routes.py, vessel-core v1, so far only run on patches): graphs
are turned into route graphs (curves sampled every 0.5 mm, as vessel_routes.route_graph), control points = EVERY node
of degree != 2 of the source graph (the patch protocol's 64 points picked in coordinate order would all fall in one
corner of a volume), snapped to the other graph within 1 mm (protocol route_snap_mm), score = 1 - mean min(1, |path
length difference| / GT-side length) over control pairs connected in the source graph (a pair disconnected on the
other side costs 1); both directions, harmonic mean (vessel_routes.apls, unchanged). Check: GT against itself = 1.
3 Dec 2026 (IXI): --current T E sets the current pipeline's thresholds (the run's own; default PARSE's 0.30 / 0.80) and
--train-patients the training volumes (else the training rows' meta); both used for fuse-and-decode on IXI.
usage: stitch_select_20261202.py --arm baseline|d1|d1_traced|cl_connect|cl_fill|cl_current --train DIR --val DIR --ref-rows DIR --out FILE [--vs FILE]
       [--maps-train DIR --maps-val DIR] [--node-grid ...] [--edge-grid ...] [--train-subjects N]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import centreline_stitch_20261202 as CL  # noqa: E402
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from fused_volume_score_20261130 import connected_share  # noqa: E402
from metrics.representation_geometry import polyline_length, sample_polyline_by_arclength  # noqa: E402
from metrics.vessel_routes import RouteGraph, apls_direction  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

NODE_GRID = (0.1, 0.15, 0.2, 0.25, 0.3)
EDGE_GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
CURRENT = (0.3, 0.8)  # the run's own thresholds (training monitor of patches), adopted decoding
ROUTE_MM, SNAP_MM = 0.5, 1.0
CTX = {}


def gt_of(patient):
    g, A, _ = S.volume_gt_dense(CTX['source_root'], patient)
    simplify(g, 2.0)
    gt = g.graph()
    tree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in gt[1]]))
    return gt, tree, A


def graph_baseline(rows_dir, patient, t, e, cache):
    meta = CTX['meta'][str(rows_dir)][patient]
    key = (str(rows_dir), t)
    if key not in cache:
        cache.clear()
        cache[key] = pickle.loads((Path(rows_dir) / 'overlap' / f'{patient}-node{t:g}.pkl').read_bytes())
    patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, t, e)) for r in cache[key]]
    g, spl, _ = SS.stitch(patches, meta['starts'], np.asarray(meta['A'], float))
    simplify(g, SS.SCALE)
    nodes, edges, _ = SS.export_graph(g, spl)
    return nodes, [(x, y, p) for x, y, p, _ in edges]


def graph_d1(d1_dir, patient, t, e, cache, traced_only=False, protect=True, clean=True):
    """protect (4 Dec 2026): True = every predicted node is a protected stitcher boundary (kept at any degree, spurs
    ending on it not deleted; every run so far); False = predicted nodes are plain vertices, so degree-2 nodes are
    contracted and the 2 mm cleaning applies as on the GT and on Trexplorer's graph.
    clean (4 Dec 2026): True = the 2 mm cleaning (simplify) as in every run so far; False = the raw decoded graph."""
    if 'doc' not in cache or cache.get('patient') != (str(d1_dir), patient):
        cache.clear()
        cache['doc'] = pickle.loads((Path(d1_dir) / f'{patient}.pkl').read_bytes())
        cache['patient'] = (str(d1_dir), patient)
    r = cache['doc']['per_threshold'][t]
    g = S.Volume()
    ids = [g.add(np.asarray(p, float), boundary=protect) for p in r['nodes_mm']]
    for (i, j), s, c, tr in zip(r['pairs'], r['scores'], r['curves_mm'], r['traced']):
        if s >= e and i != j and (tr or not traced_only):
            g.chain(ids[i], [np.asarray(q, float) for q in c[1:-1]], ids[j])
    if clean:
        simplify(g, SS.SCALE)
    return g.graph()


def graph_cl(rows_dir, patient, t, e, cache, arm):
    meta = CTX['meta'][str(rows_dir)][patient]
    key = (str(rows_dir), patient, t)
    if cache.get('rows_key') != key:
        cache['rows'], cache['rows_key'] = pickle.loads((Path(rows_dir) / 'overlap' / f'{patient}-node{t:g}.pkl').read_bytes()), key
    prob = None
    if arm != 'cl_current':
        if cache.get('map_key') != (str(rows_dir), patient):
            with np.load(Path(CTX['maps'][str(rows_dir)]) / f'{patient}-centreline.npz') as z:
                cache['map'] = z['prob_u8']
            cache['map_key'] = (str(rows_dir), patient)
        prob = cache['map']
    A = np.asarray(meta['A'], float)
    patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, t, e)) for r in cache['rows']]
    g, spl, stats = CL.stitch(patches, meta['starts'], A, arm[3:], prob)
    cache.setdefault('stats', {})[(patient, t, e)] = dict(stats)
    simplify(g, SS.SCALE)
    nodes, edges, _ = SS.export_graph(g, spl)
    return nodes, [(x, y, p) for x, y, p, _ in edges]


FILL_COVER_MM, FILL_MIN_MM, D1_POINT = 1.5, 2.0, (0.2, 0.7)


def graph_d1_fill(rows_dir, patient, t, e, cache):
    """Direction 1 (traced-only, at its chosen point) + what the per-patch graphs drew and Direction 1 did not:
    every kept patch edge (node t / edge e) is a candidate; its samples where the averaged centreline map says vessel
    (p >= 0.5) and nothing is drawn within 1.5 mm (Direction 1 or an earlier addition) form pieces, best-centred window
    first, kept when >= 2 mm; each piece's ends are linked to the vertex they touch on the map (model's neighbour rule)."""
    d1dir = Path(CTX['maps'][str(rows_dir)])
    meta = CTX['meta'][str(rows_dir)][patient]
    A = np.asarray(meta['A'], float)
    if cache.get('d1_key') != (str(d1dir), patient):
        cache['d1'] = graph_d1(d1dir, patient, *D1_POINT, {}, traced_only=True)
        with np.load(d1dir / f'{patient}-centreline.npz') as z:
            cache['regions'] = CL.MapRegions(z['prob_u8'], A)
        cache['d1_key'] = (str(d1dir), patient)
    key = (str(rows_dir), patient, t)
    if cache.get('rows_key') != key:
        cache['rows'], cache['rows_key'] = pickle.loads((Path(rows_dir) / 'overlap' / f'{patient}-node{t:g}.pkl').read_bytes()), key
    base, regions = cache['d1'], cache['regions']
    g = S.Volume()
    ids = [g.add(np.asarray(p_, float), boundary=True) for p_ in base[0]]
    for u, v, pl in base[1]:
        g.chain(ids[u], [np.asarray(q, float) for q in pl[1:-1]], ids[v])
    d1pts = np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in base[1]]) if base[1] else np.zeros((0, 3))
    d1tree = cKDTree(d1pts)
    runs = []
    for r in cache['rows']:
        if r['edge_scores'] is None or not len(r['pairs']):
            continue
        keep = r['node_scores'] >= t
        st = np.asarray(r['start'], float)
        centre = st + (SS.SIZE - 1) / 2
        for k, (a_, b_) in enumerate(r['pairs']):
            if keep[a_] and keep[b_] and r['edge_scores'][k] >= e:
                cv = np.asarray(r['curves'][k], float) * SS.SIZE + st
                q = S.densify(cv @ A.T, 0.5)
                runs.append((float(np.linalg.norm(cv[len(cv) // 2] - centre)), q))
    cell = FILL_COVER_MM
    occ = {}
    offs = [(i, j, k_) for i in (-1, 0, 1) for j in (-1, 0, 1) for k_ in (-1, 0, 1)]
    pieces, added_mm = [], 0.0
    for _, q in sorted(runs, key=lambda r_: r_[0]):
        free = (d1tree.query(q, distance_upper_bound=FILL_COVER_MM)[0] > FILL_COVER_MM) & (regions.p_at(q) >= CL.TAU_U8 / 255.0 - 1e-9)
        if not free.any():
            continue
        keys = np.floor(q / cell).astype(int)
        for n in np.flatnonzero(free):
            c0 = keys[n]
            for o in offs:
                lst = occ.get((c0[0] + o[0], c0[1] + o[1], c0[2] + o[2]))
                if lst is not None and any(np.linalg.norm(p_ - q[n]) <= FILL_COVER_MM for p_ in lst):
                    free[n] = False
                    break
        i = 0
        while i < len(q):
            if not free[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(q) and free[j + 1]:
                j += 1
            seg = q[i:j + 1]
            ln = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 1 else 0.0
            if ln >= FILL_MIN_MM:
                vids = [g.add(seg[0])]
                for pnt in seg[1:]:
                    kk = g.add(pnt)
                    g.link(vids[-1], kk)
                    vids.append(kk)
                pieces.append(vids)
                added_mm += ln
                for pnt in seg:
                    occ.setdefault(tuple(np.floor(pnt / cell).astype(int)), []).append(pnt)
            i = j + 1
    links = 0
    if pieces:
        member = {v: n for n, vids in enumerate(pieces) for v in vids}
        ends = {v for vids in pieces for v in (vids[0], vids[-1])}
        vids_all = sorted(g.adj)
        touch = regions.run(vids_all, [g.pos[k_] for k_ in vids_all], ends)
        for e_ in sorted(ends):
            cand = {v: c for v, c in touch.get(e_, {}).items() if member.get(v) != member[e_] and v in g.adj}
            if cand:
                v = min(cand, key=cand.get)
                if v not in g.adj[e_]:
                    g.link(e_, v)
                    links += 1
    cache.setdefault('stats', {})[(patient, t, e)] = dict(fill_pieces=len(pieces), fill_mm=added_mm, fill_links=links)
    simplify(g, SS.SCALE)
    return g.graph()


def build(arm, src, patient, t, e, cache):
    if arm == 'd1_fill':
        return graph_d1_fill(src, patient, t, e, cache)
    if arm == 'baseline':
        return graph_baseline(src, patient, t, e, cache)
    if arm in ('d1', 'd1_traced'):
        return graph_d1(src, patient, t, e, cache, traced_only=arm == 'd1_traced')
    return graph_cl(src, patient, t, e, cache, arm)


def route(graph):
    nodes, edges = graph
    pts = [np.asarray(p, float) for p in nodes]
    deg = Counter()
    segs, w = [], []
    for u, v, poly in edges:
        poly = np.asarray(poly, float)
        deg[u] += 1
        deg[v] += 1
        q = sample_polyline_by_arclength(poly, ROUTE_MM)
        ids = [int(u)]
        for p in q[1:-1]:
            ids.append(len(pts))
            pts.append(p)
        ids.append(int(v))
        step = polyline_length(poly) / max(1, len(ids) - 1)
        segs.extend(zip(ids[:-1], ids[1:]))
        w.extend([step] * (len(ids) - 1))
    anchors = np.asarray([k for k in range(len(nodes)) if deg[k] != 2], int)
    return RouteGraph(np.asarray(pts).reshape(-1, 3), np.asarray(segs, int).reshape(-1, 2), np.asarray(w, float), anchors)


def apls_routes(gt_route, pr):
    """vessel_routes.apls with each direction's controls = exactly the source's nodes of degree != 2 (apls() passes
    one limit to both directions, and control_indices tops a graph with fewer anchors up with curve samples)."""
    forward = apls_direction(gt_route, pr, SNAP_MM, len(gt_route.anchors))
    backward = apls_direction(pr, gt_route, SNAP_MM, len(pr.anchors))
    a, b = forward['score'], backward['score']
    score = None if a is None and b is None else 0.0 if a is None or b is None else (2 * a * b / (a + b) if a + b else 0.0)
    return dict(apls_3d=score, apls_gt_to_pred=a, apls_pred_to_gt=b, apls_gt_pairs=forward['pairs'], apls_pred_pairs=backward['pairs'])


def apls_volume(pred, gt_route):
    return apls_routes(gt_route, route(pred))


def evaluate(graph, gt, tree, gt_route=None):
    sc = {k: int(v) for k, v in S.score(graph, gt).items()}
    share, pieces = connected_share(graph, tree)
    out = dict(score=sc, largest_piece_share=share, pieces=pieces)
    if gt_route is not None:
        out['apls'] = apls_volume(graph, gt_route)
    return out


def train_one(patient):
    a = CTX['a']
    gt, tree, _ = gt_of(patient)
    cache, res = {}, {}
    t0 = time.time()
    for t in a.node_grid:
        for e in a.edge_grid:
            graph = build(a.arm, a.train, patient, t, e, cache)
            res[f'{t:g}/{e:g}'] = {k: int(v) for k, v in S.score(graph, gt).items()}
            st = cache.get('stats', {}).get((patient, t, e))
            if st:
                res[f'{t:g}/{e:g}']['stitch_stats'] = {k: float(v) for k, v in st.items()}
    print(f'TRAIN {patient}: {len(res)} operating points, {time.time() - t0:.0f} s', flush=True)
    return patient, res


def val_one(job):
    patient, chosen, vs = job
    a = CTX['a']
    gt, tree, _ = gt_of(patient)
    gt_route = route(gt)
    t0 = time.time()
    res = dict(gt_self_apls=apls_routes(gt_route, gt_route)['apls_3d'])
    cache = {}
    res['arm'] = evaluate(build(a.arm, a.val, patient, *chosen, cache), gt, tree, gt_route)
    if cache.get('stats'):
        res['arm']['stitch_stats'] = {k: float(v) for k, v in next(iter(cache['stats'].values())).items()}
    res['current'] = evaluate(graph_baseline(a.ref_rows, patient, *CTX['current'], {}), gt, tree, gt_route)
    if vs is not None:
        res['vs'] = evaluate(build(vs['arm'], vs['val'], patient, *vs['chosen'], {}), gt, tree, gt_route)
    r = res['arm']
    print(f"VAL {patient}: GT self-APLS {res['gt_self_apls']:.4f}; arm edge F1 {2 * r['score']['edge_tp'] / max(1, r['score']['edges'] + r['score']['gt_edges']):.3f} "
          f"APLS {r['apls']['apls_3d']:.3f} largest {r['largest_piece_share']:.3f} | current APLS {res['current']['apls']['apls_3d']:.3f}; "
          f'{time.time() - t0:.0f} s', flush=True)
    return patient, res


KEYS = ['node_f1', 'edge_precision', 'edge_recall', 'edge_f1', 'centreline_precision', 'centreline_recall', 'beta0_abs_error', 'beta1_abs_error',
        'nodes_per_volume', 'edges_per_volume']


def summary(per, arm, idx):
    pts = sorted(per)
    rows = [per[pts[i]][arm] for i in idx]
    out = {k: S.pooled([r['score'] for r in rows])[k] for k in KEYS}
    out['largest_piece_share'] = float(np.mean([r['largest_piece_share'] for r in rows]))
    out['apls'] = float(np.mean([r['apls']['apls_3d'] or 0.0 for r in rows]))
    out['apls_gt_to_pred'] = float(np.mean([r['apls']['apls_gt_to_pred'] or 0.0 for r in rows]))
    return out


def paired(per, first, second, B=2000, seed=261202):
    pts = sorted(per)
    n = len(pts)
    base = summary(per, first, range(n))
    ref = summary(per, second, range(n))
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in base}
    for _ in range(B):
        idx = rng.integers(n, size=n)
        f, s = summary(per, first, idx), summary(per, second, idx)
        for k in base:
            boot[k].append(f[k] - s[k])
    higher = {k: sum(summary(per, first, [i])[k] > summary(per, second, [i])[k] for i in range(n)) for k in base}
    return {k: dict(point=base[k] - ref[k], ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))], higher=int(higher[k]))
            for k in base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('baseline', 'd1', 'd1_traced', 'cl_connect', 'cl_fill', 'cl_current', 'd1_fill'), required=True)
    ap.add_argument('--maps-train', type=Path, help='Direction 1 output dir with <patient>-centreline.npz (training)')
    ap.add_argument('--maps-val', type=Path, help='the same for validation')
    ap.add_argument('--train', type=Path, required=True, help='training rows dir (baseline) or Direction 1 output dir (d1)')
    ap.add_argument('--val', type=Path, required=True)
    ap.add_argument('--ref-rows', type=Path, required=True, help='validation rows of the adopted decoding (current reference)')
    ap.add_argument('--train-rows', type=Path, help='training rows dir (its meta lists the 24 training volumes); default --train')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--node-grid', type=float, nargs='+', default=list(NODE_GRID))
    ap.add_argument('--edge-grid', type=float, nargs='+', default=list(EDGE_GRID))
    ap.add_argument('--train-subjects', type=int, default=0)
    ap.add_argument('--val-subjects', type=int, default=0)
    ap.add_argument('--vs', type=Path, help='output JSON of another arm: also scored on validation at its chosen point, paired')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', help='display name of this run in comparisons (default: the arm)')
    ap.add_argument('--current', type=float, nargs=2, default=list(CURRENT), metavar=('NODE', 'EDGE'),
                    help="the current pipeline's thresholds = the run's own (default PARSE's 0.30 / 0.80)")
    ap.add_argument('--train-patients', nargs='+', help='training volumes (default: those in the training rows meta)')
    a = ap.parse_args()
    a.node_grid = [round(t, 4) for t in a.node_grid]
    a.edge_grid = [round(e, 4) for e in a.edge_grid]
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    meta = {}
    for d in {a.ref_rows, a.train_rows or a.train, a.val} | ({a.train} if a.arm not in ('d1', 'd1_traced') else set()):
        if (Path(d) / 'overlap').is_dir():
            meta[str(d)] = S.load_meta(Path(d) / 'overlap')
    if a.train_patients:
        assert a.arm in ('d1', 'd1_traced'), '--train-patients: fuse-and-decode arms only (the others read per-patch rows)'
        train_pts = sorted(a.train_patients)
    else:
        train_pts = sorted(meta[str(a.train_rows or a.train)])
    val_pts = sorted(meta[str(a.ref_rows)])
    if a.arm in ('d1', 'd1_traced'):
        train_pts = [p for p in train_pts if (a.train / f'{p}.pkl').exists()]
        val_pts = [p for p in val_pts if (a.val / f'{p}.pkl').exists()]
    train_pts = train_pts[:a.train_subjects] if a.train_subjects else train_pts
    val_pts = val_pts[:a.val_subjects] if a.val_subjects else val_pts
    vs = None
    if a.vs:
        other = json.loads(a.vs.read_text())
        vs = dict(arm=other['arm'], val=Path(other['val']), chosen=tuple(other['chosen']))
        if vs['arm'] not in ('d1', 'd1_traced') and str(vs['val']) not in meta:
            meta[str(vs['val'])] = S.load_meta(vs['val'] / 'overlap')
    maps = {str(a.train): a.maps_train, str(a.val): a.maps_val}
    if a.vs and other.get('maps_val'):
        maps.setdefault(str(vs['val']), other['maps_val'])
    CUR = tuple(round(x, 4) for x in a.current)
    CTX.update(a=a, meta=meta, source_root=source_root, maps=maps, current=CUR)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    print(f'arm {a.arm}: {len(train_pts)} training volumes {train_pts}, {len(val_pts)} validation volumes, grid node {a.node_grid} x edge '
          f'{a.edge_grid}, {workers} workers', flush=True)
    with mp.get_context('fork').Pool(min(workers, len(train_pts))) as pool:
        train = dict(pool.map(train_one, train_pts))
    table = {}
    for key in next(iter(train.values())):
        p = S.pooled([{k: v for k, v in train[pt][key].items() if k != 'stitch_stats'} for pt in train_pts])
        table[key] = dict(edge_f1=p['edge_f1'], node_f1=p['node_f1'], edge_precision=p['edge_precision'], edge_recall=p['edge_recall'],
                          centreline_recall=p['centreline_recall'], beta0_abs_error=p['beta0_abs_error'], beta1_abs_error=p['beta1_abs_error'])
        sts = [train[pt][key].get('stitch_stats') for pt in train_pts if train[pt][key].get('stitch_stats')]
        if sts:
            table[key]['stitch_stats_mean'] = {k: float(np.mean([st.get(k, 0.0) for st in sts])) for k in sorted({k for st in sts for k in st})}
    best = max(table, key=lambda k: (round(table[k]['edge_f1'], 6), table[k]['node_f1']))
    chosen = tuple(float(x) for x in best.split('/'))
    print(f'CHOSEN on training volumes: node {chosen[0]:g} / edge {chosen[1]:g}: pooled edge F1 {table[best]["edge_f1"]:.4f}, node F1 '
          f'{table[best]["node_f1"]:.4f}; current {CUR[0]:g}/{CUR[1]:g}: '
          + (f'{table[f"{CUR[0]:g}/{CUR[1]:g}"]["edge_f1"]:.4f}' if f'{CUR[0]:g}/{CUR[1]:g}' in table else 'not in grid'), flush=True)
    with mp.get_context('fork').Pool(min(workers, len(val_pts))) as pool:
        per = dict(pool.map(val_one, [(p, chosen, vs) for p in val_pts]))
    arms = ['arm', 'current'] + (['vs'] if vs else [])
    pooled = {arm: summary(per, arm, range(len(val_pts))) for arm in arms}
    comp = {'arm-current': paired(per, 'arm', 'current')} if len(val_pts) > 1 else {}
    if vs and len(val_pts) > 1:
        comp['arm-vs'] = paired(per, 'arm', 'vs')
    out = dict(definition=__doc__, arm=a.arm, name=a.name or a.arm, train=str(a.train), val=str(a.val), ref_rows=str(a.ref_rows), chosen=list(chosen), current=list(CUR),
               maps_train=None if a.maps_train is None else str(a.maps_train), maps_val=None if a.maps_val is None else str(a.maps_val),
               vs=None if vs is None else dict(arm=vs['arm'], val=str(vs['val']), chosen=list(vs['chosen']), json=str(a.vs)),
               train_patients=train_pts, val_patients=val_pts, train_table=table, train_per_volume=train, pooled=pooled, paired=comp,
               per_volume=per)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for arm, r in pooled.items():
        print(f"POOLED {arm}: node F1 {r['node_f1']:.3f} edge P/R/F1 {r['edge_precision']:.3f}/{r['edge_recall']:.3f}/{r['edge_f1']:.3f} cl P/R "
              f"{r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f} "
              f"largest {r['largest_piece_share']:.3f} APLS {r['apls']:.3f} (GT->pred {r['apls_gt_to_pred']:.3f})", flush=True)
    for name, c in comp.items():
        print(name, ' '.join(f"{k} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({d['higher']}/{len(val_pts)})" for k, d in c.items()), flush=True)


if __name__ == '__main__':
    main()
