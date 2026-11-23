#!/usr/bin/env python3
"""Volume stitching that keeps every edge a B-spline, and what it changes in volume scores (17 Nov 2026, CPU).

The polyline stitcher (stitch_volume_20261112, 'core, hungarian 2 mm' + 2 mm cleaning) turns each predicted edge into
a polyline of the 64 saved samples. Here every predicted edge stays the model's own cubic B-spline:
  1. the spline of each kept edge is recovered from its 64 saved samples and its stored control count (exact: the
     samples are basis @ controls with the model's clamped cubic basis);
  2. the same core stitching runs on vertices sampled from the splines (~1 voxel apart), each vertex remembering
     (edge, parameter u); a crossing of a core plane is located exactly on the spline;
  3. cut points are matched and merged and the graph is cleaned exactly as in the polyline stitcher (same functions);
     a merged vertex keeps the provenance of both sides;
  4. every final edge is rebuilt as ONE B-spline: each run of vertices from one source edge is the exact sub-spline
     on its parameter range, its ends moved to the run's end vertices (only the last knot span changes); runs with no
     common source (a few vertices added by the cleaning) are straight cubic pieces; pieces are joined by
     concatenation with a triple knot (exact, C0 at the junction).
Scores (stitch_volume_20261112.score, same volume GT) for three versions on the same rows:
  original   the polyline stitcher as used so far;
  vertices   this stitcher, edges = its vertex chains (same topology as 'spline');
  spline     this stitcher, edges = the rebuilt B-splines sampled finely.
Paired over subjects (2000 resamples). Optionally exports each stitched graph (--export DIR, one JSON per subject).
usage: stitch_splines_20261117.py <plan entry> <run> --rows-dir DIR [--subjects N] [--export DIR]
Writes experiments/stitching_20261112/<entry>-<run>-overlap-<tag>-splines.json
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_volume_20261112 as S  # noqa: E402
from models.spline import cubic_basis  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

SIZE, TOL, SCALE = 64, 2.0, 2.0
CFG = dict(mode='core', tol=TOL, direction_penalty=0.0, greedy=False)
_PINV = {}


def clamped(K):
    return np.r_[[0.] * 4, np.arange(1, K - 3) / (K - 3), [1.] * 4]


def recover(Y, K):
    if K not in _PINV:
        _PINV[K] = np.linalg.pinv(cubic_basis(K, 64)[0].numpy())
    return _PINV[K] @ Y


def patch_splines(row, node_t, edge_t):
    """(nodes patch voxels, keep, [(a, b, knots, controls patch voxels a -> b)])."""
    nodes = row['nodes'] * SIZE
    keep = row['node_scores'] >= node_t
    edges = []
    if row['edge_scores'] is not None:
        ic = row.get('interior_compressed')
        for k, (a, b) in enumerate(row['pairs']):
            if keep[a] and keep[b] and row['edge_scores'][k] >= edge_t:
                K = int(ic[k]) + 2 if ic is not None else 24
                Y = row['curves'][k] * SIZE  # oriented a -> b, as stitch_volume_20261112.pred_patch assumes
                C = recover(Y, K)
                C[0], C[-1] = nodes[a], nodes[b]
                edges.append((int(a), int(b), clamped(K), C))
    return nodes, keep, edges


def arc_u(t, C, step=1.0):
    u = np.linspace(0, 1, 513)
    p = BSpline(t, C, 3)(u)
    cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(2, int(np.ceil(cum[-1] / step)) + 1)
    return np.interp(np.linspace(0, cum[-1], n), cum, u)


def restrict(t, c, u0, u1):
    """Exact sub-spline on [u0, u1], reparameterised to [0, 1]."""
    kn = np.r_[[u0] * 4, t[(t > u0) & (t < u1)], [u1] * 4]
    x = np.linspace(u0, u1, max(40, 8 * (len(kn) - 4)))
    D = BSpline.design_matrix(x, kn, 3).toarray()
    C, *_ = np.linalg.lstsq(D, BSpline(t, c, 3)(x), rcond=None)
    return (kn - u0) / (u1 - u0), C


def reverse(t, c):
    return 1.0 - t[::-1], c[::-1].copy()


def arclen(t, c):
    p = BSpline(t, c, 3)(np.linspace(0, 1, 200))
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def join(p, q):
    (tp, cp), (tq, cq) = p, q
    lp, lq = arclen(tp, cp), arclen(tq, cq)
    a = lp / (lp + lq) if lp + lq > 0 else 0.5
    a = min(max(a, 1e-6), 1 - 1e-6)
    kn = np.r_[[0.] * 4, a * tp[4:-4], [a] * 3, a + (1 - a) * tq[4:-4], [1.] * 4]
    return kn, np.r_[cp, cq[1:]]


class SplineVolume(S.Volume):
    """Volume whose vertices remember their sources {(edge key, u)}. Vertices that the cleaning copies (it re-adds
    existing position objects) inherit the sources of the copied vertex; merged vertices keep both sides'."""

    def __init__(self):
        super().__init__()
        self.src, self._obj, self._hold = {}, {}, []

    def add(self, p, boundary=False, src=None):
        if src is None:
            src = self._obj.get(id(p), frozenset())
        k = super().add(p, boundary)
        q = self.pos[k]
        self._hold.append(q)  # keep every position object alive, so ids are never reused
        self.src[k] = frozenset(src)
        self._obj[id(q)] = self.src[k]
        return k

    def merge(self, keep, other):
        s = self.src[keep] | self.src[other]
        super().merge(keep, other)
        q = self.pos[keep]
        self._hold.append(q)
        self.src[keep] = s
        self._obj[id(q)] = s


def crossing(sp, u_in, u_out, p_in, p_out, lo, hi):
    """Exact parameter where the spline leaves the box between u_in (inside) and u_out (outside)."""
    best = (2.0, None, None)
    for k in range(3):
        for bound, side in ((lo[k], 'lo'), (hi[k], 'hi')):
            if np.isfinite(bound) and ((side == 'lo' and p_out[k] < bound) or (side == 'hi' and p_out[k] >= bound)):
                t = (bound - p_in[k]) / (p_out[k] - p_in[k]) if p_out[k] != p_in[k] else 0.0
                if t < best[0]:
                    best = (t, k, (k, float(bound), side))
    t, k, face = best
    bound = face[1]
    f = lambda u: sp(u)[k] - bound  # noqa: E731
    a, b = u_in, u_out
    if np.sign(f(a)) != np.sign(f(b)) and f(a) != 0:
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if np.sign(f(m)) == np.sign(f(a)) else (a, m)
        u = (a + b) / 2
    else:
        u = u_in + min(max(t, 0.0), 1.0) * (u_out - u_in)
    return u, face


def stitch(patches, grid, A):
    """Core stitching of spline patches (as stitch_volume_20261112.stitch_core, mode 'core', no rescue)."""
    g = SplineVolume()
    bounds = S.core_bounds(grid)
    cuts = defaultdict(lambda: dict(lo=[], hi=[]))
    spl, stats = {}, Counter()
    for pi, (start, nodes, keep, edges) in enumerate(patches):
        start = np.asarray(start, float)
        lo = np.array([bounds[k][int(start[k])][0] for k in range(3)])
        hi = np.array([bounds[k][int(start[k])][1] for k in range(3)])
        vox = nodes + start
        node_src = defaultdict(set)
        for ei, (a, b, t, C) in enumerate(edges):
            spl[(pi, ei)] = (t, (C + start) @ A.T)  # mm; B-splines are affine invariant
            node_src[a].add(((pi, ei), 0.0)), node_src[b].add(((pi, ei), 1.0))
        vertex = {}
        for i in np.flatnonzero(keep):
            if np.all(vox[i] >= lo) and np.all(vox[i] < hi):
                vertex[int(i)] = g.add(vox[i] @ A.T, boundary=True, src=node_src.get(int(i), set()))
        for ei, (a, b, t, C) in enumerate(edges):
            key, Cv = (pi, ei), C + start
            sp = BSpline(t, Cv, 3)
            u = arc_u(t, Cv)
            P = sp(u)
            P[0], P[-1] = vox[a], vox[b]
            flags = np.all(P >= lo, axis=1) & np.all(P < hi, axis=1)
            i = 0
            while i < len(P):
                if not flags[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(P) and flags[j + 1]:
                    j += 1
                ends = []
                for idx, out in ((i, i - 1), (j, j + 1)):
                    if 0 <= out < len(P):
                        uc, face = crossing(sp, u[idx], u[out], P[idx], P[out], lo, hi)
                        v = g.add(sp(uc) @ A.T, src={(key, uc)})
                        d = (P[out] - P[idx]) @ A.T
                        cuts[face[:2]][face[2]].append((v, d / max(1e-9, np.linalg.norm(d))))
                        stats['cut_nodes'] += 1
                        ends.append(v)
                    else:
                        n_ = a if idx == 0 else b
                        if n_ not in vertex:
                            vertex[n_] = g.add(vox[n_] @ A.T, boundary=True, src=node_src[n_])
                        ends.append(vertex[n_])
                inner = [q for q in range(i, j + 1) if not ((q == 0 and ends[0] == vertex.get(a)) or (q == len(P) - 1 and ends[1] == vertex.get(b)))]
                cur = ends[0]
                for q in inner:
                    k = g.add(P[q] @ A.T, src={(key, float(u[q]))})
                    g.link(cur, k)
                    cur = k
                g.link(cur, ends[1])
                i = j + 1
    merged = set()
    for face, sides in cuts.items():
        hs = [(v, d) for v, d in sides['hi'] if v in g.adj and v not in merged]
        ls = [(v, d) for v, d in sides['lo'] if v in g.adj and v not in merged]
        a = np.asarray([g.pos[v] for v, _ in hs]).reshape(-1, 3)
        b = np.asarray([g.pos[v] for v, _ in ls]).reshape(-1, 3)
        for i, j in S.match_pairs(a, b, TOL):
            x, y = hs[i][0], ls[j][0]
            if x in g.adj and y in g.adj and x != y:
                g.merge(x, y)
                merged.update((x, y))
                stats['merged_pairs'] += 1
    return g, spl, stats


def rebuild(g, spl, path):
    """One B-spline (knots, controls mm) along a vertex path."""
    pos = [np.asarray(g.pos[k]) for k in path]
    src = [dict() for _ in path]
    for n, k in enumerate(path):
        for key, u in g.src.get(k, ()):
            src[n].setdefault(key, []).append(u)
    seg = []
    prev = None
    for n in range(len(path) - 1):
        common = sorted(set(src[n]) & set(src[n + 1]))
        seg.append(prev if prev in common else (common[0] if common else None))
        prev = seg[-1]
    pieces, n, stats = [], 0, Counter()
    while n < len(seg):
        m = n
        while m + 1 < len(seg) and seg[m + 1] == seg[n] and seg[n] is not None:
            m += 1
        key = seg[n]
        p0, p1 = pos[n], pos[m + 1]
        if key is None:
            pieces.append((clamped(4), np.linspace(p0, p1, 4)))
            stats['straight_pieces'] += 1
        else:
            us = src[n][key]
            ue_all = src[m + 1][key]
            u_next = src[n + 1][key][0] if n + 1 <= m + 1 else us[0]
            u0 = min(us, key=lambda x: abs(x - u_next))
            u1 = min(ue_all, key=lambda x: abs(x - (src[m][key][0] if m > n else u0)))
            if abs(u1 - u0) < 1e-9:
                pieces.append((clamped(4), np.linspace(p0, p1, 4)))
                stats['straight_pieces'] += 1
            else:
                t, c = spl[key]
                tt, cc = restrict(t, c, min(u0, u1), max(u0, u1))
                if u0 > u1:
                    tt, cc = reverse(tt, cc)
                stats['snap_mm_max'] = max(stats['snap_mm_max'], float(np.linalg.norm(cc[0] - p0)), float(np.linalg.norm(cc[-1] - p1)))
                cc[0], cc[-1] = p0, p1
                pieces.append((tt, cc))
                stats['spline_pieces'] += 1
        n = m + 1
    t, c = pieces[0]
    for q in pieces[1:]:
        t, c = join((t, c), q)
    stats['junctions'] += len(pieces) - 1
    return t, c, stats


def export_graph(g, spl):
    """Nodes (mm) and edges [(a, b, vertex polyline, (knots, controls))], ordered as Volume.graph()."""
    branches, rings = g.branches()
    ids = sorted(g.anchors())
    index = {k: i for i, k in enumerate(ids)}
    out, stats = [], Counter()
    for a, b, path in branches:
        t, c, st = rebuild(g, spl, path)
        stats.update({k: v for k, v in st.items() if k != 'snap_mm_max'})
        stats['snap_mm_max'] = max(stats['snap_mm_max'], st['snap_mm_max'])
        out.append((index[a], index[b], np.asarray([g.pos[k] for k in path]), (t, c)))
    for ring in rings:
        index[ring[0]] = len(ids)
        ids.append(ring[0])
        path = ring + ring[:1]
        t, c, st = rebuild(g, spl, path)
        stats.update({k: v for k, v in st.items() if k != 'snap_mm_max'})
        out.append((index[ring[0]], index[ring[0]], np.asarray([g.pos[k] for k in path]), (t, c)))
    return np.asarray([g.pos[k] for k in ids]).reshape(-1, 3), out, stats


def spline_polyline(t, c, step=0.1):
    L = arclen(t, c)
    return BSpline(t, c, 3)(np.linspace(0, 1, max(2, int(np.ceil(L / step)) + 1)))


CTX = {}


def one(patient):
    a, meta, gts, node_t, edge_t = CTX['a'], CTX['meta'], CTX['gts'], CTX['node_t'], CTX['edge_t']
    gt, A = gts[patient]
    rows = pickle.loads((CTX['grid_dir'] / f'{patient}-node{node_t:g}.pkl').read_bytes())
    # original polyline stitcher
    g0, _ = S.stitch_rows(S.rows_patches(rows, node_t, edge_t), meta[patient], 'overlap', A, CFG)
    simplify(g0, SCALE)
    s_orig = S.score(g0.graph(), gt)
    # spline stitcher
    patches = [(tuple(int(x) for x in r['start']), *patch_splines(r, node_t, edge_t)) for r in rows]
    g, spl, st = stitch(patches, meta[patient]['starts'], A)
    simplify(g, SCALE)
    nodes, edges, rst = export_graph(g, spl)
    s_vert = S.score((nodes, [(x, y, p) for x, y, p, _ in edges]), gt)
    s_spl = S.score((nodes, [(x, y, spline_polyline(*tc)) for x, y, _, tc in edges]), gt)
    # how far the rebuilt spline is from the vertex chain it replaces (both ways, max over edges)
    from scipy.spatial import cKDTree
    dev = 0.0
    for x, y, p, tc in edges:
        q = spline_polyline(*tc, step=0.25)
        dp = S.densify(p, 0.25)
        dev = max(dev, float(cKDTree(q).query(dp)[0].max()), float(cKDTree(dp).query(q)[0].max()))
    controls = [len(tc[1]) for *_, tc in edges]
    if a.export:
        a.export.mkdir(parents=True, exist_ok=True)
        doc = dict(format='densevesselgraph-bspline/1', entry=a.entry, run=a.run, patient=patient, units='mm',
                   frame='volume voxel grid scaled by voxel_to_mm (origin at voxel 0, no scanner offset)', voxel_to_mm=np.asarray(A).tolist(),
                   thresholds=dict(node=node_t, edge=edge_t), stitching='core planes, hungarian 2 mm, cleaned at 2 mm; exact spline cut and join',
                   nodes=[dict(id=i, xyz=v.tolist()) for i, v in enumerate(nodes)],
                   edges=[dict(u=int(x), v=int(y), spline=dict(degree=3, knots=tc[0].tolist(), controls=tc[1].tolist())) for x, y, _, tc in edges])
        (a.export / f'{a.entry}-{patient}.json').write_text(json.dumps(doc))
    info = dict(stats=dict(st), rebuild=dict(rst), max_deviation_mm=dev, edges=len(edges), controls_mean=float(np.mean(controls)) if controls else 0.0,
                controls_max=int(max(controls)) if controls else 0)
    print(f"{patient}: {len(edges)} edges, controls mean {info['controls_mean']:.1f} max {info['controls_max']}, junctions {rst['junctions']}, "
          f"straight pieces {rst['straight_pieces']}, max deviation {dev:.3f} mm; edge F1 orig/vert/spline "
          f"{2 * s_orig['edge_tp'] / max(1, s_orig['edges'] + s_orig['gt_edges']):.3f}/{2 * s_vert['edge_tp'] / max(1, s_vert['edges'] + s_vert['gt_edges']):.3f}/"
          f"{2 * s_spl['edge_tp'] / max(1, s_spl['edges'] + s_spl['gt_edges']):.3f}", flush=True)
    return patient, dict(original=s_orig, vertices=s_vert, spline=s_spl), info


def paired(per, x, y, keys, B=2000, seed=261117):
    pts = sorted(per)
    rng = np.random.default_rng(seed)
    base = {k: S.pooled([per[p][x] for p in pts])[k] - S.pooled([per[p][y] for p in pts])[k] for k in keys}
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(len(pts), size=len(pts))
        px, py = S.pooled([per[pts[i]][x] for i in idx]), S.pooled([per[pts[i]][y] for i in idx])
        for k in keys:
            boot[k].append(px[k] - py[k])
    return {k: dict(point=float(base[k]), ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--rows-dir', type=Path, required=True)
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--export', type=Path)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    root = Path(plan['root'])
    original = Path(json.loads((root / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    import csv
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    patients = sorted({index[i]['patient_id'] for i in plan['val_ids']})
    patients = patients[:a.subjects] if a.subjects else patients
    grid_dir = a.rows_dir / 'overlap'
    meta = S.load_meta(grid_dir)
    dec = meta[patients[0]].get('decoding')
    own = dict(dec['record_thresholds']) if dec else json.loads((S.RUNS / a.entry / a.run / 'final.json').read_text())['thresholds']
    node_t, edge_t = own['node'], own['edge']
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    print(f'{a.entry} {a.run}: {len(patients)} validation subjects, thresholds {node_t}/{edge_t}, rows {grid_dir}', flush=True)
    S._ONE = lambda p: S.volume_gt(source_root, p, SCALE)
    with mp.get_context('fork').Pool(min(workers, len(patients))) as pool:
        gts = dict(zip(patients, pool.map(S._call, patients)))
    CTX.update(a=a, meta=meta, gts=gts, node_t=node_t, edge_t=edge_t, grid_dir=grid_dir)
    per, infos = {}, {}
    with mp.get_context('fork').Pool(min(workers, len(patients))) as pool:
        for p, s, info in pool.imap_unordered(one, patients):
            per[p], infos[p] = s, info
    keys = ['node_f1', 'edge_f1', 'edge_precision', 'edge_recall', 'centreline_precision', 'centreline_recall', 'beta0_abs_error', 'beta1_abs_error']
    out = dict(entry=a.entry, run=a.run, rows_dir=str(a.rows_dir), thresholds=dict(node=node_t, edge=edge_t), subjects=len(per), patients=sorted(per),
               pooled={v: S.pooled([per[p][v] for p in sorted(per)]) for v in ('original', 'vertices', 'spline')},
               spline_minus_original=paired(per, 'spline', 'original', keys), spline_minus_vertices=paired(per, 'spline', 'vertices', keys),
               per_subject=infos)
    for v, r in out['pooled'].items():
        print(f"POOLED {a.entry} {v}: node F1 {r['node_f1']:.4f} edge F1 {r['edge_f1']:.4f} centreline P/R {r['centreline_precision']:.4f}/{r['centreline_recall']:.4f} "
              f"|b0| {r['beta0_abs_error']:.2f} |b1| {r['beta1_abs_error']:.2f}", flush=True)
    for name in ('spline_minus_original', 'spline_minus_vertices'):
        print(name, ' '.join(f"{k} {d['point']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" for k, d in out[name].items()), flush=True)
    dst = ROOT / 'experiments/stitching_20261112'
    (dst / f"{a.entry}-{a.run}-overlap{('-' + a.tag) if a.tag else ''}-splines.json").write_text(json.dumps(out, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
