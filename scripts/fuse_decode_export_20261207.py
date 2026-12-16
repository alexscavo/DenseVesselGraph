#!/usr/bin/env python3
"""Fuse-and-decode graphs exported as B-spline graphs with the decoder's OWN controls (7 Dec 2026, CPU).

User (7 Dec 2026): "update fuse-and-decode to export the exact same format of the previous pipeline ... I don't want to
extract the bspline controls from the 64 samples, I want to directly save the control and then possibly and eventually
sampling it with whatever resolution."

Input: a fuse-and-decode output written with --save-controls (scripts/direction1_volume_decode_20261202.py), which keeps,
for every saved candidate, the controls its curve is made of (controls_mm, n_controls: the geometry head's controls =
path ends + predicted interior controls, or, for a curve the output compression refitted with fewer controls, the
controls of that fit; curve = basis(K) @ controls by construction).
Output: one JSON file per volume, <out>/<entry>-<patient>.json, format 'densevesselgraph/2'
(docs/research/graph_format_v2_20261207.md, decided 7 Dec 2026). The schema lives in ONE function, to_doc(graph, meta);
everything else works on an in-memory graph in the decoder's volume frame (mm = voxel @ A.T, origin at voxel 0).
Coordinates are written in world RAS: affine = the 4x4 of the segmentation NIfTI (<source_root>/seg/<patient>.nii.gz,
header only; its 3x3 is checked equal to the decoder's A and its shape to the decoded volume), world = frame mm +
affine[:3, 3] (controls translated with the nodes; a B-spline translates with its controls). Node kind from the degree
(no 'boundary' nodes in a whole-volume decode); edge traced = true (traced-only graph).
Content: exactly the graph the frozen protocol scores, stitch_select_20261202.graph_d1(..., traced_only=True,
protect=True, clean=True) at the frozen point (PARSE 0.20 / 0.70, IXI 0.30 / 0.80): every predicted node (protected,
kept at any degree), the traced candidates with P(edge) >= edge threshold, then the 2 mm cleaning (simplify). Nodes and
edges are in the order of that graph (Volume.graph()); an edge is oriented u -> v, first / last control = node position.
Evaluate an edge with scipy: BSpline(knots, controls, 3)(np.linspace(0, 1, n)) (any resolution).

How the splines are obtained. The scored graph is built here exactly as graph_d1 does (same calls, same order), in a
graph whose vertices remember their source (candidate k, curve parameter u = j / 63 of sample j; stitch_splines_
20261117.SplineVolume). After the cleaning:
  - an edge whose vertex chain is one whole decoded curve gets that curve's controls and knots unchanged (reversed when
    the chain runs j -> i): no fitting of any kind;
  - with every node protected, the cleaning changes an edge only by 'junction_to_boundary' (a < 2 mm edge between two
    nodes is removed and its far node's other edges are extended along it to the near node). Such a rerouted edge is a
    chain of whole decoded curves; it is written as their exact concatenation: each piece keeps its own controls, joined
    with a triple knot (C0 at the joint, stitch_splines_20261117.join). A piece covering only part of a curve (not seen
    so far) would be the exact sub-spline on that parameter range (stitch_splines_20261117.restrict: least squares on
    dense samples of the exact spline, which lies in the target spline space), and a stretch without any source a
    straight cubic piece; both are counted. The score of a rerouted edge is the lowest P(edge) of its pieces.
Checks (printed; the run fails if b or the graph identity fails):
  a. --frozen DIR: the new decode equals the frozen decode at the node threshold (nodes, node scores, pairs, traced,
     P(edge), curves_mm: max abs difference).
  b. every saved candidate: basis(K) @ controls (mm) == curves_mm (max abs, mm); every exported single-curve edge:
     BSpline(knots, controls, 3) at the model's 64 parameters == curves_mm of its candidate (oriented), first / last
     controls == node positions; every exported edge: Hausdorff distance between the spline and the scored vertex chain.
  graph identity: the graph built here == graph_d1's graph (node positions and every edge's vertex chain, exactly).
  file: the JSON read back, minus affine[:3, 3], equals the in-memory graph (nodes, knots, controls; max abs, mm).
  c. --gt: stitch_volume_20261112.score of the exported graph (splines sampled every 0.1 mm, as
     stitch_splines_20261117.spline_polyline) and of graph_d1's graph, against stitch_select_20261202.gt_of(patient).
usage: fuse_decode_export_20261207.py <entry> --decode DIR --out DIR [--frozen DIR] [--gt] [--patients ...]
       [--node-t T --edge-t E] [--summary JSON]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from datetime import date
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import graph_format as GF  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from models.spline import cubic_basis  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

FORMAT = GF.FORMAT  # 'densevesselgraph/2', docs/research/graph_format_v2_20261207.md
FROZEN = {'PARSE-simp2': (0.2, 0.7), 'IXI-simp2': (0.3, 0.8)}  # docs/research/frozen_model_20261203.md
POSTPROCESS = ('traced-only candidates (geodesic regions touch, no 16-NN fallback) with P(edge) >= edge threshold; every predicted '
               'node kept (protected at any degree); 2 mm cleaning (simplify). Edge splines = the decoder\'s own controls (geometry '
               'head, or its compressed refit), never refitted from samples; an edge the cleaning rerouted (junction_to_boundary) '
               '= exact concatenation of the decoded curves it follows (interior knot of multiplicity 3 at each joint), score = '
               'lowest P(edge) of its pieces')
CREATED = date.today().isoformat()
U64 = np.linspace(0, 1, 64)
TOL_MM = 1e-3
_B = {}


def basis(K):
    if K not in _B:
        _B[K] = cubic_basis(K, 64)[0].numpy().astype(np.float64)
    return _B[K]


def knots(K):
    """Clamped uniform cubic knots of the model (models/spline.cubic_basis; = graph_export_20261117.knots)."""
    return np.asarray([0.0] * 4 + [i / (K - 3) for i in range(1, K - 3)] + [1.0] * 4)


def build(r, e):
    """graph_d1(traced_only=True, protect=True, clean=True), in a SplineVolume whose vertices carry (candidate, u).
    Returns (g, spl {k: (knots, controls mm)}, kept candidate indices, simplify ops)."""
    nodes = [np.asarray(p, float) for p in r['nodes_mm']]
    kept = [k for k, ((i, j), s, tr) in enumerate(zip(r['pairs'], r['scores'], r['traced'])) if s >= e and i != j and tr]
    node_src = {i: set() for i in range(len(nodes))}
    spl = {}
    for k in kept:
        i, j = (int(x) for x in r['pairs'][k])
        node_src[i].add((k, 0.0)), node_src[j].add((k, 1.0))
        K = int(r['n_controls'][k])
        C = np.asarray(r['controls_mm'][k, :K], float).copy()
        assert np.isfinite(C).all() and (K == len(r['controls_mm'][k]) or np.isnan(r['controls_mm'][k, K:]).all()), k
        C[0], C[-1] = nodes[i], nodes[j]  # the scored edge ends at the node positions (difference: float32 rounding)
        spl[k] = (knots(K), C)
    g = SS.SplineVolume()
    ids = [g.add(p, boundary=True, src=node_src[n]) for n, p in enumerate(nodes)]
    for k in kept:  # as Dense.chain(ids[i], curve[1:-1], ids[j]), each vertex remembering (k, u_j)
        i, j = (int(x) for x in r['pairs'][k])
        cur = ids[i]
        for jj, q in enumerate(r['curves_mm'][k][1:-1], start=1):
            v = g.add(np.asarray(q, float), src={(k, float(U64[jj]))})
            g.link(cur, v)
            cur = v
        g.link(cur, ids[j])
    ops, _ = simplify(g, SS.SCALE)
    return g, spl, kept, ops


def rebuild(g, spl, path, scores, radii=None):
    """As stitch_splines_20261117.rebuild, except that a run covering a whole decoded curve takes its controls as they
    are (no refit). Returns (knots, controls, score, kind Counter, single-curve source (k, reversed) or None,
    radius_mm (64,) or None)."""
    pos = [np.asarray(g.pos[k]) for k in path]
    src = [dict() for _ in path]
    for n, k in enumerate(path):
        for key, u in g.src.get(k, ()):
            src[n].setdefault(key, []).append(u)
    seg, prev = [], None
    for n in range(len(path) - 1):
        common = sorted(set(src[n]) & set(src[n + 1]))
        seg.append(prev if prev in common else (common[0] if common else None))
        prev = seg[-1]
    pieces, r_pieces, kinds, used, n = [], [], Counter(), [], 0
    while n < len(seg):
        m = n
        while m + 1 < len(seg) and seg[m + 1] == seg[n] and seg[n] is not None:
            m += 1
        key, p0, p1 = seg[n], pos[n], pos[m + 1]
        if key is None:
            pieces.append((SS.clamped(4), np.linspace(p0, p1, 4)))
            r_pieces.append(None)
            kinds['straight'] += 1
        else:
            us = src[n][key]
            u_next = src[n + 1][key][0] if n + 1 <= m + 1 else us[0]
            u0 = min(us, key=lambda x: abs(x - u_next))
            u1 = min(src[m + 1][key], key=lambda x: abs(x - (src[m][key][0] if m > n else u0)))
            t, c = spl[key]
            rp = None
            if {u0, u1} == {0.0, 1.0}:  # the whole decoded curve: its own controls, unchanged
                tt, cc = t.copy(), c.copy()
                if u0 > u1:
                    tt, cc = SS.reverse(tt, cc)
                if radii is not None:
                    rk = np.asarray(radii[key], float)
                    rp = rk[::-1].copy() if u0 > u1 else rk.copy()
                kinds['whole'] += 1
                used.append((key, u0 > u1))
            elif abs(u1 - u0) < 1e-9:
                tt, cc = SS.clamped(4), np.linspace(p0, p1, 4)
                kinds['straight'] += 1
            else:
                tt, cc = SS.restrict(t, c, min(u0, u1), max(u0, u1))
                if u0 > u1:
                    tt, cc = SS.reverse(tt, cc)
                if radii is not None:
                    rp = np.interp(np.linspace(u0, u1, len(U64)), U64, np.asarray(radii[key], float))
                kinds['partial'] += 1
                used.append((key, u0 > u1))
            kinds['snap_mm_max'] = max(kinds['snap_mm_max'], float(np.linalg.norm(cc[0] - p0)), float(np.linalg.norm(cc[-1] - p1)))
            cc[0], cc[-1] = p0, p1
            pieces.append((tt, cc))
            r_pieces.append(rp)
        n = m + 1
    t, c = pieces[0]
    for q in pieces[1:]:
        t, c = SS.join((t, c), q)
    rad64 = None
    if radii is not None and all(rp is not None for rp in r_pieces):
        if len(r_pieces) == 1:
            rad64 = r_pieces[0]
        else:
            lens = [max(1e-9, float(np.linalg.norm(np.diff(BSpline(tp, cp, 3)(U64), axis=0), axis=1).sum())) for tp, cp in pieces]
            cum = np.r_[0.0, np.cumsum(lens)] / sum(lens)
            us_all = np.concatenate([np.linspace(cum[i], cum[i + 1], len(rp))[:-1] for i, rp in enumerate(r_pieces[:-1])]
                                    + [np.linspace(cum[-2], 1.0, len(r_pieces[-1]))])
            rs_all = np.concatenate([rp[:-1] for rp in r_pieces[:-1]] + [r_pieces[-1]])
            rad64 = np.interp(U64, us_all, rs_all)
    score = min((float(scores[k]) for k, _ in used), default=float('nan'))
    single = used[0] if len(pieces) == 1 and kinds['whole'] == 1 else None
    return t, c, score, kinds, single, rad64


def to_doc(graph, meta):
    """THE ONLY PLACE THAT KNOWS THE FILE SCHEMA: 'densevesselgraph/2' (docs/research/graph_format_v2_20261207.md), built
    with scripts/graph_format.py (new_doc / node / edge / bspline / source / set_kinds).
    graph: dict(nodes (N,3) mm in the volume frame (voxel @ A.T, origin at voxel 0), node_scores [N] (None = not a
    predicted node), edges [(u, v, score, traced, knots, controls (K,3) same frame)]);
    meta: dict(entry, run, patient, affine (4x4 voxel -> world RAS of the segmentation NIfTI), grid_shape, image,
    node_t, edge_t, created, code, extra). World RAS = frame mm + affine[:3, 3] (the frame is voxel @ affine[:3, :3].T;
    a B-spline is translated by translating its controls). Node kinds from the degree (set_kinds); no 'boundary' node:
    a whole-volume decode does not cut the graph at the image border."""
    off = np.asarray(meta['affine'], float)[:3, 3]
    node_radii = graph.get('node_radii') or [None] * len(graph['nodes'])
    nodes = [GF.node(i, np.asarray(p, float) + off, 'other', score=sc, radius=nr)
             for i, (p, sc, nr) in enumerate(zip(graph['nodes'], graph['node_scores'], node_radii))]
    edges = []
    for row in graph['edges']:
        u, v, sc, tr, t, c = row[:6]
        rad = row[6] if len(row) > 6 else None
        ex = None if rad is None else {'radius_mm': [float(x) for x in np.asarray(rad, float).ravel()]}
        edges.append(GF.edge(u, v, GF.bspline(t, np.asarray(c, float) + off, 3), score=sc, traced=tr, extra=ex))
    src = GF.source('prediction', 'fuse-and-decode', run=meta['run'], operating_point=dict(node=float(meta['node_t']), edge=float(meta['edge_t'])),
                    postprocess=POSTPROCESS, code=meta['code'], created=meta['created'])
    doc = GF.new_doc(meta['patient'], nodes, edges, meta['affine'], meta['grid_shape'], src, dataset=meta['entry'], image=meta['image'],
                     extra=meta.get('extra'))
    return GF.set_kinds(doc)


def hausdorff(a, b):
    return max(float(cKDTree(a).query(b)[0].max()), float(cKDTree(b).query(a)[0].max()))


def same_graph(x, y):
    (xn, xe), (yn, ye) = x, y
    return (xn.shape == yn.shape and np.array_equal(xn, yn) and len(xe) == len(ye)
            and all(a == c and b == d and p.shape == q.shape and np.array_equal(p, q) for (a, b, p), (c, d, q) in zip(xe, ye)))


def one(job):
    patient, a = job
    doc = pickle.loads((a.decode / f'{patient}.pkl').read_bytes())
    t, e = a.node_t, a.edge_t
    r = doc['per_threshold'][t]
    info = dict(patient=patient)
    # a. the new decode against the frozen decode
    if a.frozen:
        f = pickle.loads((a.frozen / f'{patient}.pkl').read_bytes())['per_threshold'][t]
        same_pairs = f['pairs'].shape == r['pairs'].shape and bool(np.array_equal(f['pairs'], r['pairs']))
        diff = lambda k: float(np.abs(np.asarray(f[k], float) - np.asarray(r[k], float)).max()) if len(f[k]) else 0.0  # noqa: E731
        info['a'] = dict(nodes=[len(f['nodes_mm']), len(r['nodes_mm'])], candidates=[len(f['pairs']), len(r['pairs'])], same_pairs=same_pairs,
                         same_traced=same_pairs and bool(np.array_equal(f['traced'], r['traced'])),
                         **({k + '_max_abs': diff(k) for k in ('nodes_mm', 'node_scores', 'scores', 'curves_mm')}
                            if same_pairs and len(f['nodes_mm']) == len(r['nodes_mm']) else {}))
    # b1. every saved candidate: basis(K) @ controls == curves_mm
    worst = 0.0
    for K in np.unique(r['n_controls']):
        sel = np.flatnonzero(r['n_controls'] == K)
        C = np.asarray(r['controls_mm'][sel, :K], float)
        worst = max(worst, float(np.abs(np.einsum('sk,nkd->nsd', basis(int(K)), C) - r['curves_mm'][sel]).max()))
    info['b_candidates_max_abs_mm'] = worst
    info['controls_hist'] = {int(K): int(c) for K, c in zip(*np.unique(r['n_controls'], return_counts=True))}
    # the scored graph, with sources
    g, spl, kept, ops = build(r, e)
    ref = M.graph_d1(a.decode, patient, t, e, {}, traced_only=True, protect=True, clean=True)
    mine = g.graph()
    info['graph_identical'] = same_graph(mine, ref)
    info['ops'] = {k: int(v) for k, v in ops.items()}
    branches, rings = g.branches()
    ids = sorted(g.anchors())
    index = {k: i for i, k in enumerate(ids)}
    chains = [(a_, b_, path) for a_, b_, path in branches]
    for ring in rings:
        index[ring[0]] = len(ids)
        ids.append(ring[0])
        chains.append((ring[0], ring[0], ring + ring[:1]))
    n_nodes = len(r['nodes_mm'])
    nodes_xyz = np.asarray([g.pos[k] for k in ids]).reshape(-1, 3)
    node_scores = [float(r['node_scores'][k]) if k < n_nodes else None for k in ids]
    radii_cand = r.get('radius_mm')
    kinds, edges, worst_b, worst_end, worst_dev, rerouted = Counter(), [], 0.0, 0.0, 0.0, []
    inc_rad = [[] for _ in range(len(nodes_xyz))]
    for a_, b_, path in chains:
        tk, C, score, kd, single, rad64 = rebuild(g, spl, path, r['scores'], radii=radii_cand)
        kinds.update({k: v for k, v in kd.items() if k != 'snap_mm_max'})
        kinds['snap_mm_max'] = max(kinds['snap_mm_max'], kd['snap_mm_max'])
        u, v = index[a_], index[b_]
        worst_end = max(worst_end, float(np.abs(C[0] - nodes_xyz[u]).max()), float(np.abs(C[-1] - nodes_xyz[v]).max()))
        if single is not None:  # b2. at the model's 64 parameters == the decoded samples (oriented)
            k, rev = single
            ref64 = np.asarray(r['curves_mm'][k], float)[::-1] if rev else np.asarray(r['curves_mm'][k], float)
            worst_b = max(worst_b, float(np.abs(BSpline(tk, C, 3)(U64)[1:-1] - ref64[1:-1]).max()))
        else:
            rerouted.append(dict(u=u, v=v, pieces={k: v_ for k, v_ in kd.items() if k != 'snap_mm_max'}))
        chain = np.asarray([g.pos[k] for k in path])
        worst_dev = max(worst_dev, hausdorff(SS.spline_polyline(tk, C, step=0.1), S.densify(chain, 0.1)))
        if rad64 is not None and np.all(np.isfinite(rad64)):
            inc_rad[u].append(float(rad64[0]))
            inc_rad[v].append(float(rad64[-1]))
            edges.append((u, v, score, True, np.asarray(tk, float), np.asarray(C, float), np.asarray(rad64, float)))
        else:
            edges.append((u, v, score, True, np.asarray(tk, float), np.asarray(C, float)))  # traced-only graph
    node_radii = [float(np.mean(xs)) if xs else None for xs in inc_rad] if radii_cand is not None else None
    graph = dict(nodes=nodes_xyz, node_scores=node_scores, node_radii=node_radii, edges=edges)
    info.update(nodes=len(nodes_xyz), edges=len(edges), kept_candidates=len(kept), rerouted_edges=len(rerouted), rerouted=rerouted,
                pieces={k: (float(v) if k == 'snap_mm_max' else int(v)) for k, v in kinds.items()}, b_edges_max_abs_mm=worst_b,
                b_end_controls_max_abs_mm=worst_end, spline_vs_chain_hausdorff_mm=worst_dev,
                nodes_without_score=sum(x is None for x in node_scores))
    seg = nib.load(str(a.source_root / 'seg' / f'{patient}.nii.gz'))  # header only
    assert np.allclose(seg.affine[:3, :3], np.asarray(doc['A'], float), atol=1e-6) and list(seg.shape[:3]) == list(doc['shape']), \
        (seg.affine, doc['A'], seg.shape, doc['shape'])
    out = to_doc(graph, dict(entry=doc['entry'], run=doc['run'], patient=patient, affine=seg.affine, grid_shape=seg.shape[:3],
                             image=str(a.source_root / 'seg' / f'{patient}.nii.gz'), node_t=t, edge_t=e, created=CREATED,
                             code='scripts/fuse_decode_export_20261207.py (uncommitted; base commit 104f778)',
                             extra=dict(decode=str(a.decode / f'{patient}.pkl'), rerouted_edges=len(rerouted))))
    errs, warns = GF.validate(out)
    info['validate'] = dict(errors=errs, warnings=warns)
    path = a.out / f'{doc["entry"]}-{patient}.json'
    tmp = a.out / f'.{doc["entry"]}-{patient}.json.tmp'
    GF.write_docs(tmp, out)
    tmp.replace(path)
    info['file'] = str(path)
    back = GF.read_docs(path)[0]
    errs2, warns2 = GF.validate(back)  # the file as written
    info['validate_file'] = dict(errors=errs2, warnings=warns2)  # the file, read back: world - affine[:3, 3] == the in-memory graph
    off = np.asarray(back['affine'], float)[:3, 3]
    rt = float(np.abs(np.asarray([n_['xyz'] for n_ in back['nodes']], float).reshape(-1, 3) - off - graph['nodes']).max()) if len(back['nodes']) else 0.0
    for x, row in zip(back['edges'], graph['edges']):
        u, v, _, _, tk, C = row[:6]
        assert (x['u'], x['v']) == (u, v) and np.array_equal(np.asarray(x['geometry']['knots']), tk)
        rt = max(rt, float(np.abs(np.asarray(x['geometry']['controls']) - off - C).max()))
    info['file_roundtrip_max_abs_mm'] = rt
    info['file_end_controls_max_abs_mm'] = max((float(max(np.abs(np.asarray(x['geometry']['controls'][0]) - back['nodes'][x['u']]['xyz']).max(),
                                                          np.abs(np.asarray(x['geometry']['controls'][-1]) - back['nodes'][x['v']]['xyz']).max()))
                                                for x in back['edges']), default=0.0)
    # c. score the exported splines (sampled every 0.1 mm) and graph_d1's graph (schema-independent: the in-memory graph)
    if a.gt:
        gt, _, _ = M.gt_of(patient)
        pe = [(row[0], row[1], SS.spline_polyline(row[4], row[5])) for row in graph['edges']]
        info['c'] = dict(export=S.score((graph['nodes'], pe), gt), graph_d1=S.score(ref, gt))
    ok = (info['graph_identical'] and worst < TOL_MM and worst_b < TOL_MM and worst_end < TOL_MM and rt < 1e-9 and not errs and not errs2
          and info['file_end_controls_max_abs_mm'] < 1e-4)
    info['ok'] = bool(ok)
    print(f"{patient}: {info['nodes']} nodes, {info['edges']} edges ({info['rerouted_edges']} rerouted), graph identical {info['graph_identical']}, "
          f"b candidates {worst:.2e} mm, b edges {worst_b:.2e} mm, end controls {worst_end:.2e} mm, spline-chain {worst_dev:.2e} mm"
          + (f", a {info['a']}" if 'a' in info else ''), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry', help=f'plan entry; {sorted(FROZEN)} default to their frozen thresholds, any other needs --node-t and --edge-t (14 Dec 2026)')
    ap.add_argument('--decode', type=Path, required=True, help='direction1_volume_decode_20261202.py --save-controls output')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--frozen', type=Path, help='frozen decode of the same volumes (check a)')
    ap.add_argument('--gt', action='store_true', help='check c: score export and graph_d1 against the volume GT')
    ap.add_argument('--patients', nargs='+')
    ap.add_argument('--node-t', type=float)
    ap.add_argument('--edge-t', type=float)
    ap.add_argument('--summary', type=Path)
    ap.add_argument('--source-root', type=Path, help='7 Dec 2026: seg/<patient>.nii.gz from this folder (a resampled copy decoded with '
                    'the decoder\'s --source-root); default: the entry\'s source root')
    a = ap.parse_args()
    if a.entry not in FROZEN and (a.node_t is None or a.edge_t is None):
        ap.error(f'{a.entry} has no frozen operating point: give --node-t and --edge-t')
    a.node_t = round(a.node_t if a.node_t is not None else FROZEN[a.entry][0], 4)
    a.edge_t = a.edge_t if a.edge_t is not None else FROZEN[a.entry][1]
    patients = sorted(a.patients or [p.stem for p in a.decode.glob('*.pkl')])
    a.out.mkdir(parents=True, exist_ok=True)
    import degree2_convention_20261204 as D2
    a.source_root = a.source_root or D2.source_root(a.entry)
    M.CTX['source_root'] = a.source_root
    print(f'{a.entry}: {len(patients)} volumes, node {a.node_t} / edge {a.edge_t}, decode {a.decode}, frozen {a.frozen}, out {a.out}', flush=True)
    workers = min(len(patients), int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    with mp.get_context('fork').Pool(workers) as pool:
        infos = pool.map(one, [(p, a) for p in patients], chunksize=1)
    res = dict(entry=a.entry, thresholds=[a.node_t, a.edge_t], decode=str(a.decode), frozen=str(a.frozen) if a.frozen else None, out=str(a.out),
               volumes=len(infos), all_ok=all(i['ok'] for i in infos), graph_identical=all(i['graph_identical'] for i in infos),
               nodes=sum(i['nodes'] for i in infos), edges=sum(i['edges'] for i in infos), rerouted_edges=sum(i['rerouted_edges'] for i in infos),
               pieces=dict(sum((Counter({k: v for k, v in i['pieces'].items() if k != 'snap_mm_max'}) for i in infos), Counter())),
               ops=dict(sum((Counter(i['ops']) for i in infos), Counter())),
               b_candidates_max_abs_mm=max(i['b_candidates_max_abs_mm'] for i in infos), b_edges_max_abs_mm=max(i['b_edges_max_abs_mm'] for i in infos),
               b_end_controls_max_abs_mm=max(i['b_end_controls_max_abs_mm'] for i in infos),
               file_roundtrip_max_abs_mm=max(i['file_roundtrip_max_abs_mm'] for i in infos),
               validate_errors=sum(len(i['validate_file']['errors']) + len(i['validate']['errors']) for i in infos),
               validate_warnings=sorted({w for i in infos for w in i['validate_file']['warnings']}),
               file_end_controls_max_abs_mm=max(i['file_end_controls_max_abs_mm'] for i in infos),
               spline_vs_chain_hausdorff_mm=max(i['spline_vs_chain_hausdorff_mm'] for i in infos),
               snap_mm_max=max(i['pieces'].get('snap_mm_max', 0.0) for i in infos),
               controls_hist=dict(sum((Counter(i['controls_hist']) for i in infos), Counter())), per_volume=infos)
    if a.frozen:
        A_ = [i['a'] for i in infos]
        res['a'] = dict(same_pairs=all(x['same_pairs'] for x in A_), same_traced=all(x['same_traced'] for x in A_),
                        same_node_counts=all(x['nodes'][0] == x['nodes'][1] for x in A_),
                        **{k: max(x.get(k, float('nan')) for x in A_) for k in ('nodes_mm_max_abs', 'node_scores_max_abs', 'scores_max_abs', 'curves_mm_max_abs')})
    if a.gt:
        keys = ('node_f1', 'node_precision', 'node_recall', 'edge_f1', 'edge_precision', 'edge_recall', 'centreline_precision', 'centreline_recall',
                'beta0_abs_error', 'beta1_abs_error')
        ex, ref = [i['c']['export'] for i in infos], [i['c']['graph_d1'] for i in infos]
        pe, pr = S.pooled(ex), S.pooled(ref)
        res['c'] = dict(export={k: pe[k] for k in keys}, graph_d1={k: pr[k] for k in keys},
                        same_counts=all(all(x[k] == y[k] for k in ('node_tp', 'nodes', 'gt_nodes', 'edge_tp', 'edges', 'gt_edges', 'beta0', 'beta1'))
                                        for x, y in zip(ex, ref)))
    print(json.dumps({k: v for k, v in res.items() if k != 'per_volume'}, indent=1, default=float), flush=True)
    if a.summary:
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(res, indent=1, default=float) + '\n')
    if not res['all_ok']:
        raise SystemExit('CHECK FAILED (graph identity or b): see above')


if __name__ == '__main__':
    main()
