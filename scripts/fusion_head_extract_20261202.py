#!/usr/bin/env python3
"""Learned patch-graph fusion head, step 2: decisions, input features and GT labels per volume (2 Dec 2026, CPU).

The decisions are exactly those of the fusion ceiling (scripts/patch_fusion_oracle_20261202.py, same functions): the
per-patch graphs at node 0.20 / edge 0.75, kept whole, and
  edge  every kept patch edge: keep or drop;
  pair  node pairs of overlapping patches (dup < 2 mm, touch on the averaged map, near < 10 mm): same / connected /
        neither;
  on    a node lying within 2 mm of an overlapping patch's curve (that patch having no node there): same point or not.
Inputs (v1, compact, all from the frozen model's own outputs; no 3D crops: ~12 M decisions over 80 volumes):
  node block (per node): node score, face flag, distance to its window's faces (voxels), degree in its patch graph,
        averaged centreline map at the node, other-patch nodes within 2 mm, windows covering the node;
  edge  frozen P(edge) and its logit; node block of both ends (min, max); arc, chord, chord / arc; distance of the curve
        to its window's faces (min, mean); averaged map along the curve (min, p25, median, mean, max); CROSS-WINDOW
        AGREEMENT: windows covering the curve's middle, share of the curve drawn by another window (within 1.5 mm),
        other windows drawing >= 50% of it (count, and per covering window), best P(edge) among those copies;
  pair  kind; distance; node block of both (min, max); map along the straight segment; touch flag and geodesic contact
        cost; continuation (how well the segment continues each node's own edges); distance of each node to the other
        node's patch curves; nodes of the two patches lying between them;
  on    node-to-curve distance, position along the curve; node block; the curve's P(edge), local face distance,
        agreement and covering windows; map at the curve point; alignment of the node's edges with the curve.
Labels (GT, 2 mm volume graph; same rules as the ceilings): edge keep under the geometric rule (refine_features labels)
and under the strict rule (both ends matched one-to-one per patch to GT nodes joined by a GT edge); pair same /
connected / neither (+ connected under the strict rule); on same point. Validation volumes get labels for diagnostics
only; nothing here is chosen.
Output per volume <out>/<split>/<patient>.npz (written atomically) + <out>/features.json (feature names).
usage: fusion_head_extract_20261202.py --rows DIR --maps DIR --split train|val --out DIR [--patients ...] [--workers N]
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
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import centreline_stitch_20261202 as CL  # noqa: E402
import patch_fusion_oracle_20261202 as PF  # noqa: E402
import refine_features_20261130 as RF  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from refine_features_20261130 import GTTree  # noqa: E402

SIZE, FALLBACK, SAME_MM = PF.SIZE, 10.0, PF.SAME_MM
NODE = ['score', 'face', 'face_dist', 'degree', 'map', 'other_nodes_2mm', 'windows']
EDGE = (['p_edge', 'logit'] + [f'{s}_{n}' for n in NODE for s in ('min', 'max')] + ['arc', 'chord', 'chord_arc', 'face_dist_min', 'face_dist_mean']
        + [f'map_{q}' for q in ('min', 'p25', 'med', 'mean', 'max')] + ['windows_mid', 'drawn_elsewhere', 'copies', 'copies_per_window', 'copy_p_max'])
PAIR = (['dup', 'touch', 'near', 'dist', 'log_dist'] + [f'{s}_{n}' for n in NODE for s in ('min', 'max')] + [f'map_{q}' for q in ('min', 'p25', 'med', 'mean', 'max')]
        + ['touched', 'touch_cost', 'cont_min', 'cont_max', 'tangents', 'to_curves_min', 'to_curves_max', 'between'])
ON = (['dist', 'pos', 'to_end_mm'] + NODE + ['p_edge', 'face_dist_at', 'drawn_elsewhere', 'windows_mid', 'map_at', 'align', 'tangents'])
CTX = {}


def q5(x):
    """Order-free summary of profiles (rows): min, p25, median, mean, max."""
    return np.stack([x.min(1), np.percentile(x, 25, axis=1), np.median(x, axis=1), x.mean(1), x.max(1)], 1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def windows_at(vox, axes):
    """Windows of the overlap grid covering each voxel position."""
    n = np.ones(len(vox))
    for k in range(3):
        ax = np.asarray(axes[k], float)
        n *= np.searchsorted(ax, vox[:, k], 'right') - np.searchsorted(ax, vox[:, k] - SIZE, 'right')
    return n


def other_count(tree, pts, own_patch, patch_of, r, k=32):
    d, i = tree.query(pts, k=k, distance_upper_bound=r)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    return (ok & (patch_of[i] != own_patch[:, None])).sum(1)


def one(patient):
    a = CTX['a']
    out = a.out / a.split / f'{patient}.npz'
    if out.exists() and not a.redo:
        return patient, None
    t0 = time.time()
    meta = CTX['meta'][patient]
    A = np.asarray(meta['A'], float)
    Ainv = np.linalg.inv(A)
    axes = meta['starts']
    rows = pickle.loads((a.rows / 'overlap' / f'{patient}-node{PF.NODE_T:g}.pkl').read_bytes())
    nodes, npatch, nscore, nface, edges, grid = PF.patch_graphs(rows, A, axes)
    with np.load(a.maps / f'{patient}-centreline.npz') as z:
        regions = CL.MapRegions(z['prob_u8'], A)
    touch_cost = {}
    run0 = regions.run

    def run_keep(ids, pts, interest):  # the ceiling's candidates() calls this once; keep the contact costs
        r = run0(ids, pts, interest)
        touch_cost.update(r)
        return r
    regions.run = run_keep
    cand, on = PF.candidates(nodes, npatch, edges, grid, regions)
    N, E = len(nodes), len(edges)
    starts = np.asarray([r['start'] for r in rows], float)

    # ---- node block
    vox = nodes @ Ainv.T
    loc = vox - starts[npatch]
    face_d = np.min(np.minimum(loc + 0.5, SIZE - 0.5 - loc), axis=1)
    ea = np.asarray([e['a'] for e in edges], int)
    eb = np.asarray([e['b'] for e in edges], int)
    deg = np.bincount(np.r_[ea, eb], minlength=N).astype(float)
    ntree = cKDTree(nodes)
    other2 = other_count(ntree, nodes, npatch, npatch, SAME_MM)
    nblock = np.stack([nscore, nface.astype(float), face_d, deg, regions.p_at(nodes), other2, windows_at(vox, axes)], 1)
    # out-tangents of each node's own edges (up to 4 per node)
    curves = np.stack([e['curve'] for e in edges]) if E else np.zeros((0, 64, 3))
    tan = np.zeros((N, 4, 3))
    ntan = np.zeros(N, int)
    for e_i in range(E):
        for u, t in ((ea[e_i], unit(curves[e_i, 4] - curves[e_i, 0])), (eb[e_i], unit(curves[e_i, -5] - curves[e_i, -1]))):
            if ntan[u] < 4:
                tan[u, ntan[u]] = t
                ntan[u] += 1

    def nb(u):
        return nblock[u]

    def minmax(x, y):  # per feature: min, max (order-free in the two nodes)
        return np.stack([np.minimum(x, y), np.maximum(x, y)], 2).reshape(len(x), -1)

    # ---- edge features
    escore = np.asarray([e['score'] for e in edges], float)
    epatch = np.asarray([e['patch'] for e in edges], int)
    seg = np.linalg.norm(np.diff(curves, axis=1), axis=2)
    arc = seg.sum(1)
    chord = np.linalg.norm(curves[:, -1] - curves[:, 0], axis=1)
    cloc = curves @ Ainv.T - starts[epatch][:, None]
    cface = np.min(np.minimum(cloc + 0.5, SIZE - 0.5 - cloc), axis=2)
    cmap = regions.p_at(curves.reshape(-1, 3)).reshape(E, 64)
    c16 = curves[:, np.linspace(0, 63, 16).round().astype(int)]  # 16 samples per curve for agreement
    p16 = np.repeat(epatch, 16)
    e16 = np.repeat(np.arange(E), 16)
    ctree = cKDTree(c16.reshape(-1, 3))
    d, i = ctree.query(c16.reshape(-1, 3), k=48, distance_upper_bound=1.5)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    oth = ok & (p16[i] != p16[:, None])
    interior = np.tile(np.r_[False, False, np.ones(12, bool), False, False], E)
    covered = oth.any(1)
    drawn = np.zeros(E)
    np.add.at(drawn, e16[interior], covered[interior])
    drawn /= 12.0
    # windows drawing >= 50% of the curve: count interior samples hit per (edge, other patch)
    rr, cc = np.nonzero(oth & interior[:, None])
    key = np.unique(np.stack([e16[rr], p16[i[rr, cc]], rr], 1), axis=0)  # one hit per (edge, patch, sample)
    ek, cnt = np.unique(key[:, :2], axis=0, return_counts=True)
    copies = np.zeros(E)
    np.add.at(copies, ek[cnt >= 6, 0], 1)
    pmax = np.zeros(E)
    if len(rr):
        np.maximum.at(pmax, e16[rr], escore[e16[i[rr, cc]]])
    mid_vox = curves[:, 32] @ Ainv.T
    wmid = windows_at(mid_vox, axes)
    with np.errstate(divide='ignore'):
        logit = np.log(np.clip(escore, 1e-4, 1 - 1e-4) / (1 - np.clip(escore, 1e-4, 1 - 1e-4)))
    edge_x = np.concatenate([np.stack([escore, logit], 1), minmax(nb(ea), nb(eb)),
                             np.stack([arc, chord, chord / np.maximum(arc, 1e-6), cface.min(1), cface.mean(1)], 1), q5(cmap),
                             np.stack([wmid, drawn, copies, copies / np.maximum(wmid - 1, 1), pmax], 1)], 1) if E else np.zeros((0, len(EDGE)))

    # ---- pair features
    keys = list(cand)
    U = np.asarray([k[0] for k in keys], int)
    V = np.asarray([k[1] for k in keys], int)
    kind = np.asarray([{'dup': 0, 'touch': 1, 'near': 2}[cand[k]] for k in keys], int)
    P = len(keys)
    duv = nodes[V] - nodes[U]
    dist = np.linalg.norm(duv, axis=1)
    sp = nodes[U][:, None] + np.linspace(0, 1, 8)[None, :, None] * duv[:, None]
    smap = regions.p_at(sp.reshape(-1, 3)).reshape(P, 8)
    tcost = np.asarray([touch_cost.get(u, {}).get(v, touch_cost.get(v, {}).get(u, -1.0)) for u, v in zip(U, V)], float)
    dn = unit(duv)

    def cont(w, dvec):  # how well the segment leaving w continues w's own edges (1: straight through)
        c = -(tan[w] * dvec[:, None]).sum(2)
        c = np.where(np.arange(4)[None] < ntan[w][:, None], c, -1.0)
        return np.where(ntan[w] > 0, c.max(1), 0.0)
    cu, cv = cont(U, dn), cont(V, -dn)
    # distance of each node to the other node's patch curves (nearest 64 curve samples within 6 mm)
    dd, ii = ctree.query(nodes, k=64, distance_upper_bound=6.0)
    okn = np.isfinite(dd)
    ii = np.where(okn, ii, 0)

    def to_patch(w, p):
        m = okn[w] & (p16[ii[w]] == p[:, None])
        return np.where(m, dd[w], 6.0).min(1)
    tvu, tuv = to_patch(V, npatch[U]), to_patch(U, npatch[V])
    between = np.zeros(P)
    for f in (0.25, 0.5, 0.75):
        bd, bi = ntree.query(nodes[U] + f * duv, k=16, distance_upper_bound=1.0)
        okb = np.isfinite(bd)
        bi = np.where(okb, bi, 0)
        own = (npatch[bi] == npatch[U][:, None]) | (npatch[bi] == npatch[V][:, None])
        between += (okb & own & (bi != U[:, None]) & (bi != V[:, None])).sum(1)
    pair_x = np.concatenate([np.eye(3)[kind], np.stack([dist, np.log(dist + 0.1)], 1), minmax(nb(U), nb(V)), q5(smap),
                             np.stack([(tcost >= 0).astype(float), tcost, np.minimum(cu, cv), np.maximum(cu, cv),
                                       (ntan[U] > 0).astype(float) + (ntan[V] > 0), np.minimum(tvu, tuv), np.maximum(tvu, tuv), between], 1)], 1) \
        if P else np.zeros((0, len(PAIR)))

    # ---- node-on-curve features
    on_a = np.asarray(on, int).reshape(-1, 3)
    O = len(on_a)
    if O:
        ou, oe, ok_ = on_a[:, 0], on_a[:, 1], on_a[:, 2]
        pt = curves[oe, ok_]
        cum = np.c_[np.zeros(E), np.cumsum(seg, 1)]
        to_end = np.minimum(cum[oe, ok_], arc[oe] - cum[oe, ok_])
        ctan = unit(curves[oe, np.minimum(ok_ + 2, 63)] - curves[oe, np.maximum(ok_ - 2, 0)])
        al = np.abs((tan[ou] * ctan[:, None]).sum(2))
        al = np.where(np.arange(4)[None] < ntan[ou][:, None], al, 0.0).max(1)
        on_x = np.concatenate([np.stack([np.linalg.norm(nodes[ou] - pt, axis=1), np.minimum(ok_, 63 - ok_) / 63.0, to_end], 1), nb(ou),
                               np.stack([escore[oe], cface[oe, ok_], drawn[oe], wmid[oe], regions.p_at(pt), al, (ntan[ou] > 0).astype(float)], 1)], 1)
    else:
        on_x = np.zeros((0, len(ON)))

    # ---- GT labels (the ceilings' rules)
    gt, _, _ = M.gt_of(patient)
    G = GTTree(*gt)
    lab, on_lab, is_on = PF.gt_labels(nodes, npatch, edges, cand, on, G)
    pair_y = np.asarray([{'neither': 0, 'same': 1, 'connected': 2}[lab[k]] for k in keys], np.int8)
    y_geom, _ = RF.labels(curves, arc, G) if E else (np.zeros(0, np.int8), None)
    gn = np.asarray(gt[0], float)
    glinks = {(min(u, v), max(u, v)) for u, v, _ in gt[1]}
    gmatch = np.full(N, -1)
    for pi in np.unique(npatch):
        idx = np.flatnonzero(npatch == pi)
        dmat = np.linalg.norm(nodes[idx][:, None] - gn[None], axis=-1)
        r_, c_ = linear_sum_assignment(np.where(dmat <= 2.0, dmat, 1e6))
        good = dmat[r_, c_] <= 2.0
        gmatch[idx[r_[good]]] = c_[good]

    def strict(u, v):
        x, y = gmatch[u], gmatch[v]
        return (x >= 0) & (y >= 0) & (x != y) & np.asarray([(min(p, q), max(p, q)) in glinks for p, q in zip(x, y)], bool)
    y_strict = strict(ea, eb).astype(np.int8) if E else np.zeros(0, np.int8)
    pair_y_strict = ((pair_y == 2) & strict(U, V)).astype(np.int8) if P else np.zeros(0, np.int8)

    for name, x, n in (('edge', edge_x, EDGE), ('pair', pair_x, PAIR), ('on', on_x, ON)):
        assert x.shape[1] == len(n) and np.isfinite(x).all(), (name, x.shape, len(n))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, n_nodes=N, n_edges=E, edge_x=edge_x.astype(np.float32), edge_y_geom=np.asarray(y_geom, np.int8), edge_y_strict=y_strict,
                        pair_uv=np.stack([U, V], 1).astype(np.int32), pair_kind=kind.astype(np.int8), pair_x=pair_x.astype(np.float32),
                        pair_y=pair_y, pair_y_strict=pair_y_strict, on_uek=on_a.astype(np.int32), on_x=on_x.astype(np.float32),
                        on_y=np.asarray(on_lab, np.int8))
    os.replace(tmp, out)
    st = dict(nodes=N, edges=E, keep_geom=int(np.sum(y_geom)), keep_strict=int(y_strict.sum()), pairs=dict(Counter(cand.values())),
              pair_labels=dict(zip(*[x.tolist() for x in np.unique(pair_y, return_counts=True)])), connected_strict=int(pair_y_strict.sum()),
              on=O, on_same=int(np.sum(on_lab)), seconds=round(time.time() - t0))
    print(f'{patient} {json.dumps(st)}', flush=True)
    return patient, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--split', choices=('train', 'val'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--patients', nargs='+')
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--redo', action='store_true')
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    PF.CTX.update(a=SimpleNamespace(fallback=FALLBACK))
    meta = S.load_meta(a.rows / 'overlap')
    patients = sorted(a.patients) if a.patients else sorted(meta)
    assert set(patients) <= set(meta), sorted(set(patients) - set(meta))
    CTX.update(a=a, meta=meta)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'features.json').write_text(json.dumps(dict(edge=EDGE, pair=PAIR, on=ON, node_block=NODE, fallback_mm=FALLBACK,
                                                         node_t=PF.NODE_T, edge_t=PF.EDGE_T), indent=1) + '\n')
    workers = a.workers or max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '2')) // 2)
    print(f'{a.split}: {len(patients)} volumes, {workers} workers, rows {a.rows}, maps {a.maps}, out {a.out}', flush=True)
    with mp.get_context('fork').Pool(min(workers, len(patients))) as pool:
        for p, st in pool.imap_unordered(one, patients):
            if st is None:
                print(f'{p} already done', flush=True)
    print(f'done {time.strftime("%Y-%m-%dT%H:%M:%S")}', flush=True)


if __name__ == '__main__':
    main()
