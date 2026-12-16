#!/usr/bin/env python3
"""Learned patch-graph fusion, stage 1: candidates, GT labels and the ORACLE ceiling (2 Dec 2026, CPU; user's design of
2 Dec, docs/research/parse_dvg_20261128.md). Nothing is trained or chosen here; validation volumes, diagnostic.

Per-patch graphs (adopted-decoding rows, node 0.20 / edge 0.75, the per-patch point chosen on training volumes) are all
kept WHOLE (no core cut). For every pair of overlapping patches (up to 26 neighbours per patch) the candidates are:
  dup      node pairs closer than 2 mm (possible duplicates of one point);
  touch    node pairs whose geodesic territories touch on the averaged centreline map (all patch nodes are seeds; the
           model's own neighbour rule, as scripts/centreline_stitch_20261202.MapRegions);
  near     the remaining node pairs closer than FALLBACK mm (user: fallback);
  on       a node and the nearest sample of an overlapping patch's curve within 2 mm, when that patch has no node within
           2 mm of it ("this node lies on the other patch's curve").
GT labels (2 mm GT; scripts/refine_features_20261130.GTTree): a point is on the tree when it snaps within 2 mm;
  same       both on the tree with <= 2 mm between their snaps along the tree, or both off the tree and <= 2 mm apart;
  connected  (node pairs, not same) both on the tree, no bifurcation strictly between them, and no other node of the two
             patches lying between them along the tree (consecutive).
Oracle assembly (what a perfect head would produce): 'same' node pairs merged; 'same' node-on-curve pairs spliced (the
curve is split at that sample and the node merged there); 'connected' pairs joined by a straight segment; a stretch drawn
by several patches (two pieces between the same two merged points) kept once, the copy with the highest patch edge
score (user: a single edge after stitching); then the 2 mm cleaning and the volume scorer.
Rows reported: union (every patch graph whole, nothing merged), oracle_same (merges and splices only), oracle (all
decisions), baseline (current stitcher, same rows and point), d1 (Direction 1 traced-only, its own point).
usage: patch_fusion_oracle_20261202.py --rows DIR --maps DIR --d1 DIR --out JSON [--fallback MM] [--subjects N]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import centreline_stitch_20261202 as CL  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import refine_features_20261130 as RF  # noqa: E402
from refine_features_20261130 import GTTree  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

SIZE, NODE_T, EDGE_T, SAME_MM, FACE_VOX = 64, 0.2, 0.75, 2.0, 1.5
CTX = {}
INFO = {}


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def patch_graphs(rows, A, axes):
    """All patch nodes (mm, patch, score, face flag) and kept edges (patch, node ids, score, 64-sample curve mm)."""
    gidx = [{s: i for i, s in enumerate(ax)} for ax in axes]
    nodes, npatch, nscore, nface, edges = [], [], [], [], []
    grid = []
    for pi, r in enumerate(rows):
        st = np.asarray(r['start'], float)
        grid.append([gidx[k][int(st[k])] for k in range(3)])
        keep = r['node_scores'] >= NODE_T
        loc = {}
        vox = r['nodes'] * SIZE
        for i in np.flatnonzero(keep):
            loc[int(i)] = len(nodes)
            nodes.append((vox[i] + st) @ A.T)
            npatch.append(pi)
            nscore.append(float(r['node_scores'][i]))
            nface.append(bool(np.min(np.minimum(vox[i] + 0.5, SIZE - 0.5 - vox[i])) <= FACE_VOX))
        if r['edge_scores'] is None or not len(r['pairs']):
            continue
        for k, (a, b) in enumerate(r['pairs']):
            if keep[a] and keep[b] and r['edge_scores'][k] >= EDGE_T:
                edges.append(dict(patch=pi, a=loc[int(a)], b=loc[int(b)], score=float(r['edge_scores'][k]),
                                  curve=(np.asarray(r['curves'][k], float) * SIZE + st) @ A.T))
    return (np.asarray(nodes).reshape(-1, 3), np.asarray(npatch), np.asarray(nscore), np.asarray(nface), edges, np.asarray(grid))


def overlapping(grid, p, q):
    return (p != q) & np.all(np.abs(grid[p] - grid[q]) <= 1, axis=-1)


def candidates(nodes, npatch, edges, grid, regions):
    """Node-node candidates {(u, v): kind} (u < v) and node-on-curve candidates [(u, edge, sample)]."""
    t = cKDTree(nodes)
    cand = {}
    for u, v in t.query_pairs(SAME_MM, output_type='ndarray'):
        if overlapping(grid, npatch[u], npatch[v]):
            cand[(min(u, v), max(u, v))] = 'dup'
    ids = list(range(len(nodes)))
    touch = regions.run(ids, nodes, set(ids))
    for u, nb in touch.items():
        for v in nb:
            k = (min(u, v), max(u, v))
            if k not in cand and overlapping(grid, npatch[u], npatch[v]):
                cand[k] = 'touch'
    for u, v in t.query_pairs(CTX['a'].fallback, output_type='ndarray'):
        k = (min(u, v), max(u, v))
        if k not in cand and overlapping(grid, npatch[u], npatch[v]):
            cand[k] = 'near'
    # node on another patch's curve
    if edges:
        pts = np.concatenate([e['curve'] for e in edges])
        eid = np.repeat(np.arange(len(edges)), [len(e['curve']) for e in edges])
        kid = np.concatenate([np.arange(len(e['curve'])) for e in edges])
        epatch = np.asarray([e['patch'] for e in edges])[eid]
        ct = cKDTree(pts)
        on = []
        hits = ct.query_ball_point(nodes, SAME_MM)
        for u, h in enumerate(hits):
            if not h:
                continue
            h = np.asarray(h)
            ok = overlapping(grid, np.full(len(h), npatch[u]), epatch[h])
            if not ok.any():
                continue
            h = h[ok]
            d = np.linalg.norm(pts[h] - nodes[u], axis=1)
            near_nodes = t.query_ball_point(nodes[u], SAME_MM)
            has_node = {int(npatch[w]) for w in near_nodes if w != u}
            best = {}
            for j, dj in zip(h, d):
                q = int(epatch[j])
                if q in has_node:
                    continue
                if q not in best or dj < best[q][1]:
                    best[q] = (j, dj)
            for q, (j, dj) in best.items():
                on.append((u, int(eid[j]), int(kid[j])))
    else:
        on = []
    return cand, on


def gt_labels(nodes, npatch, edges, cand, on, gt):
    d, v = gt.snap(nodes)
    is_on = d <= SAME_MM
    keys = list(cand)
    U = np.asarray([k[0] for k in keys], int)
    V = np.asarray([k[1] for k in keys], int)

    def path(a, b):
        c = gt.lca(a, b)
        return gt.dist[a] + gt.dist[b] - 2 * gt.dist[c], gt.jc[a] + gt.jc[b] - 2 * gt.jc[c] + gt.isj[c] - gt.isj[a] - gt.isj[b]
    same = np.zeros(len(keys), bool)
    conn = np.zeros(len(keys), bool)
    if len(keys):
        both = is_on[U] & is_on[V] & (gt.comp[v[U]] == gt.comp[v[V]])
        pl, jn = np.full(len(keys), np.inf), np.zeros(len(keys), int)
        if both.any():
            pl[both], jn[both] = path(v[U[both]], v[V[both]])
        off = ~is_on[U] & ~is_on[V]
        same = (both & (pl <= SAME_MM)) | (off & (np.linalg.norm(nodes[U] - nodes[V], axis=1) <= SAME_MM))
        cand_c = np.flatnonzero(both & ~same & (jn <= 0))
        # consecutive: no other on-tree node of the two patches strictly between them along the tree
        by_pair = defaultdict(list)
        for i in cand_c:
            by_pair[(npatch[U[i]], npatch[V[i]])].append(i)
        members = defaultdict(list)
        for w in np.flatnonzero(is_on):
            members[int(npatch[w])].append(w)
        for (p, q), idx in by_pair.items():
            W = np.asarray(sorted(set(members[int(p)]) | set(members[int(q)])), int)
            for i in idx:
                u, w_ = U[i], V[i]
                o = W[(W != u) & (W != w_)]
                if len(o):
                    pu, _ = path(np.full(len(o), v[u]), v[o])
                    pv, _ = path(np.full(len(o), v[w_]), v[o])
                    between = (np.abs(pu + pv - pl[i]) <= 0.5) & (pu > SAME_MM) & (pv > SAME_MM)
                    if between.any():
                        continue
                conn[i] = True
    lab = {k: ('same' if s else 'connected' if c else 'neither') for k, s, c in zip(keys, same, conn)}
    on_lab = []
    for u, e, k in on:
        pnt = edges[e]['curve'][k]
        dp, vp = gt.snap(pnt[None])
        if is_on[u] and dp[0] <= SAME_MM and gt.comp[v[u]] == gt.comp[vp[0]]:
            pl, _ = path(np.asarray([v[u]]), vp)
            on_lab.append(bool(pl[0] <= SAME_MM))
        elif not is_on[u] and dp[0] > SAME_MM:
            on_lab.append(bool(np.linalg.norm(nodes[u] - pnt) <= SAME_MM))
        else:
            on_lab.append(False)
    return lab, np.asarray(on_lab, bool), is_on


def assemble(nodes, nface, edges, same_pairs, on_same, connect_pairs, geom=False, drop=None):
    drop = drop or set()
    """Graph from patch graphs + decisions: merges, splices, connections; one copy per stretch; Volume graph after cleaning."""
    uf = UF()
    N = len(nodes)
    for u, w in same_pairs:
        uf.union(int(u), int(w))
    splice = defaultdict(dict)  # edge -> {sample: point id}
    pos = {i: nodes[i] for i in range(N)}
    nxt = N
    for u, e, k in on_same:
        if k in (0, len(edges[e]['curve']) - 1):
            end = edges[e]['a'] if k == 0 else edges[e]['b']
            uf.union(int(u), int(end))
            continue
        if k not in splice[e]:
            splice[e][k] = nxt
            pos[nxt] = edges[e]['curve'][k]
            nxt += 1
        uf.union(int(u), splice[e][k])
    segs = {}
    for e_i, e in enumerate(edges):
        if e_i in drop:
            continue
        cuts = [(0, e['a'])] + sorted(splice[e_i].items()) + [(len(e['curve']) - 1, e['b'])]
        for (k0, p0), (k1, p1) in zip(cuts[:-1], cuts[1:]):
            ra, rb = uf.find(p0), uf.find(p1)
            poly = e['curve'][k0:k1 + 1]
            if ra == rb:
                if np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() < 4.0:
                    continue
            key = (min(ra, rb), max(ra, rb))
            if key not in segs or e['score'] > segs[key][0]:
                segs[key] = (e['score'], poly if ra <= rb else poly[::-1])
    for u, w in connect_pairs:
        ra, rb = uf.find(int(u)), uf.find(int(w))
        key = (min(ra, rb), max(ra, rb))
        if ra != rb and key not in segs:
            a_, b_ = (u, w) if ra <= rb else (w, u)
            segs[key] = (1.0, np.linspace(nodes[a_], nodes[b_], 8))
    dropped = 0
    if geom:  # one copy per stretch, by geometry: best-scored pieces first; a piece >= 80% inside 1.5 mm of kept ones is a copy
        occ = CL.Occupancy(np.zeros((0, 3)))
        kept = {}
        for key, (sc_, poly) in sorted(segs.items(), key=lambda kv: -kv[1][0]):
            q = S.densify(np.asarray(poly, float), 0.5)
            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            mid = (cum >= 2.0) & (cum <= cum[-1] - 2.0)
            if mid.sum() >= 2 and occ.covered(q[mid]).mean() >= 0.8:
                dropped += 1
                continue
            kept[key] = (sc_, poly)
            occ.add(q)
        segs = kept
    members = defaultdict(list)
    for x in pos:
        members[uf.find(x)].append(x)
    # diagnostics: spread of merged groups, rings, duplicated length left, loops of the merged segment graph
    ext = [float(np.ptp(np.asarray([pos[m] for m in mem]), axis=0).max()) for mem in members.values() if len(mem) > 1]
    rings = sum(1 for (ra, rb) in segs if ra == rb)
    samp, sid = [], []
    for i, (_, poly) in enumerate(segs.values()):
        q = S.densify(np.asarray(poly, float), 0.5)
        samp.append(q)
        sid.append(np.full(len(q), i))
    dup_mm = 0.0
    if samp:
        allq, alli = np.concatenate(samp), np.concatenate(sid)
        tq = cKDTree(allq)
        for i, q in enumerate(samp):
            hits = tq.query_ball_point(q, 1.0)
            dup_mm += 0.5 * sum(1 for h, j in zip(hits, range(len(q))) if 2 <= j < len(q) - 2 and any(alli[k] != i for k in h))
    ends = {r for k in segs for r in k}
    parent = {r: r for r in ends}

    def f(r):
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r
    comps = len(ends)
    for ra, rb in segs:
        a_, b_ = f(ra), f(rb)
        if a_ != b_:
            parent[a_] = b_
            comps -= 1
    INFO.clear()
    INFO.update(segments=len(segs), rings=rings, groups=len(ext), group_extent_p50=float(np.median(ext)) if ext else 0.0,
                group_extent_p95=float(np.percentile(ext, 95)) if ext else 0.0, groups_over_4mm=int(sum(e_ > 4 for e_ in ext)),
                duplicated_mm=dup_mm, loops_before_cleaning=len(segs) - len(ends) + comps, geometric_copies_dropped=dropped)
    g = S.Volume()
    vid = {}
    used = {r for k in segs for r in k}
    for r, mem in members.items():
        if drop and r not in used:  # with dropped edges, points left without any edge are dropped too
            continue
        protect = any(m < N and not nface[m] for m in mem)
        vid[r] = g.add(np.mean([pos[m] for m in mem], 0), boundary=protect)
    for (ra, rb), (_, poly) in segs.items():
        g.chain(vid[ra], [np.asarray(q, float) for q in poly[1:-1]], vid[rb])
    simplify(g, 2.0)
    return g.graph()


def one(patient):
    a = CTX['a']
    t0 = time.time()
    meta = M.CTX['meta'][str(a.rows)][patient]
    A = np.asarray(meta['A'], float)
    rows = pickle.loads((a.rows / 'overlap' / f'{patient}-node{NODE_T:g}.pkl').read_bytes())
    nodes, npatch, nscore, nface, edges, grid = patch_graphs(rows, A, meta['starts'])
    with np.load(a.maps / f'{patient}-centreline.npz') as z:
        regions = CL.MapRegions(z['prob_u8'], A)
    cand, on = candidates(nodes, npatch, edges, grid, regions)
    gt, tree, _ = M.gt_of(patient)
    G = GTTree(*gt)
    lab, on_lab, is_on = gt_labels(nodes, npatch, edges, cand, on, G)
    kinds = Counter(cand.values())
    stats = dict(nodes=int(len(nodes)), face_nodes=int(nface.sum()), on_tree_nodes=int(is_on.sum()), edges=len(edges),
                 candidates=dict(kinds), on_curve=len(on), labels={k: dict(Counter(lab[c] for c in cand if cand[c] == k)) for k in kinds},
                 on_curve_same=int(on_lab.sum()))
    same = [k for k, l in lab.items() if l == 'same']
    conn = [k for k, l in lab.items() if l == 'connected']
    on_same = [o for o, l in zip(on, on_lab) if l]
    graphs, diag = {}, {}
    # keep / drop: the model's own edge rule on each patch edge (refine_features_20261130.labels: curve >= 90% within
    # 1.5 mm of the GT, ends within 2 mm, no bifurcation skipped, GT path length within 0.3 x arc + 2 mm)
    emm = np.stack([e['curve'] for e in edges]) if edges else np.zeros((0, 64, 3))
    arc = np.linalg.norm(np.diff(emm, axis=1), axis=2).sum(1)
    elab, _ = RF.labels(emm, arc, G)
    drop = set(np.flatnonzero(elab == 0).tolist())
    stats['patch_edges_kept_by_oracle'] = int(len(edges) - len(drop))
    # strict rule (like Direction 1's oracle and the model's training labels): per patch, nodes matched one-to-one to
    # GT nodes within 2 mm; an edge or a link is kept only when both its nodes are matched to GT nodes joined by a GT edge
    from scipy.optimize import linear_sum_assignment
    gn = np.asarray(gt[0], float)
    glinks = {(min(u, v), max(u, v)) for u, v, _ in gt[1]}
    gmatch = np.full(len(nodes), -1)
    for pi in np.unique(npatch):
        idx = np.flatnonzero(npatch == pi)
        dd = np.linalg.norm(nodes[idx][:, None] - gn[None], axis=-1)
        r_, c_ = linear_sum_assignment(np.where(dd <= 2.0, dd, 1e6))
        ok_ = dd[r_, c_] <= 2.0
        gmatch[idx[r_[ok_]]] = c_[ok_]

    def strict(u, v):
        a_, b_ = gmatch[u], gmatch[v]
        return a_ >= 0 and b_ >= 0 and a_ != b_ and (min(a_, b_), max(a_, b_)) in glinks
    drop_strict = {i for i, e in enumerate(edges) if not strict(e['a'], e['b'])}
    conn_strict = [k for k in conn if strict(*k)]
    stats['patch_edges_kept_strict'] = int(len(edges) - len(drop_strict))
    for name, args, geom, dr in (('union', ([], [], []), False, None), ('oracle_same', (same, on_same, []), False, None), ('oracle', (same, on_same, conn), False, None),
                                 ('oracle_same_geom', (same, on_same, []), True, None), ('oracle_geom', (same, on_same, conn), True, None),
                                 ('oracle_keep_same', (same, on_same, []), True, drop), ('oracle_keep', (same, on_same, conn), True, drop),
                                 ('oracle_strict_same', (same, on_same, []), True, drop_strict), ('oracle_strict', (same, on_same, conn_strict), True, drop_strict)):
        graphs[name] = assemble(nodes, nface, edges, *args, geom=geom, drop=dr)
        diag[name] = dict(INFO)
    graphs['baseline'] = M.graph_baseline(a.rows, patient, NODE_T, EDGE_T, {})
    graphs['d1'] = M.graph_d1(a.d1, patient, 0.2, 0.7, {}, traced_only=True)
    stats['assembly'] = diag
    print(f'{patient} assembly diagnostics: {json.dumps(diag)}', flush=True)
    res = dict(stats=stats)
    for name, graph in graphs.items():
        r = M.evaluate(graph, gt, tree)
        r['apls'] = dict(apls_3d=None, apls_gt_to_pred=None)
        res[name] = r
    sc = {n: res[n]['score'] for n in graphs}
    f1 = lambda s: 2 * s['edge_tp'] / max(1, s['edges'] + s['gt_edges'])  # noqa: E731
    print(f'{patient}: {json.dumps(stats)} | ' + ' '.join(f"{n} F1 {f1(s):.3f} b0 {s['beta0']} b1 {s['beta1']} R {s['cl_gt_ok'] / max(1, s['cl_gt']):.3f}"
                                                         for n, s in sc.items()) + f' | {time.time() - t0:.0f} s', flush=True)
    return patient, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fallback', type=float, default=10.0)
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']),
                 meta={str(a.rows): S.load_meta(a.rows / 'overlap')})
    CTX.update(a=a)
    patients = sorted(M.CTX['meta'][str(a.rows)])
    patients = patients[:a.subjects] if a.subjects else patients
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(patients))) as pool:
        per = dict(pool.map(one, patients))
    names = ['union', 'oracle_same', 'oracle', 'oracle_same_geom', 'oracle_geom', 'oracle_keep_same', 'oracle_keep', 'oracle_strict_same', 'oracle_strict', 'baseline', 'd1']
    pooled = {n: M.summary(per, n, range(len(patients))) for n in names}
    comp = {f'{n}-baseline': M.paired(per, n, 'baseline') for n in ('oracle_same', 'oracle', 'oracle_same_geom', 'oracle_geom', 'oracle_keep_same', 'oracle_keep', 'oracle_strict_same', 'oracle_strict', 'd1')} if len(patients) > 1 else {}
    if len(patients) > 1:
        comp['oracle-d1'] = M.paired(per, 'oracle', 'd1')
        comp['oracle_geom-d1'] = M.paired(per, 'oracle_geom', 'd1')
        comp['oracle_keep_same-d1'] = M.paired(per, 'oracle_keep_same', 'd1')
        comp['oracle_keep-d1'] = M.paired(per, 'oracle_keep', 'd1')
        comp['oracle_strict_same-d1'] = M.paired(per, 'oracle_strict_same', 'd1')
        comp['oracle_strict-d1'] = M.paired(per, 'oracle_strict', 'd1')
    out = dict(definition=__doc__, fallback_mm=a.fallback, patients=patients, pooled=pooled, paired=comp, per_volume=per)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for n in names:
        r = pooled[n]
        print(f"POOLED {n}: edge F1 {r['edge_f1']:.3f} (P {r['edge_precision']:.3f} R {r['edge_recall']:.3f}) node F1 {r['node_f1']:.3f} "
              f"cl P/R {r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f} "
              f"largest {r['largest_piece_share']:.3f}", flush=True)
    for k, c in comp.items():
        print(k, ' '.join(f"{m} {c[m]['point']:+.3f} [{c[m]['ci95'][0]:+.3f}, {c[m]['ci95'][1]:+.3f}]" for m in ('edge_f1', 'beta0_abs_error', 'beta1_abs_error', 'centreline_recall')), flush=True)


if __name__ == '__main__':
    main()
