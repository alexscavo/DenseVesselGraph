#!/usr/bin/env python3
"""Learned seam joins (1 Dec 2026, CPU; the patch model is frozen): can a decision about which cut vessel continues
where reconnect our stitched volume graphs? The ceiling first (joins accepted from the ground truth), then a
classifier trained on training volumes.

The current stitcher (stitch_splines_20261117.stitch: each region from the patch whose core contains it, cut points
paired across each seam by Hungarian matching within 2 mm) leaves cut points without a partner ("open cuts"). An open
cut was made on a patch edge that continues beyond that patch's core. Candidate join of an open cut: follow the cut
edge's own B-spline outward (through the patch's degree-2 nodes into its next kept edge: at most 3 edges, 40 mm)
until it comes within 2 mm of a vertex of ANOTHER connected piece of the stitched graph (an open end preferred); the
join = the followed curve + the last step to that vertex. A join only connects different pieces, so it never creates
a loop (joins accepted in order, union-find over pieces).
Arms (same rows, thresholds 0.30 / 0.80, same 2 mm cleaning and scorer as every volume result here):
  current   no joins;
  all       every candidate join, shortest first (no decision);
  oracle    only the candidates that are right on the GT (the ceiling of any classifier on these candidates): the
            joined curve >= 90% within 1.5 mm of the 2 mm GT, both ends within 2 mm of it, and the GT path between
            the ends' nearest GT points within 0.3 x the curve length + 2 mm of the curve length;
  learned   a gradient-boosted classifier on candidate features (no GT), fitted on FIT training volumes; probability
            threshold chosen on HOLDOUT training volumes by pooled edge F1 (ties node F1); highest probability first.
Validation volumes only measure. Paired bootstrap (2000 resamples) against `current`. Caveat: the patch model was
trained on patches of the training volumes, so their candidates are cleaner than validation ones.
With --search union a join may also run along OTHER patches' kept curves (candidates_union).
usage: learned_joins_20261201.py --train-rows DIR --val-rows DIR --fit P.. --holdout P.. --out FILE [--val P..] [--search own|union]
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from fused_volume_score_20261130 import connected_share  # noqa: E402
from refine_features_20261130 import GTTree  # noqa: E402
from refine_select_score_20261130 import KEYS, paired  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

NODE_T, EDGE_T, SIZE = 0.3, 0.8, 64
HIT_MM, STEP_MM, MAX_MM, MAX_EDGES = 2.0, 0.5, 40.0, 3
GRID = [round(t, 2) for t in np.arange(0.10, 0.901, 0.05)]
FEATS = ['arc', 'chord', 'straight', 'hit_mm', 'edges_used', 'score_first', 'score_min', 'node_far', 'deg_w', 'w_end', 'w_open_cut',
         'cos_w', 'log_size_v', 'log_size_w', 'face_vox', 'n_other', 'open_cut_mm']
CTX = {}


# ------------------------------------------------------------------------------------------------ stitched base graph
def base(rows_dir, patient):
    meta = CTX['meta'][str(rows_dir)][patient]
    rows = pickle.loads((Path(rows_dir) / 'overlap' / f'{patient}-node{NODE_T:g}.pkl').read_bytes())
    A = np.asarray(meta['A'], float)
    patches, info = [], []
    for r in rows:
        nodes, keep, edges = SS.patch_splines(r, NODE_T, EDGE_T)
        sc = [] if r['edge_scores'] is None else [float(r['edge_scores'][k]) for k, (a, b) in enumerate(r['pairs'])
                                                   if keep[a] and keep[b] and r['edge_scores'][k] >= EDGE_T]
        assert len(sc) == len(edges)
        patches.append((tuple(int(x) for x in r['start']), nodes, keep, edges))
        info.append((np.asarray(sc), np.asarray(r['node_scores'], float)))
    g, spl, _ = SS.stitch(patches, meta['starts'], A)
    return patches, info, A, g, spl


def components(g):
    ids = sorted(g.adj)
    index = {k: i for i, k in enumerate(ids)}
    e = [(index[a], index[b]) for a in ids for b in g.adj[a] if a < b]
    e = np.asarray(e, int).reshape(-1, 2)
    m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(ids), len(ids)))
    _, lab = connected_components(m, directed=False)
    return {k: int(lab[index[k]]) for k in ids}, np.bincount(lab)


def follow(t, C, u0, u1):
    """Points every STEP_MM along the spline from u0 to u1 (excluding u0, including u1) and their parameters."""
    sp = BSpline(t, C, 3)
    u = np.linspace(u0, u1, 257)
    p = sp(u)
    cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.arange(STEP_MM, cum[-1] - 0.25 * STEP_MM, STEP_MM)
    uu = np.r_[np.interp(s, cum, u), u1]
    return sp(uu), uu, float(cum[-1])


def candidates(patches, info, A, g, spl):
    comp, size = components(g)
    ids = np.asarray(sorted(g.adj))
    tree = cKDTree(np.asarray([g.pos[k] for k in ids]))
    open_cuts = [k for k in ids if len(g.adj[k]) == 1 and k not in g.boundary]
    oc_pos = np.asarray([g.pos[k] for k in open_cuts]).reshape(-1, 3)
    oc_comp = np.asarray([comp[k] for k in open_cuts])
    # every kept curve of every patch, sampled every 1 mm (for the no-hit diagnostic: could another patch's curve go on?)
    allpts, allpatch = [], []
    for key, (t, C) in spl.items():
        q, _, _ = follow(t, C, 0.0, 1.0)
        allpts.append(q), allpatch.append(np.full(len(q), key[0]))
    alltree, allpatch = cKDTree(np.concatenate(allpts)), np.concatenate(allpatch)
    misses = []
    out, stats = [], Counter(open_cuts=len(open_cuts))
    for v in open_cuts:
        src = g.src[v]
        n = next(iter(g.adj[v]))
        if len(src) != 1:
            stats['skip_src'] += 1
            continue
        key, uc = next(iter(src))
        un = [u for k_, u in g.src[n] if k_ == key]
        if not un or un[0] == uc:
            stats['skip_dir'] += 1
            continue
        pi, ei = key
        start, nodes, keep, edges = patches[pi]
        deg = Counter([a for a, b, _, _ in edges] + [b for a, b, _, _ in edges])
        pts, srcs, scores = [], [], []
        u_from, u_to, cur_e, total = uc, (1.0 if uc > un[0] else 0.0), ei, 0.0
        node_far = None
        for step in range(MAX_EDGES):
            t, C = spl[(pi, cur_e)]
            q, uu, L = follow(t, C, u_from, u_to)
            pts.append(q)
            srcs += [frozenset({((pi, cur_e), float(x))}) for x in uu]
            scores.append(float(info[pi][0][cur_e]))
            total += L
            a, b = edges[cur_e][:2]
            end = b if u_to == 1.0 else a
            if node_far is None:
                node_far = float(info[pi][1][end])
            nxt = [j for j, (x, y, _, _) in enumerate(edges) if j != cur_e and end in (x, y)]
            if total >= MAX_MM or deg[end] != 2 or len(nxt) != 1:
                break
            cur_e = nxt[0]
            u_from, u_to = (0.0, 1.0) if edges[cur_e][0] == end else (1.0, 0.0)
            srcs[-1] = srcs[-1] | {((pi, cur_e), u_from)}
        P = np.concatenate(pts)
        near = tree.query_ball_point(P, HIT_MM)
        hit = None
        for i, js in enumerate(near):
            other = [ids[j] for j in js if comp[ids[j]] != comp[v]]
            if other:
                d = {w: float(np.linalg.norm(g.pos[w] - P[i])) for w in other}
                ends = [w for w in other if len(g.adj[w]) == 1]
                w = min(ends or other, key=d.get)
                hit = (i, w, d[w], len(set(comp[x] for x in other)))
                break
        if hit is None:
            stats['no_hit'] += 1
            other = [j for j in alltree.query_ball_point(P[-1], HIT_MM) if allpatch[j] != pi]
            misses.append(dict(pv=g.pos[v].copy(), path=P, other_patch=bool(other)))
            continue
        i, w, hd, n_other = hit
        path = P[:i + 1]
        full = np.vstack([g.pos[v], path, g.pos[w]])
        arc = float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum())
        chord = float(np.linalg.norm(g.pos[w] - g.pos[v]))
        din = full[-1] - full[-3] if len(full) >= 3 else full[-1] - full[0]
        din = din / max(1e-9, np.linalg.norm(din))
        nb = [g.pos[x] for x in g.adj[w]]
        if len(nb) == 1:
            tw = nb[0] - g.pos[w]
            cos_w = float(din @ (tw / max(1e-9, np.linalg.norm(tw))))  # +1: the join runs straight into the end
        elif len(nb) >= 2:
            tw = nb[0] - nb[1]
            cos_w = float(abs(din @ (tw / max(1e-9, np.linalg.norm(tw)))))
        else:
            cos_w = 0.0
        vox = np.linalg.solve(A, path[-1]) - np.asarray(start, float)
        face = float(np.min(np.minimum(vox, SIZE - vox)))
        mask = oc_comp != comp[v]
        oc = float(min(20.0, np.min(np.linalg.norm(oc_pos[mask] - g.pos[v], axis=1)))) if mask.any() else 20.0
        f = dict(arc=arc, chord=chord, straight=chord / max(arc, 1e-6), hit_mm=hd, edges_used=len(scores), score_first=scores[0],
                 score_min=min(scores), node_far=node_far, deg_w=len(nb), w_end=float(len(nb) == 1),
                 w_open_cut=float(len(nb) == 1 and w not in g.boundary), cos_w=cos_w, log_size_v=float(np.log1p(size[comp[v]])),
                 log_size_w=float(np.log1p(size[comp[w]])), face_vox=face, n_other=n_other, open_cut_mm=oc)
        out.append(dict(v=int(v), w=int(w), pv=g.pos[v].copy(), pw=g.pos[w].copy(), path=path, srcs=srcs[:i + 1], x=[f[k] for k in FEATS]))
        stats['candidates'] += 1
    return out, stats, misses


FEATS_U = ['arc', 'chord', 'straight', 'hit_mm', 'curves', 'patches', 'own_share', 'cross_mm', 'score_first', 'score_min', 'score_mean',
           'support_min', 'support_mean', 'deg_w', 'w_end', 'w_open_cut', 'cos_w', 'log_size_v', 'log_size_w', 'n_other', 'open_cut_mm']
OWN_MM, NEAR_V_MM, LINK_MM = 1.5, 3.0, 1.0


def candidates_union(patches, info, A, g, spl):
    """As candidates(), but the join may run along ANY patch's kept curves: shortest path (<= MAX_MM) in the graph of
    all kept curves of all patches (samples every STEP_MM; consecutive samples linked, curve ends at the same patch node
    linked, samples of different curves within LINK_MM linked), avoiding samples within OWN_MM of the open cut's own
    piece (except within NEAR_V_MM of the cut), to the first sample within HIT_MM of another piece."""
    from scipy.sparse.csgraph import dijkstra
    comp, size = components(g)
    ids = np.asarray(sorted(g.adj))
    gtree = cKDTree(np.asarray([g.pos[k] for k in ids]))
    gcomp = np.asarray([comp[k] for k in ids])
    open_cuts = [k for k in ids if len(g.adj[k]) == 1 and k not in g.boundary]
    oc_pos = np.asarray([g.pos[k] for k in open_cuts]).reshape(-1, 3)
    oc_comp = np.asarray([comp[k] for k in open_cuts])
    # union graph of all kept curves
    pts, srcs, keyid, links, ends = [], [], [], [], {}
    keys = sorted(spl)
    n = 0
    for ki, key in enumerate(keys):
        t, C = spl[key]
        q, uu, _ = follow(t, C, 0.0, 1.0)
        q, uu = np.vstack([BSpline(t, C, 3)(0.0), q]), np.r_[0.0, uu]
        pts.append(q), keyid.append(np.full(len(q), ki))
        srcs += [(key, float(x)) for x in uu]
        links.append(np.stack([np.arange(n, n + len(q) - 1), np.arange(n + 1, n + len(q))], 1))
        a, b = patches[key[0]][3][key[1]][:2]
        ends.setdefault((key[0], a), []).append(n), ends.setdefault((key[0], b), []).append(n + len(q) - 1)
        n += len(q)
    U, keyid = np.concatenate(pts), np.concatenate(keyid)
    patch_of = np.asarray([keys[k][0] for k in keyid])
    for js in ends.values():
        links += [np.asarray([[js[0], j]]) for j in js[1:]]
    utree = cKDTree(U)
    cross = utree.query_pairs(LINK_MM, output_type='ndarray')
    cross = cross[keyid[cross[:, 0]] != keyid[cross[:, 1]]]
    L = np.concatenate(links + [cross])
    w_ = np.maximum(np.linalg.norm(U[L[:, 0]] - U[L[:, 1]], axis=1), 1e-6)
    M = coo_matrix((w_, (L[:, 0], L[:, 1])), shape=(n, n)).tocsr()
    M = (M + M.T).tocsr()
    dg, jg = gtree.query(U, distance_upper_bound=max(HIT_MM, OWN_MM))
    ucomp = np.where(np.isfinite(dg), gcomp[np.minimum(jg, len(ids) - 1)], -1)
    by_comp = {}
    for v in open_cuts:
        by_comp.setdefault(comp[v], []).append(v)
    out, misses, stats = [], [], Counter(open_cuts=len(open_cuts))
    for c, vs in by_comp.items():
        vpos = np.asarray([g.pos[v] for v in vs])
        near_v = np.isfinite(cKDTree(vpos).query(U, distance_upper_bound=NEAR_V_MM)[0])
        allowed = ~((ucomp == c) & (dg <= OWN_MM)) | near_v
        D = coo_matrix((allowed.astype(float), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
        Msub = D @ M @ D
        target = (ucomp != c) & (ucomp >= 0) & (dg <= HIT_MM) & allowed
        srcn = []
        for v in vs:
            key, uc = next(iter(g.src[v])) if len(g.src[v]) == 1 else (None, None)
            if key is None:
                srcn.append(-1)
                continue
            mine = np.flatnonzero(keyid == keys.index(key))
            srcn.append(int(mine[np.argmin(np.linalg.norm(U[mine] - g.pos[v], axis=1))]))
        ok = [i for i, s_ in enumerate(srcn) if s_ >= 0]
        stats['skip_src'] += len(vs) - len(ok)
        if not ok:
            continue
        dist, pred = dijkstra(Msub, directed=False, indices=[srcn[i] for i in ok], limit=MAX_MM, return_predecessors=True)
        for row, i in enumerate(ok):
            v = vs[i]
            cand_t = np.flatnonzero(target & np.isfinite(dist[row]))
            if not len(cand_t):
                stats['no_hit'] += 1
                reach = np.flatnonzero(np.isfinite(dist[row]))
                far = reach[np.argmax(dist[row][reach])] if len(reach) else srcn[i]
                misses.append(dict(pv=g.pos[v].copy(), path=U[[far]], other_patch=False))  # diagnostic: farthest reachable sample
                continue
            tnode = int(cand_t[np.argmin(dist[row][cand_t])])
            chain, x = [], tnode
            while x != srcn[i] and x >= 0:
                chain.append(x)
                x = pred[row][x]
            chain = [srcn[i]] + chain[::-1]
            path = U[chain]
            others = [ids[j] for j in gtree.query_ball_point(path[-1], HIT_MM) if gcomp[j] != c]
            dd = {w: float(np.linalg.norm(g.pos[w] - path[-1])) for w in others}
            ends_ = [w for w in others if len(g.adj[w]) == 1]
            w = min(ends_ or others, key=dd.get)
            full = np.vstack([g.pos[v], path, g.pos[w]])
            arc = float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum())
            chord = float(np.linalg.norm(g.pos[w] - g.pos[v]))
            kk = keyid[chain]
            step_len = np.linalg.norm(np.diff(path, axis=0), axis=1)
            cross_mm = float(step_len[kk[1:] != kk[:-1]].sum()) if len(kk) > 1 else 0.0
            sc = np.asarray([info[keys[k][0]][0][keys[k][1]] for k in np.unique(kk)])
            sup = np.asarray([len(set(patch_of[utree.query_ball_point(q, LINK_MM)])) for q in path])
            din = full[-1] - full[-3] if len(full) >= 3 else full[-1] - full[0]
            din = din / max(1e-9, np.linalg.norm(din))
            nb = [g.pos[x] for x in g.adj[w]]
            if len(nb) == 1:
                tw = nb[0] - g.pos[w]
                cos_w = float(din @ (tw / max(1e-9, np.linalg.norm(tw))))
            elif len(nb) >= 2:
                tw = nb[0] - nb[1]
                cos_w = float(abs(din @ (tw / max(1e-9, np.linalg.norm(tw)))))
            else:
                cos_w = 0.0
            mask = oc_comp != c
            oc = float(min(20.0, np.min(np.linalg.norm(oc_pos[mask] - g.pos[v], axis=1)))) if mask.any() else 20.0
            own_key = keys.index(next(iter(g.src[v]))[0])
            f = dict(arc=arc, chord=chord, straight=chord / max(arc, 1e-6), hit_mm=dd[w], curves=len(np.unique(kk)),
                     patches=len(set(patch_of[chain])), own_share=float(np.mean(kk == own_key)), cross_mm=cross_mm,
                     score_first=float(info[keys[kk[0]][0]][0][keys[kk[0]][1]]), score_min=float(sc.min()), score_mean=float(sc.mean()),
                     support_min=float(sup.min()), support_mean=float(sup.mean()), deg_w=len(nb), w_end=float(len(nb) == 1),
                     w_open_cut=float(len(nb) == 1 and w not in g.boundary), cos_w=cos_w, log_size_v=float(np.log1p(size[c])),
                     log_size_w=float(np.log1p(size[comp[w]])), n_other=len(set(gcomp[j] for j in gtree.query_ball_point(path[-1], HIT_MM)) - {c}),
                     open_cut_mm=oc)
            out.append(dict(v=int(v), w=int(w), pv=g.pos[v].copy(), pw=g.pos[w].copy(), path=path,
                            srcs=[frozenset({srcs[j]}) for j in chain], x=[f[k] for k in FEATS_U]))
            stats['candidates'] += 1
    stats['union_samples'], stats['union_cross_links'] = int(n), int(len(cross))
    return out, stats, misses


def gt_label(c, gt):
    full = np.vstack([c['pv'], c['path'], c['pw']])
    arc = float(np.linalg.norm(np.diff(full, axis=0), axis=1).sum())
    on = np.isfinite(gt.tree.query(S.densify(full, 0.5), distance_upper_bound=1.5)[0]).mean()
    (da, db), (va, vb) = gt.tree.query(np.vstack([c['pv'], c['pw']]))
    if da > 2.0 or db > 2.0 or on < 0.9 or gt.comp[va] != gt.comp[vb]:
        return 0
    lca = gt.lca(np.asarray([va]), np.asarray([vb]))[0]
    geo = gt.dist[va] + gt.dist[vb] - 2 * gt.dist[lca]
    return int(abs(geo - arc) <= 0.3 * arc + 2.0)


# ------------------------------------------------------------------------------------------------ per volume
def prepare(job):
    split, rows_dir, patient = job
    g0, A_gt, _ = S.volume_gt_dense(CTX['source_root'], patient)
    simplify(g0, 2.0)
    gt = g0.graph()
    gt_tree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in gt[1]]))
    patches, info, A, g, spl = base(rows_dir, patient)
    assert np.allclose(A, A_gt), patient
    cand, stats, misses = (candidates_union if CTX['search'] == 'union' else candidates)(patches, info, A, g, spl)
    tt = GTTree(*gt)
    for c in cand:
        c['y'] = gt_label(c, tt)
    stats['positives'] = sum(c['y'] for c in cand)
    # open cuts without a candidate: on the GT? how far did the own curve go? does another patch's curve go on there?
    for m in misses:
        on_cut = np.isfinite(tt.tree.query(m['pv'], distance_upper_bound=1.5)[0])
        cont = np.vstack([m['pv'], m['path']])
        on = np.isfinite(tt.tree.query(S.densify(cont, 0.5), distance_upper_bound=1.5)[0]).mean()
        stats['miss_cut_on_gt'] += int(on_cut)
        stats['miss_on_gt_continuation_on_gt'] += int(on_cut and on >= 0.9)
        stats['miss_on_gt_other_patch_goes_on'] += int(on_cut and m['other_patch'])
        stats['miss_continuation_mm_sum'] += float(np.linalg.norm(np.diff(cont, axis=0), axis=1).sum())
    print(f"{split} {patient}: {dict(stats)}", flush=True)
    return patient, dict(split=split, rows=str(rows_dir), cand=cand, stats=dict(stats), gt=gt, gt_tree=gt_tree)


def assemble(job):
    tag, patient, order = job
    d = CTX['vol'][patient]
    patches, info, A, g, spl = base(d['rows'], patient)
    comp, _ = components(g)
    parent = {}

    def root(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    joined = 0
    for ci in order:
        c = d['cand'][ci]
        v, w = c['v'], c['w']
        assert np.allclose(g.pos[v], c['pv']) and np.allclose(g.pos[w], c['pw']), (patient, ci)
        if v not in g.adj or w not in g.adj or root(comp[v]) == root(comp[w]):
            continue
        parent[root(comp[v])] = root(comp[w])
        cur = v
        for p, s in zip(c['path'], c['srcs']):
            k = g.add(p, src=s)
            g.link(cur, k)
            cur = k
        g.link(cur, w)
        joined += 1
    simplify(g, SS.SCALE)
    nodes, edges, _ = SS.export_graph(g, spl)
    graph = (nodes, [(x, y, p) for x, y, p, _ in edges])
    sc = {k: int(v) for k, v in S.score(graph, d['gt']).items()}
    share, pieces = connected_share(graph, d['gt_tree'])
    return (tag, patient), dict(score=sc, largest_piece_share=share, pieces=pieces, joined=joined)


def pool_map(fn, jobs, workers):
    with mp.get_context('fork').Pool(workers) as pool:
        return dict(pool.map(fn, jobs, chunksize=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-rows', type=Path, required=True)
    ap.add_argument('--val-rows', type=Path, required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--holdout', nargs='+', required=True)
    ap.add_argument('--val', nargs='*', default=None, help='validation volumes (default: all of the plan entry)')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--search', choices=['own', 'union'], default='own', help="own: the cut edge's own curve; union: any patch's kept curves")
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    train_p = {index[i]['patient_id'] for i in plan['train_ids']}
    val_all = sorted({index[i]['patient_id'] for i in plan['val_ids']})
    val_p = a.val or val_all
    assert set(a.fit) | set(a.holdout) <= train_p and not set(a.fit) & set(a.holdout), 'fit / holdout: disjoint training volumes'
    assert set(val_p) <= set(val_all)
    CTX.update(search=a.search, source_root=source_root, meta={str(a.train_rows): S.load_meta(a.train_rows / 'overlap'), str(a.val_rows): S.load_meta(a.val_rows / 'overlap')})
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    jobs = [('fit', a.train_rows, p) for p in a.fit] + [('holdout', a.train_rows, p) for p in a.holdout] + [('val', a.val_rows, p) for p in val_p]
    CTX['vol'] = pool_map(prepare, jobs, workers)
    vol = CTX['vol']
    for name, ps in (('fit', a.fit), ('holdout', a.holdout), ('val', val_p)):
        t = Counter()
        for p in ps:
            t.update(vol[p]['stats'])
        print(f"OPEN CUTS {name}: {len(ps)} volumes, {dict(t)}", flush=True)
    # classifier
    feats = FEATS_U if a.search == 'union' else FEATS
    X = lambda ps: np.asarray([c['x'] for p in ps for c in vol[p]['cand']], float).reshape(-1, len(feats))  # noqa: E731
    Y = lambda ps: np.asarray([c['y'] for p in ps for c in vol[p]['cand']], int)  # noqa: E731
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    clf.fit(X(a.fit), Y(a.fit))
    for p in vol:
        prob = clf.predict_proba(X([p]))[:, 1] if vol[p]['cand'] else np.zeros(0)
        for c, q in zip(vol[p]['cand'], prob):
            c['prob'] = float(q)
    ap_ = {}
    for name, ps in (('fit', a.fit), ('holdout', a.holdout), ('val', val_p)):
        y, x = Y(ps), X(ps)
        prob = np.asarray([c['prob'] for p in ps for c in vol[p]['cand']])
        ap_[name] = dict(candidates=int(len(y)), positive_rate=float(y.mean()) if len(y) else 0.0,
                         ap_classifier=float(average_precision_score(y, prob)) if y.any() else None,
                         ap_shortest_first=float(average_precision_score(y, -x[:, 0])) if y.any() else None)
        print(f"CANDIDATES {name}: {ap_[name]}", flush=True)
    by_arc = lambda p: sorted(range(len(vol[p]['cand'])), key=lambda i: vol[p]['cand'][i]['x'][0])  # noqa: E731
    by_prob = lambda p, t: [i for i in sorted(range(len(vol[p]['cand'])), key=lambda i: -vol[p]['cand'][i]['prob'])  # noqa: E731
                            if vol[p]['cand'][i]['prob'] >= t]
    # threshold on the holdout training volumes
    sel_jobs = [(('learned', t), p, by_prob(p, t)) for t in GRID for p in a.holdout] + [(('current', 0), p, []) for p in a.holdout] + \
        [(('oracle', 0), p, [i for i in by_arc(p) if vol[p]['cand'][i]['y']]) for p in a.holdout]
    sel = pool_map(assemble, sel_jobs, workers)
    table = []
    for t in [('current', 0), ('oracle', 0)] + [('learned', t) for t in GRID]:
        r = S.pooled([sel[(t, p)]['score'] for p in a.holdout])
        table.append(dict(arm=t[0], threshold=t[1], **{k: r[k] for k in KEYS}))
    best = max([r for r in table if r['arm'] == 'learned'], key=lambda r: (r['edge_f1'], r['node_f1']))
    t_sel = best['threshold']
    for r in table:
        print(f"HOLDOUT {r['arm']} {r['threshold']}: node F1 {r['node_f1']:.3f} edge F1 {r['edge_f1']:.3f} |b0| {r['beta0_abs_error']:.1f}", flush=True)
    print(f"SELECT learned threshold {t_sel} (holdout edge F1 {best['edge_f1']:.3f})", flush=True)
    # validation
    arms = {'current': lambda p: [], 'all': by_arc, 'oracle': lambda p: [i for i in by_arc(p) if vol[p]['cand'][i]['y']],
            f'learned@{t_sel}': lambda p: by_prob(p, t_sel)}
    res = pool_map(assemble, [(name, p, fn(p)) for name, fn in arms.items() for p in val_p], workers)
    per = {name: {p: res[(name, p)] for p in val_p} for name in arms}
    pooled = {name: {**S.pooled([per[name][p]['score'] for p in val_p]), 'largest_piece_share': float(np.mean([per[name][p]['largest_piece_share'] for p in val_p])),
                     'joins_per_volume': float(np.mean([per[name][p]['joined'] for p in val_p]))} for name in arms}
    comps = {name: paired(per, name, 'current', val_p) for name in arms if name != 'current'}
    out = dict(definition=__doc__, params=dict(node_t=NODE_T, edge_t=EDGE_T, hit_mm=HIT_MM, step_mm=STEP_MM, max_mm=MAX_MM, max_edges=MAX_EDGES, search=a.search, feats=feats, own_mm=OWN_MM, near_v_mm=NEAR_V_MM, link_mm=LINK_MM),
               fit=a.fit, holdout=a.holdout, val=val_p, candidate_stats={p: vol[p]['stats'] for p in vol}, ranking=ap_,
               holdout_table=table, selected_threshold=t_sel, pooled=pooled, minus_current=comps, per_volume=per,
               feature_importance_note='HistGradientBoosting has no built-in importances; see the ranking APs')
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    np.savez_compressed(a.out.with_suffix('.candidates.npz'), feats=np.asarray(feats), **{
        f'{k}_{s}': v for s, ps in (('fit', a.fit), ('holdout', a.holdout), ('val', val_p)) for k, v in (('x', X(ps)), ('y', Y(ps)))})
    for name, r in pooled.items():
        print(f"VAL {name}: node F1 {r['node_f1']:.3f} edge P/R/F1 {r['edge_precision']:.3f}/{r['edge_recall']:.3f}/{r['edge_f1']:.3f} cl P/R "
              f"{r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f} "
              f"largest {r['largest_piece_share']:.3f} joins {r['joins_per_volume']:.0f}", flush=True)
    for name, c in comps.items():
        print(f'{name} - current', ' '.join(f"{k} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({d['higher']}/{len(val_p)})"
                                            for k, d in c.items() if k in ('node_f1', 'edge_f1', 'centreline_recall', 'beta0_abs_error',
                                                                            'beta1_abs_error', 'largest_piece_share')), flush=True)


if __name__ == '__main__':
    main()
