#!/usr/bin/env python3
"""Learned edge re-scoring across overlapping patches (option 2, 30 Nov 2026, CPU): instances, features, links, labels.

The patch model is frozen. Every candidate edge of every patch of a volume (rows of predict_volume_grid_20261112, all
grid positions, score >= S_MIN) is an INSTANCE. A small graph network (scripts/refine_gnn_20261130.py) re-scores each
instance from its own evidence and from what the overlapping patches predicted around it; the unchanged stitcher then
runs on the new scores (scripts/refine_select_score_20261130.py). Here, one .npz per volume:
  base features   the instance's own evidence: edge logit and score, the two node scores (min, max), arc and chord
                  length (mm), straightness, traced flag, interior controls / 22, how many candidates with score >= 0.5
                  each end has in its patch (min, max), whether the pair is the best-scored pair of each end;
  pos features    where it sits in its patch (the 'positional information' switch): per axis distance of the two ends
                  and of the midpoint to the nearest patch face (/32), their minimum over axes, the share of the curve
                  inside the patch's core (the part the stitcher keeps), and whether each end lies on a face (<= 1.5 vx);
  links           AGREE: instances of different patches whose curves come within AGREE_MM (9 samples per curve; up to
                  K_AGREE strongest per instance; feature = share of close sample pairs); SHARE: instances of the same
                  patch that share an end node;
  label           1 if the curve runs along the GT tree between consecutive GT nodes: both ends within END_MM of the GT
                  (snapped to a GT junction when one is that close), >= 90% of its samples within ON_MM of the GT, no GT
                  junction strictly inside the GT path between the ends, and that path's length within 30% (+ 2 mm) of
                  the curve's arc length (no shortcut across a junction, no detour). GT = the 2 mm simplified volume
                  tree, as scored; tree paths by lowest common ancestor on the 0.5 mm GT sample graph.
usage: refine_features_20261130.py --rows-dir DIR --out DIR [--split train|val] [--subjects N] [--entry PARSE-simp2]
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_volume_20261112 as S  # noqa: E402
from diagnose_volume_breaks_20261130 import sample_graph  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

SIZE = 64
S_MIN = 0.1             # instances below this edge score are left out (scored 0 afterwards)
AGREE_MM, K_AGREE = 1.5, 16
SAMPLE_IDX = np.r_[0:64:8, 63]
END_MM, ON_MM = 2.0, 1.5
BASE_NAMES = ['logit', 'score', 'node_min', 'node_max', 'arc_mm', 'chord_mm', 'straight', 'traced', 'interior', 'deg_min', 'deg_max',
              'best_a', 'best_b']
POS_NAMES = [f'{p}_face_{ax}' for p in ('a', 'b', 'mid') for ax in 'xyz'] + ['a_face_min', 'b_face_min', 'mid_face_min', 'core_share', 'a_on_face',
                                                                              'b_on_face']
CTX = {}


def instances(rows, starts):
    """Flat arrays over every candidate pair with score >= S_MIN of every patch."""
    bounds = S.core_bounds(starts)
    out = {k: [] for k in ('row', 'pair', 'start', 'curve', 'score', 'na', 'nb', 'traced', 'interior', 'deg_a', 'deg_b', 'best_a', 'best_b',
                           'node_a', 'node_b', 'lo', 'hi')}
    for ri, r in enumerate(rows):
        if r['edge_scores'] is None or not len(r['pairs']):
            continue
        s = np.asarray(r['edge_scores'], float)
        pairs = np.asarray(r['pairs'], int)
        n = len(r['node_scores'])
        strong = s >= 0.5
        deg = np.bincount(pairs[strong].ravel(), minlength=n)
        best = np.full(n, -1.0)
        np.maximum.at(best, pairs[:, 0], s)
        np.maximum.at(best, pairs[:, 1], s)
        sel = np.flatnonzero(s >= S_MIN)
        if not len(sel):
            continue
        st = np.asarray(r['start'], float)
        lo = np.array([bounds[k][int(st[k])][0] for k in range(3)]) - st
        hi = np.array([bounds[k][int(st[k])][1] for k in range(3)]) - st
        a, b = pairs[sel, 0], pairs[sel, 1]
        out['row'].append(np.full(len(sel), ri))
        out['pair'].append(sel)
        out['start'].append(np.repeat(st[None], len(sel), 0))
        out['curve'].append(np.asarray(r['curves'], np.float32)[sel] * SIZE)
        out['score'].append(s[sel])
        ns = np.asarray(r['node_scores'], float)
        out['na'].append(ns[a])
        out['nb'].append(ns[b])
        out['traced'].append(np.asarray(r['traced'], float)[sel] if r.get('traced') is not None else np.zeros(len(sel)))
        out['interior'].append(np.asarray(r['interior'], float)[sel] if r.get('interior') is not None else np.zeros(len(sel)))
        out['deg_a'].append(deg[a])
        out['deg_b'].append(deg[b])
        out['best_a'].append((s[sel] >= best[a] - 1e-9).astype(float))
        out['best_b'].append((s[sel] >= best[b] - 1e-9).astype(float))
        out['node_a'].append(a)
        out['node_b'].append(b)
        out['lo'].append(np.repeat(lo[None], len(sel), 0))
        out['hi'].append(np.repeat(hi[None], len(sel), 0))
    return {k: np.concatenate(v) for k, v in out.items()}


def features(I, A):
    curve = I['curve'].astype(float)  # (n,64,3) patch voxels
    mm = (curve + I['start'][:, None]) @ A.T
    seg = np.linalg.norm(np.diff(mm, axis=1), axis=2)
    arc = seg.sum(1)
    chord = np.linalg.norm(mm[:, -1] - mm[:, 0], axis=1)
    s = np.clip(I['score'], 1e-6, 1 - 1e-6)
    base = np.stack([np.log(s / (1 - s)), s, np.minimum(I['na'], I['nb']), np.maximum(I['na'], I['nb']), arc, chord, chord / np.maximum(arc, 1e-6),
                     I['traced'], I['interior'] / 22, np.minimum(I['deg_a'], I['deg_b']), np.maximum(I['deg_a'], I['deg_b']), I['best_a'], I['best_b']], 1)
    face = lambda p: np.minimum(p + 0.5, SIZE - 0.5 - p) / 32  # noqa: E731
    fa, fb, fm = face(curve[:, 0]), face(curve[:, -1]), face(curve[:, 32])
    inside = np.all((curve >= I['lo'][:, None]) & (curve < I['hi'][:, None]), axis=2).mean(1)
    pos = np.concatenate([fa, fb, fm, np.stack([fa.min(1), fb.min(1), fm.min(1), inside, (fa.min(1) * 32 <= 1.5), (fb.min(1) * 32 <= 1.5)], 1)], 1)
    return base.astype(np.float32), pos.astype(np.float32), mm, arc


def links(I, mm):
    n = len(mm)
    pts = mm[:, SAMPLE_IDX].reshape(-1, 3)
    owner = np.repeat(np.arange(n), len(SAMPLE_IDX))
    pr = cKDTree(pts).query_pairs(AGREE_MM, output_type='ndarray')
    keep = I['row'][owner[pr[:, 0]]] != I['row'][owner[pr[:, 1]]]  # different patches only
    pr = pr[keep]
    # directional share: samples of instance x with a close sample of instance y, / samples per curve
    smp, oth = np.r_[pr[:, 0], pr[:, 1]], np.r_[owner[pr[:, 1]], owner[pr[:, 0]]]
    u = np.unique(smp.astype(np.int64) * n + oth)
    x, y = owner[u // n], u % n
    key, cnt = np.unique(x.astype(np.int64) * n + y, return_counts=True)
    frac = dict(zip(key.tolist(), (cnt / len(SAMPLE_IDX)).tolist()))
    pairs = {(min(int(k // n), int(k % n)), max(int(k // n), int(k % n))) for k in key.tolist()}
    a = np.asarray([p[0] for p in pairs], np.int64)
    b = np.asarray([p[1] for p in pairs], np.int64)
    w = np.asarray([(frac.get(int(p) * n + int(q), 0.0) + frac.get(int(q) * n + int(p), 0.0)) / 2 for p, q in zip(a, b)])
    # cap: the K_AGREE strongest links of each instance (a link survives if either end keeps it)
    src, dst, ww = np.r_[a, b], np.r_[b, a], np.r_[w, w]
    order = np.lexsort((-ww, src))
    src, dst, ww = src[order], dst[order], ww[order]
    first = np.r_[0, np.flatnonzero(np.diff(src)) + 1]
    rank = np.arange(len(src)) - np.repeat(first, np.diff(np.r_[first, len(src)]))
    ok = rank < K_AGREE
    agree = {(int(x), int(y)) if x < y else (int(y), int(x)): float(z) for x, y, z in zip(src[ok], dst[ok], ww[ok])}
    # shared end node within a patch
    share = set()
    key_a = I['row'].astype(np.int64) * 4096 + I['node_a']
    key_b = I['row'].astype(np.int64) * 4096 + I['node_b']
    keys = np.r_[key_a, key_b]
    idx = np.r_[np.arange(n), np.arange(n)]
    order = np.argsort(keys, kind='stable')
    keys, idx = keys[order], idx[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(keys)) + 1, len(keys)]
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        g = np.unique(idx[s0:s1])
        for x in range(len(g)):
            for y in range(x + 1, len(g)):
                share.add((int(g[x]), int(g[y])))
    e_agree = np.asarray(list(agree.keys()), int).reshape(-1, 2)
    w_agree = np.asarray(list(agree.values()), np.float32)
    e_share = np.asarray(sorted(share), int).reshape(-1, 2)
    edges = np.concatenate([e_agree, e_share])
    efeat = np.concatenate([np.stack([np.ones(len(e_agree)), np.zeros(len(e_agree)), w_agree], 1),
                            np.stack([np.zeros(len(e_share)), np.ones(len(e_share)), np.zeros(len(e_share))], 1)]).astype(np.float32)
    return edges, efeat


class GTTree:
    """Rooted spanning trees of the GT sample graph; path length and junction count between vertices via LCA."""

    def __init__(self, gn, ge):
        self.V, L = sample_graph(gn, ge)
        n = len(self.V)
        deg = np.bincount(np.asarray([(a, b) for a, b, _ in ge]).ravel(), minlength=len(gn)) if ge else np.zeros(len(gn), int)
        self.isj = np.zeros(n, np.int64)
        self.isj[:len(gn)] = deg >= 3
        w = np.linalg.norm(self.V[L[:, 0]] - self.V[L[:, 1]], axis=1)
        m = coo_matrix((w, (L[:, 0], L[:, 1])), shape=(n, n)).tocsr()
        m = m + m.T
        ncomp, self.comp = connected_components(m, directed=False)
        parent = np.full(n, -1)
        self.dist = np.zeros(n)
        self.jc = np.zeros(n, np.int64)
        self.level = np.zeros(n, np.int64)
        for c in range(ncomp):
            root = int(np.flatnonzero(self.comp == c)[0])
            order, pred = breadth_first_order(m, root, directed=False, return_predecessors=True)
            for v in order:
                p = pred[v]
                if p < 0:
                    parent[v], self.dist[v], self.jc[v], self.level[v] = v, 0.0, self.isj[v], 0
                else:
                    parent[v] = p
                    self.dist[v] = self.dist[p] + np.linalg.norm(self.V[v] - self.V[p])
                    self.jc[v] = self.jc[p] + self.isj[v]
                    self.level[v] = self.level[p] + 1
        k = max(1, int(np.ceil(np.log2(max(2, self.level.max() + 1)))))
        self.up = [parent]
        for _ in range(k):
            self.up.append(self.up[-1][self.up[-1]])
        self.tree = cKDTree(self.V)
        jv = np.flatnonzero(self.isj)
        self.jtree, self.jv = (cKDTree(self.V[jv]), jv) if len(jv) else (None, jv)

    def lca(self, a, b):
        a, b = a.copy(), b.copy()
        swap = self.level[a] < self.level[b]
        a[swap], b[swap] = b[swap], a[swap]
        diff = self.level[a] - self.level[b]
        for k in range(len(self.up)):
            bit = ((diff >> k) & 1).astype(bool)
            a[bit] = self.up[k][a[bit]]
        for k in reversed(range(len(self.up))):
            ua, ub = self.up[k][a], self.up[k][b]
            mv = ua != ub
            a[mv], b[mv] = ua[mv], ub[mv]
        same = a == b
        out = np.where(same, a, self.up[0][a])
        return out

    def snap(self, p):
        d, v = self.tree.query(p)
        if self.jtree is not None:
            dj, j = self.jtree.query(p)
            near = dj <= END_MM
            v = np.where(near, self.jv[j], v)
            d = np.where(near, dj, d)
        return d, v


def labels(mm, arc, gt):
    da, va = gt.snap(mm[:, 0])
    db, vb = gt.snap(mm[:, -1])
    on = np.isfinite(gt.tree.query(mm.reshape(-1, 3), distance_upper_bound=ON_MM)[0]).reshape(len(mm), -1).mean(1)
    same = gt.comp[va] == gt.comp[vb]
    lab = np.zeros(len(mm), np.int8)
    ok = (da <= END_MM) & (db <= END_MM) & same & (on >= 0.9)
    idx = np.flatnonzero(ok)
    if len(idx):
        a, b = va[idx], vb[idx]
        c = gt.lca(a, b)
        path = gt.dist[a] + gt.dist[b] - 2 * gt.dist[c]
        jn = gt.jc[a] + gt.jc[b] - 2 * gt.jc[c] + gt.isj[c] - gt.isj[a] - gt.isj[b]
        good = (jn <= 0) & (np.abs(path - arc[idx]) <= 0.3 * arc[idx] + 2.0) & (a != b)
        lab[idx[good]] = 1
    return lab, on


def one(patient):
    a, meta = CTX['a'], CTX['meta']
    rows_path = a.rows_dir / 'overlap' / f"{patient}-node{CTX['node_t']:g}.pkl"
    rows = pickle.loads(rows_path.read_bytes())
    A = np.asarray(meta[patient]['A'], float)
    I = instances(rows, meta[patient]['starts'])
    base, pos, mm, arc = features(I, A)
    edges, efeat = links(I, mm)
    g, A_gt, _ = S.volume_gt_dense(CTX['source_root'], patient)
    assert np.allclose(A, A_gt), patient
    simplify(g, 2.0)
    gn, ge = g.graph()
    lab, on = labels(mm, arc, GTTree(gn, ge))
    np.savez_compressed(a.out / f'{patient}.npz', base=base, pos=pos, label=lab, on=on.astype(np.float32), edges=edges, efeat=efeat,
                        row=I['row'], pair=I['pair'], score=I['score'].astype(np.float32), rows_path=str(rows_path))
    kept = I['score'] >= CTX['edge_t']
    msg = (f"{patient}: {len(base)} instances, {len(edges)} links ({int(efeat[:, 0].sum())} agree, {int(efeat[:, 1].sum())} share), "
           f"positives {lab.mean():.3f}; of the instances the baseline keeps (>= {CTX['edge_t']}), {lab[kept].mean() if kept.any() else 0:.3f} positive; "
           f"positives the baseline drops {int((lab.astype(bool) & ~kept).sum())}")
    print(msg, flush=True)
    return patient, dict(instances=int(len(base)), links=int(len(edges)), positives=int(lab.sum()), kept=int(kept.sum()),
                         kept_positive=int((lab.astype(bool) & kept).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--split', choices=('train', 'val'), default='val')
    ap.add_argument('--subjects', type=int, default=0)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    split = sorted({index[i]['patient_id'] for i in plan['train_ids' if a.split == 'train' else 'val_ids']})
    meta = S.load_meta(a.rows_dir / 'overlap')
    patients = [p for p in split if p in meta]
    patients = patients[:a.subjects] if a.subjects else patients
    if not patients:
        raise SystemExit(f'no {a.split} rows in {a.rows_dir}')
    th = meta[patients[0]]['decoding']['record_thresholds']
    a.out.mkdir(parents=True, exist_ok=True)
    CTX.update(a=a, meta=meta, source_root=source_root, node_t=th['node'], edge_t=th['edge'])
    print(f'{a.entry} {a.split}: {len(patients)} volumes {patients}, rows {a.rows_dir}, thresholds {th}', flush=True)
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(patients))) as pool:
        stats = dict(pool.map(one, patients))
    (a.out / 'features.json').write_text(json.dumps(dict(definition=__doc__, base=BASE_NAMES, pos=POS_NAMES, s_min=S_MIN, agree_mm=AGREE_MM,
                                                         k_agree=K_AGREE, rows_dir=str(a.rows_dir), split=a.split, thresholds=th, volumes=stats),
                                                    indent=1) + '\n')


if __name__ == '__main__':
    main()
