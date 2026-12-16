#!/usr/bin/env python3
"""Candidate ceiling and separation check (16 Dec 2026; docs/research/node_recall_step0_20261215.md, section
"Candidate ceiling and separation"). CPU, descriptive; frozen model, validation split, single seed.

User question (16 Dec): would a hysteresis-like scheme or a second "final" head on top of low-threshold candidates
recover the missed thin ends? Two measurements, no training of the model:

Ceilings (per node threshold t in {operating point, lowest saved threshold}; candidates = the saved reference decode):
  actual       the official scored graph (traced edges with P >= e, 2 mm cleaning, every node protected).
  node_oracle  perfect keep / drop decision per candidate node, current edge head: candidates not matched to a G2 node
               (one-to-one, 2 mm) are dropped when they end up with <= 1 kept edge (iterated), and demoted to plain
               vertices otherwise (so a false mid-vessel peak is contracted into the edge through it); then the same
               cleaning and the official score. The ceiling of a node rescorer alone.
  full_oracle  perfect node and edge decisions among the traced candidate edges (saved down to P = 0.05): a G2 edge is
               reachable if both its nodes have a matched candidate joined by a path of traced edges whose inner nodes
               are false candidates within 2 mm of that G2 edge (<= 4 hops). Precision 1 by construction, so only
               recall is reported. The ceiling of any rescorer of these candidates.
Separation (candidates >= the lowest saved threshold): labels true thin terminal / other true / false (2 mm one-to-one
matching to G2); features heat score, kept degree (P >= e), degree at P >= 0.5, best incident P, centreline map exits on
spheres of 2.5 and 4 mm (connected clusters of map >= 0.5 over 400 directions; 1 = end-like, 2 = pass-through), map
on-fraction there, map at the peak. AUC per feature and for a small classifier (histogram gradient boosting, folds by
volume) trained on true vs false; equal-count comparison: keep as many candidates as heat >= t keeps, by the classifier
score instead, and count true thin terminals and true nodes kept.
Inputs: reference decodes and heat / centreline dumps of node_recall_step0_20261215.py (config() there), the D1 rows
(d1d2_<ds>_<split>_rows.pkl) for the G2 node classes. Check: actual at t reproduces the D1 graph scores.
usage: candidate_ceiling_20261216.py <ixi|parse> --split <val|train16|gate> [--workers 8] [--limit N]
"""
import argparse
import json
import pickle
import sys
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_recall_step0_20261215 as N  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

OUT = ROOT / 'experiments/node_recall_step0_20261215'
SHELLS = (2.5, 4.0)
NDIR, MAX_HOPS, NEAR_MM = 400, 4, 2.0
CTX = {}


def fib_sphere(n):
    k = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


DIRS = fib_sphere(NDIR)
DIR_PAIRS = np.asarray(sorted(cKDTree(DIRS).query_pairs(2.2 * np.sqrt(4 * np.pi / NDIR))))


def shell_exits(cmap, A_inv, p, R):
    """(number of connected map >= 0.5 clusters with >= 2 directions, on-fraction) on the sphere of radius R mm."""
    v = np.rint((p + R * DIRS) @ A_inv.T).astype(int)
    ok = np.all((v >= 0) & (v < np.asarray(cmap.shape)), 1)
    on = np.zeros(NDIR, bool)
    on[ok] = cmap[v[ok, 0], v[ok, 1], v[ok, 2]] >= 128
    parent = np.arange(NDIR)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in DIR_PAIRS[on[DIR_PAIRS[:, 0]] & on[DIR_PAIRS[:, 1]]]:
        parent[root(a)] = root(b)
    roots = np.asarray([root(i) for i in np.flatnonzero(on)], int)
    n = int((np.bincount(roots, minlength=NDIR) >= 2).sum()) if len(roots) else 0
    return n, float(on.mean())


def build(pn, pairs, curves, use_edge, use_node, protect):
    g = S.Volume()
    ids = {i: g.add(pn[i], boundary=bool(protect[i])) for i in np.flatnonzero(use_node)}
    for k in np.flatnonzero(use_edge):
        i, j = pairs[k]
        g.chain(ids[i], [np.asarray(q, float) for q in curves[k][1:-1]], ids[j])
    simplify(g, SS.SCALE)
    return g.graph()


def node_hits(graph, gn):
    gp = np.asarray(graph[0], float).reshape(-1, 3)
    return set(S.node_matching(gp, gn).values()) if len(gp) else set()


def one(pid):
    c = CTX['c']
    t_op, t_lo, e = c['t'], c['t_lo'], c['e']
    M.CTX['source_root'] = c['src']
    gt2 = M.gt_of(pid)[0]
    gn, ge = np.asarray(gt2[0], float).reshape(-1, 3), gt2[1]
    nd = CTX['rows'][pid]['nodes']
    cls, thin = np.asarray(nd['cls'], dtype=object), np.asarray(nd['thin'], bool)
    assert len(cls) == len(gn), (pid, len(cls), len(gn))
    tt = thin & (cls == 'terminal')
    doc = pickle.loads((c['ref'] / f'{pid}.pkl').read_bytes())
    gtrees = [cKDTree(S.densify(np.asarray(pl, float), 0.5)) for _, _, pl in ge]
    res = dict(n_gt_edges=len(ge), n_tt=int(tt.sum()), n_gt=len(gn))
    for name, t in (('op', t_op), ('lo', t_lo)):
        r = doc['per_threshold'][t]
        pn = np.asarray(r['nodes_mm'], float).reshape(-1, 3)
        pairs = np.asarray(r['pairs'], int).reshape(-1, 2)
        sc, tr, curves = np.asarray(r['scores'], float), np.asarray(r['traced']).astype(bool), r['curves_mm']
        valid = tr & (pairs[:, 0] != pairs[:, 1])
        m = S.node_matching(pn, gn)
        true = np.zeros(len(pn), bool)
        true[list(m.keys())] = True
        allp = np.ones(len(pn), bool)
        # actual
        g_act = build(pn, pairs, curves, valid & (sc >= e), allp, allp)
        # node oracle
        keep = valid & (sc >= e)
        alive = allp.copy()
        while True:
            und = {tuple(sorted(p)) for p in pairs[keep]}
            deg = np.bincount(np.asarray(list(und), int).ravel(), minlength=len(pn)) if und else np.zeros(len(pn), int)
            drop = alive & ~true & (deg <= 1)
            if not drop.any():
                break
            alive &= ~drop
            keep &= alive[pairs[:, 0]] & alive[pairs[:, 1]]
        g_no = build(pn, pairs, curves, keep, alive, true)
        # full oracle (reachability among traced candidates)
        inv = {gi: p for p, gi in m.items()}
        adj = [[] for _ in pn]
        for i, j in pairs[valid]:
            adj[i].append(j)
            adj[j].append(i)
        reach = np.zeros(len(ge), bool)
        for k, (a, b, _) in enumerate(ge):
            if a not in inv or b not in inv or inv[a] == inv[b]:
                continue
            pa, pb = inv[a], inv[b]
            seen, dq = {pa}, deque([(pa, 0)])
            while dq and not reach[k]:
                u, h = dq.popleft()
                for w in adj[u]:
                    if w == pb:
                        reach[k] = True
                        break
                    if w in seen or h + 1 >= MAX_HOPS or true[w]:
                        continue
                    seen.add(w)
                    if gtrees[k].query(pn[w])[0] <= NEAR_MM:
                        dq.append((w, h + 1))
        covered = np.zeros(len(gn), bool)
        for k in np.flatnonzero(reach):
            covered[ge[k][0]] = covered[ge[k][1]] = True
        det = np.zeros(len(gn), bool)
        det[list(m.values())] = True
        h_act, h_no = node_hits(g_act, gn), node_hits(g_no, gn)
        res[name] = dict(
            t=t, candidates=len(pn), true_candidates=int(true.sum()),
            actual=S.score(g_act, gt2), node_oracle=S.score(g_no, gt2),
            tt_actual=int(sum(tt[g] for g in h_act)), tt_node_oracle=int(sum(tt[g] for g in h_no)),
            tt_detected=int((tt & det).sum()), tt_full_oracle=int((tt & covered).sum()),
            gt_full_oracle=int(covered.sum()), edges_full_oracle=int(reach.sum()))
    # separation features on candidates >= t_lo
    r = doc['per_threshold'][t_lo]
    pn = np.asarray(r['nodes_mm'], float).reshape(-1, 3)
    pairs = np.asarray(r['pairs'], int).reshape(-1, 2)
    sc, tr = np.asarray(r['scores'], float), np.asarray(r['traced']).astype(bool)
    valid = tr & (pairs[:, 0] != pairs[:, 1])
    hs = np.asarray(r['node_scores'], float)
    m = S.node_matching(pn, gn)
    lab = np.zeros(len(pn), int)  # 0 false, 1 other true, 2 true thin terminal
    for p, gi in m.items():
        lab[p] = 2 if tt[gi] else 1
    best = {}
    for k in np.flatnonzero(valid):
        for i in pairs[k]:
            best.setdefault(int(i), {})
            j = int(pairs[k][1] if pairs[k][0] == i else pairs[k][0])
            best[int(i)][j] = max(best[int(i)].get(j, 0.0), sc[k])
    with np.load(c['heat'] / f'{pid}-heat.npz') as z:
        A = z['A']
    with np.load(c['heat'] / f'{pid}-centreline.npz') as z:
        cmap = z['prob_u8']
    A_inv = np.linalg.inv(A)
    feats = []
    for i, p in enumerate(pn):
        nb = best.get(i, {})
        ps = np.asarray(list(nb.values())) if nb else np.zeros(0)
        row = [hs[i], float((ps >= e).sum()), float((ps >= 0.5).sum()), float(ps.max()) if len(ps) else 0.0]
        for R in SHELLS:
            row += list(shell_exits(cmap, A_inv, p, R))
        v = np.clip(np.rint(p @ A_inv.T).astype(int), 0, np.asarray(cmap.shape) - 1)
        row.append(float(cmap[v[0], v[1], v[2]]) / 255)
        feats.append(row)
    res['sep'] = dict(X=np.asarray(feats, np.float32), y=lab)
    return pid, res


FEATS = ['heat', 'deg_e', 'deg_05', 'max_p', 'exits_2.5', 'on_2.5', 'exits_4', 'on_4', 'map_at']


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted half."""
    if not len(pos) or not len(neg):
        return None
    s = np.r_[pos, neg]
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        k = s == v
        ranks[k] = ranks[k].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def summarise(c, per):
    pids = sorted(per)
    out = dict(config=dict(ds=c['ds'], split=c['split'], t=c['t'], t_lo=c['t_lo'], e=c['e'], thin=c['thin'], volumes=len(pids)))
    n_tt = sum(per[p]['n_tt'] for p in pids)
    n_ge = sum(per[p]['n_gt_edges'] for p in pids)
    n_gt = sum(per[p]['n_gt'] for p in pids)
    for name in ('op', 'lo'):
        rows = [per[p][name] for p in pids]
        act, no = S.pooled([x['actual'] for x in rows]), S.pooled([x['node_oracle'] for x in rows])
        keys = ('node_precision', 'node_recall', 'node_f1', 'edge_precision', 'edge_recall', 'edge_f1')
        out[name] = dict(
            t=rows[0]['t'], candidates_per_volume=sum(x['candidates'] for x in rows) / len(rows),
            candidate_precision=sum(x['true_candidates'] for x in rows) / max(1, sum(x['candidates'] for x in rows)),
            actual={k: act[k] for k in keys} | dict(beta0_abs_error=act['beta0_abs_error'], beta1_abs_error=act['beta1_abs_error'],
                                                    thin_terminal_recall=sum(x['tt_actual'] for x in rows) / max(1, n_tt)),
            node_oracle={k: no[k] for k in keys} | dict(beta0_abs_error=no['beta0_abs_error'], beta1_abs_error=no['beta1_abs_error'],
                                                        thin_terminal_recall=sum(x['tt_node_oracle'] for x in rows) / max(1, n_tt)),
            full_oracle=dict(edge_recall=sum(x['edges_full_oracle'] for x in rows) / max(1, n_ge),
                             node_recall=sum(x['gt_full_oracle'] for x in rows) / max(1, n_gt),
                             thin_terminal_recall=sum(x['tt_full_oracle'] for x in rows) / max(1, n_tt)),
            thin_terminal_detected=sum(x['tt_detected'] for x in rows) / max(1, n_tt))
    out['n_thin_terminals'], out['n_gt_edges'], out['n_gt_nodes'] = n_tt, n_ge, n_gt
    # separation
    X = np.concatenate([per[p]['sep']['X'] for p in pids])
    y = np.concatenate([per[p]['sep']['y'] for p in pids])
    grp = np.concatenate([np.full(len(per[p]['sep']['y']), i) for i, p in enumerate(pids)])
    feat_auc = {}
    for j, f in enumerate(FEATS):
        x = X[:, j]
        feat_auc[f] = dict(tt_vs_false=auc(x[y == 2], x[y == 0]), true_vs_false=auc(x[y > 0], x[y == 0]))
    endlike = [(X[:, FEATS.index(f'exits_{R:g}')] == 1).astype(float) for R in SHELLS]
    for R, x in zip(SHELLS, endlike):
        feat_auc[f'one_exit_{R:g}'] = dict(tt_vs_false=auc(x[y == 2], x[y == 0]), true_vs_false=auc(x[y > 0], x[y == 0]),
                                          share_tt=float(x[y == 2].mean()) if (y == 2).any() else None, share_false=float(x[y == 0].mean()),
                                          share_other_true=float(x[y == 1].mean()) if (y == 1).any() else None)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    folds = min(5, len(pids))
    score = {}
    for tag, cols in (('heat_only', [0]), ('context_only', list(range(1, len(FEATS)))), ('all', list(range(len(FEATS))))):
        pr = np.zeros(len(y))
        for tr_, te_ in GroupKFold(folds).split(X, y, grp):
            clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=261216)
            clf.fit(X[tr_][:, cols], (y[tr_] > 0).astype(int))
            pr[te_] = clf.predict_proba(X[te_][:, cols])[:, 1]
        score[tag] = pr
    heat = X[:, 0]
    n_keep = int((heat >= c['t']).sum())
    eq = {}
    for tag, s in [('heat', heat)] + list(score.items()):
        kept = np.zeros(len(y), bool)
        kept[np.argsort(-s, kind='mergesort')[:n_keep]] = True
        eq[tag] = dict(auc_tt_vs_false=auc(s[y == 2], s[y == 0]), auc_true_vs_false=auc(s[y > 0], s[y == 0]),
                       kept=int(kept.sum()), precision=float((y[kept] > 0).mean()), true_kept=int((y[kept] > 0).sum()),
                       thin_terminals_kept=int((y[kept] == 2).sum()))
    out['separation'] = dict(candidates=len(y), false=int((y == 0).sum()), other_true=int((y == 1).sum()), thin_terminal=int((y == 2).sum()),
                             feature_auc=feat_auc, classifier=eq, equal_count=n_keep, folds=folds,
                             note='classifier = rescorer proxy: candidate features only, no image, folds by volume')
    # check against D1
    d1 = json.loads((OUT / f'd1d2_{c["ds"]}_{c["split"]}.json').read_text())
    out['check'] = dict(d1_graph_scores=d1['graph_scores'], ours=out['op']['actual'],
                        d1_thin_terminal_strict_graph=d1['d1_recall'].get('thin/terminal', {}).get('strict_graph'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ds', choices=('ixi', 'parse'))
    ap.add_argument('--split', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    c = N.config(a.ds, a.split)
    CTX['c'] = c
    CTX['rows'] = pickle.loads((OUT / f'd1d2_{a.ds}_{a.split}_rows.pkl').read_bytes())
    pids = sorted(CTX['rows'])
    if a.limit:
        pids = pids[:a.limit]
    first = pickle.loads((c['ref'] / f'{pids[0]}.pkl').read_bytes())['per_threshold']
    c['t_lo'] = min(first)
    print(f'{a.ds} {a.split}: {len(pids)} volumes, t {c["t"]} (low {c["t_lo"]}) e {c["e"]}', flush=True)
    t0 = time.time()
    per = {}
    with Pool(a.workers) as pool:
        for pid, res in pool.imap_unordered(one, pids):
            per[pid] = res
            print(f'{pid} done ({time.time() - t0:.0f} s)', flush=True)
    out = summarise(c, per)
    suffix = f'_limit{a.limit}' if a.limit else ''
    (OUT / f'candidate_ceiling_{a.ds}_{a.split}{suffix}.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
