#!/usr/bin/env python3
"""Where do the missed GT nodes and edges go? (15 Dec 2026; docs/research/node_recall_step0_20261215.md). CPU, descriptive.

User question (15 Dec): are we missing small sub-2 mm nodes and the edges that the 2 mm cleaning prunes, unconnected
nodes that the cleaning prunes, or something else?

Every node of the 2 mm GT (G2) that is NOT matched in the official scored graph (stitch_select_20261202.graph_d1:
traced edges with P >= e, then the 2 mm cleaning with every predicted node protected) gets exactly one cause:
  M1a no peak >= t near it, but a sub-threshold peak (score in [0.02, t))      (D1 causes C1)
  M1b no peak >= t near it, heat but no peak / no heat                          (D1 causes C2, C3)
  M2  the only peak near it is matched to another GT node (shared peak)         (D1 cause C0)
  M3  a peak >= t is matched to it, but the node is not in the scored graph because it has no kept edge
      ("unconnected, pruned"); sub-causes: best traced edge P in [0.5, e) / < 0.5, only 16-NN pairs (dropped by the
      traced-only rule), no saved pair
  M4  a peak >= t is matched to it and has a kept edge, but the cleaning removed it: a kept edge < 2 mm merged it into
      its neighbour, or a < 2 mm two-node fragment was deleted ("sub-2 mm, pruned")
  M5  its peak survives in the scored graph but the final one-to-one matching pairs it differently
Every missed G2 edge: both ends matched in the scored graph but no predicted edge between them (edge-side), or an end
missing (by the cause of its missing end(s)).
Prediction side: what the cleaning removes (isolated nodes, merged nodes, fragments) and how many of the removed nodes
were correct (matched to a G2 node before cleaning).
Uses the D1 rows (d1d2_<ds>_<split>_rows.pkl: per G2 node class / radius / cause) and the reference decodes.
usage: node_miss_breakdown_20261215.py <ixi|parse> --split <val|train16|gate> [--workers 8]
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_recall_step0_20261215 as N  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

OUT = ROOT / 'experiments/node_recall_step0_20261215'
CTX = {}


def one(pid):
    c, rows = CTX['c'], CTX['rows'][pid]
    t, e = c['t'], c['e']
    M.CTX['source_root'] = c['src']
    gnodes, gedges = M.gt_of(pid)[0]
    gnodes = np.asarray(gnodes, float).reshape(-1, 3)
    nd = rows['nodes']
    assert len(nd['cls']) == len(gnodes), (pid, len(nd['cls']), len(gnodes))
    cls, thin, cause = np.asarray(nd['cls']), np.asarray(nd['thin'], bool), np.asarray(nd['cause'], dtype=object)
    doc = pickle.loads((c['ref'] / f'{pid}.pkl').read_bytes())['per_threshold'][t]
    pn = np.asarray(doc['nodes_mm'], float).reshape(-1, 3)
    pairs, sc, tr = np.asarray(doc['pairs']).reshape(-1, 2), np.asarray(doc['scores']), np.asarray(doc['traced']).astype(bool)
    kept = (sc >= e) & tr & (pairs[:, 0] != pairs[:, 1])
    deg_kept = np.bincount(pairs[kept].ravel(), minlength=len(pn))
    det = S.node_matching(pn, gnodes)  # pred -> gt, before cleaning
    det_inv = {g: p for p, g in det.items()}
    graph = M.graph_d1(c['ref'], pid, t, e, {}, traced_only=True)
    gpos = np.asarray(graph[0], float).reshape(-1, 3)
    survived = (cKDTree(gpos).query(pn)[0] < 1e-6) if len(gpos) and len(pn) else np.zeros(len(pn), bool)
    fin = S.node_matching(gpos, gnodes)
    fin_gt = set(fin.values())
    out_nodes = []
    for g in range(len(gnodes)):
        if g in fin_gt:
            m = 'found'
        elif cause[g] in ('C1a', 'C1b', 'C1c', 'C1d'):
            m = 'M1a'
        elif cause[g] in ('C2', 'C3'):
            m = 'M1b'
        elif cause[g] == 'C0' or g not in det_inv:
            m = 'M2'
        else:
            p = det_inv[g]
            if survived[p]:
                m = 'M5'
            elif deg_kept[p] == 0:
                k = np.flatnonzero((pairs == p).any(1))
                kt = k[tr[k]]
                if not len(k):
                    m = 'M3_no_pair'
                elif not len(kt):
                    m = 'M3_knn_only'
                elif sc[kt].max() >= 0.5:
                    m = 'M3_p_0.5_to_e'
                else:
                    m = 'M3_p_below_0.5'
            else:
                m = 'M4'
        out_nodes.append(m)
    # GT edges
    sc_ = S.score(graph, (gnodes, gedges))
    pool = Counter(tuple(sorted((fin[a], fin[b]))) for a, b, _ in graph[1] if a in fin and b in fin)
    edges = []
    for a, b, pl in gedges:
        L = float(np.linalg.norm(np.diff(np.asarray(pl, float), axis=0), axis=1).sum())
        key = tuple(sorted((a, b)))
        if pool[key] > 0:
            pool[key] -= 1
            edges.append(('found', L, None))
            continue
        ends = [out_nodes[a], out_nodes[b]]
        if ends == ['found', 'found']:
            edges.append(('edge_side', L, None))
        else:
            miss = [x for x in ends if x != 'found']
            edges.append(('endpoint_missing', L, '+'.join(sorted(x.split('_')[0] for x in miss)), cls[a] if out_nodes[a] != 'found' else cls[b]))
    assert sum(x[0] == 'found' for x in edges) == sc_['edge_tp'], (pid, sc_['edge_tp'])
    # prediction side: what the cleaning removed
    correct = np.zeros(len(pn), bool)
    correct[list(det.keys())] = True
    removed = ~survived
    pred = dict(nodes=len(pn), kept_edges=int(kept.sum()), graph_nodes=len(gpos), graph_edges=len(graph[1]),
                removed_isolated=int((removed & (deg_kept == 0)).sum()), removed_isolated_correct=int((removed & (deg_kept == 0) & correct).sum()),
                removed_with_edge=int((removed & (deg_kept > 0)).sum()), removed_with_edge_correct=int((removed & (deg_kept > 0) & correct).sum()))
    return pid, dict(nodes=out_nodes, cls=cls.tolist(), thin=thin.tolist(), edges=edges, pred=pred, gt_nodes=len(gnodes), gt_edges=len(gedges),
                     node_tp=sc_['node_tp'], edge_tp=sc_['edge_tp'])


def summarise(per):
    out = {}
    nodes = np.concatenate([np.asarray(x['nodes'], dtype=object) for x in per.values()])
    cls = np.concatenate([np.asarray(x['cls'], dtype=object) for x in per.values()])
    thin = np.concatenate([np.asarray(x['thin'], bool) for x in per.values()])
    out['check'] = dict(node_recall=float((nodes == 'found').mean()),
                        node_recall_from_scorer=sum(x['node_tp'] for x in per.values()) / sum(x['gt_nodes'] for x in per.values()))
    cats = sorted(set(nodes.tolist()))
    tab = {}
    for group, gm in (('all', np.ones_like(thin)), ('thin', thin), ('thick', ~thin)):
        for k in ('terminal', 'junction', 'border', 'any'):
            m = gm & ((cls == k) if k != 'any' else np.ones_like(thin))
            if not m.sum():
                continue
            miss = m & (nodes != 'found')
            tab[f'{group}/{k}'] = dict(n=int(m.sum()), recall=float((nodes[m] == 'found').mean()), missed=int(miss.sum()),
                                      **{c: int((miss & (nodes == c)).sum()) for c in cats if c != 'found'})
    out['node_misses'] = tab
    E = [x for v in per.values() for x in v['edges']]
    n = len(E)
    found = [x for x in E if x[0] == 'found']
    es = [x for x in E if x[0] == 'edge_side']
    em = [x for x in E if x[0] == 'endpoint_missing']
    q = lambda xs: [float(v) for v in np.percentile([x[1] for x in xs], [25, 50, 75])] if xs else None  # noqa: E731
    out['edge_misses'] = dict(gt_edges=n, found=len(found), edge_recall=len(found) / max(1, n),
                              edge_side=len(es), endpoint_missing=len(em),
                              endpoint_missing_by_cause=dict(Counter(x[2] for x in em)),
                              endpoint_missing_by_missing_end_class=dict(Counter(str(x[3]) for x in em)),
                              arc_mm_quartiles=dict(found=q(found), edge_side=q(es), endpoint_missing=q(em)))
    P = Counter()
    for v in per.values():
        P.update(v['pred'])
    out['cleaning_on_predictions'] = dict(P)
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
    per = {}
    with Pool(a.workers) as pool:
        for pid, r in pool.imap_unordered(one, sorted(CTX['rows'])[:a.limit or None]):
            per[pid] = r
            print(pid, 'done', flush=True)
    s = summarise(per)
    s['config'] = dict(ds=a.ds, split=a.split, t=c['t'], e=c['e'])
    (OUT / f'miss_breakdown_{a.ds}_{a.split}{"_limit" if a.limit else ""}.json').write_text(json.dumps(s, indent=1, default=float) + '\n')
    print(json.dumps(s, indent=1, default=float))


if __name__ == '__main__':
    main()
