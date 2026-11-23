#!/usr/bin/env python3
"""Which false edges could a global selection step remove? (17 Nov 2026, CPU, saved validation rows, descriptive)

Question: our stage 2 keeps every candidate with P(edge) >= tau independently. Trace-and-classify methods
(Türetken, Mosinska) add a global selection step on top of the path classifier. Before building one (arm A3), measure
how many of our false edges are of the kind such a step can remove.

Every accepted edge of the run (own train-monitor thresholds, adopted decoding) is measured on the interior of its
predicted curve (samples more than 2 mm from both end nodes; the middle sample for shorter edges):
  covered    share of interior samples within 1.5 mm of ANOTHER accepted edge's curve (a redundant route: the
             vessel is already drawn, so the edge can be dropped without losing any drawn centreline);
  on_vessel  share of interior samples within 1.5 mm of the GT centreline;
  in_cycle   the edge is not a bridge of the accepted graph;
  endpoints  MM / MU / UU = both / one / no end nodes matched to a GT node (2 mm, one-to-one, as in evaluate).
False edges are classed, in this order: redundant (covered >= 0.8) / on-vessel (on_vessel >= 0.8) / off-vessel.
For MM false edges, the GT hop distance between the two matched GT nodes is also counted.

Then the simplest global rule is simulated: accepted edges are visited by increasing score and an edge is dropped
when the edges still kept cover >= theta of its interior. theta = 0.8 is fixed in advance (not chosen on validation);
0.6 and 0.9 are reported as sensitivity only. Each variant is compared with the unchanged decoding, subject-paired
(protocol_report_20261106.paired: 2000 subject resamples), on node / edge / Branch / Curve F1 and |beta0|, |beta1| error.

usage: selection_diagnosis_20261117.py <plan entry> <run> [--rows final-v2-nms5-flipavg-edges] [--limit N] [--workers 8]
Writes experiments/selection_diagnosis_20261117/<entry>-<run>[-smoke].json
"""
import argparse
import json
import os
import pickle
import sys
from collections import Counter, deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from compare_dense_anchored_20261030 import KEYS, counts  # noqa: E402
from diagnose_branch_relations import match_nodes  # noqa: E402
from ixi_query_diagnostics import edge_accounting  # noqa: E402
from metrics.common_vessel_metrics import evaluate_common_vessels  # noqa: E402
from node_miss_diagnosis_20261110 import dense_path  # noqa: E402
from protocol_report_20261106 import paired  # noqa: E402

RUNS = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030'
END_MM, NEAR_MM, CLASS_AT = 2.0, 1.5, 0.8
THETAS = (0.8, 0.6, 0.9)  # 0.8 fixed in advance; the others are sensitivity only
CTX = {}


def accepted(r, node_t, edge_t):
    """Same selection as dense_graph_20261030.evaluate / compare_dense_anchored.dense_patch."""
    with np.load(r['cache']) as z:
        gn, ge, M = z['nodes'], z['edges'].reshape(-1, 2), z['metric']
        ins = z['inserted'] if 'inserted' in z.files else None
        P, off = z['full_paths'], z['path_offsets']
    keep = np.nonzero(r['node_scores'] >= node_t)[0]
    remap = {int(k): i for i, k in enumerate(keep)}
    nodes = r['nodes'][keep]
    pairs = r['pairs'] if r['edge_scores'] is not None else np.zeros((0, 2), int)
    valid = np.isin(pairs, keep).all(1) if len(pairs) else np.zeros(0, bool)
    sub = pairs[valid]
    scores = r['edge_scores'][valid] if len(sub) else np.zeros(0)
    local = np.array([[remap[a], remap[b]] for a, b in sub], int).reshape(-1, 2)
    mapping = match_nodes(nodes @ M.T, gn @ M.T, 2.0)
    row, chosen, labels, types, _ = edge_accounting(np.arange(len(nodes)), local, scores, scores >= edge_t, mapping, ge, len(gn), ins)
    sel = np.nonzero(valid)[0][chosen]
    return dict(M=M, gn=gn, ge=ge, P=P, off=off, nodes=nodes, mapping=mapping, row=row, sel=sel, edges=local[chosen],
                labels=labels[chosen], types=types[chosen], scores=scores[chosen])


def curve_mm(r, A, s, e):
    poly = np.concatenate([A['nodes'][e[0]][None], r['curves'][s][1:-1], A['nodes'][e[1]][None]]) @ A['M'].T
    d = dense_path(poly, 0.25)
    ends = A['nodes'][list(e)] @ A['M'].T
    far = (np.linalg.norm(d - ends[0], axis=1) > END_MM) & (np.linalg.norm(d - ends[1], axis=1) > END_MM)
    inner = d[far] if far.any() else d[len(d) // 2][None]
    arc = float(np.linalg.norm(np.diff(d, axis=0), axis=1).sum())
    return d, inner, arc


def coverage(inner, others):
    if not others:
        return 0.0
    return float((cKDTree(np.concatenate(others)).query(inner)[0] <= NEAR_MM).mean())


def connected_without(edges, k, a, b):
    adj = {}
    for q, (u, v) in enumerate(edges):
        if q != k:
            adj.setdefault(int(u), []).append(int(v)), adj.setdefault(int(v), []).append(int(u))
    seen, queue = {a}, deque([a])
    while queue:
        x = queue.popleft()
        if x == b:
            return True
        for y in adj.get(x, ()):
            if y not in seen:
                seen.add(y), queue.append(y)
    return False


def gt_hops(ge, a, b, cap=6):
    adj = {}
    for u, v in ge:
        adj.setdefault(int(u), []).append(int(v)), adj.setdefault(int(v), []).append(int(u))
    dist, queue = {a: 0}, deque([a])
    while queue:
        x = queue.popleft()
        if x == b:
            return dist[x]
        if dist[x] >= cap:
            continue
        for y in adj.get(x, ()):
            if y not in dist:
                dist[y] = dist[x] + 1
                queue.append(y)
    return None  # farther than cap, or not connected in the patch GT


def vector(r, node_t, edge_t):
    """Per-patch counts (KEYS) + |beta0|, |beta1| errors, as in protocol_report_20261106."""
    A = accepted(r, node_t, edge_t)
    pred = dict(nodes=A['nodes'], edges=A['edges'])
    if r['curves'] is not None and len(A['edges']):
        pred['edge_polylines'] = [np.concatenate([A['nodes'][e[0]][None], r['curves'][s][1:-1], A['nodes'][e[1]][None]])
                                  for s, e in zip(A['sel'], A['edges'])]
    c = counts(r, A['row'], evaluate_common_vessels(pred, r['cache']))
    return [c[k] for k in KEYS] + [A['row']['beta0_error'], A['row']['beta1_error']]


def prune(r, A, curves, theta):
    """Greedy: lowest score first, drop when the still-kept edges cover >= theta of the interior."""
    kept = set(range(len(A['sel'])))
    dropped = []
    for k in np.argsort(A['scores'], kind='stable'):
        others = [curves[q][0] for q in kept if q != k]
        if coverage(curves[k][1], others) >= theta:
            kept.discard(int(k))
            dropped.append(int(k))
    new = dict(r)
    if dropped:
        es = r['edge_scores'].copy()
        es[A['sel'][dropped]] = 0.0
        new['edge_scores'] = es
    return new, dropped


def patch(i):
    r, (node_t, edge_t) = CTX['rows'][i], CTX['t']
    A = accepted(r, node_t, edge_t)
    curves = [curve_mm(r, A, s, e) for s, e in zip(A['sel'], A['edges'])]
    gt = [dense_path(A['P'][A['off'][g]:A['off'][g + 1]] @ A['M'].T, 0.25) for g in range(len(A['off']) - 1)]
    gtree = cKDTree(np.concatenate(gt)) if gt else None
    inv = A['mapping']
    recs = []
    for k, (e, lab, typ, sc) in enumerate(zip(A['edges'], A['labels'], A['types'], A['scores'])):
        d, inner, arc = curves[k]
        rec = dict(tp=bool(lab), type=str(typ), score=float(sc), arc=arc,
                   covered=coverage(inner, [curves[q][0] for q in range(len(curves)) if q != k]),
                   on_vessel=float((gtree.query(inner)[0] <= NEAR_MM).mean()) if gtree is not None else 0.0,
                   in_cycle=connected_without(A['edges'], k, int(e[0]), int(e[1])))
        if not lab and typ == 'MM':
            rec['gt_hops'] = gt_hops(A['ge'], inv[int(e[0])], inv[int(e[1])])
        recs.append(rec)
    base = vector(r, node_t, edge_t)
    out = dict(edges=recs, base=base, variants={})
    for th in THETAS:
        new, dropped = prune(r, A, curves, th)
        out['variants'][str(th)] = dict(vector=vector(new, node_t, edge_t) if dropped else base,
                                        dropped_tp=int(sum(A['labels'][dropped])), dropped_fp=int(len(dropped) - sum(A['labels'][dropped])))
    return out


def fp_class(e):
    return 'redundant' if e['covered'] >= CLASS_AT else ('on-vessel' if e['on_vessel'] >= CLASS_AT else 'off-vessel')


def summarise(res, ids):
    edges = [e for x in res for e in x['edges']]
    n = len(res)
    tp = [e for e in edges if e['tp']]
    fp = [e for e in edges if not e['tp']]
    share = lambda xs, f: float(np.mean([f(e) for e in xs])) if xs else None  # noqa: E731
    out = dict(patches=n, tp_per_patch=len(tp) / n, fp_per_patch=len(fp) / n,
               fp_by_class={}, fp_by_endpoints_and_class={}, mm_fp_gt_hops={},
               tp=dict(covered_ge_08=share(tp, lambda e: e['covered'] >= CLASS_AT), in_cycle=share(tp, lambda e: e['in_cycle']),
                       on_vessel_ge_08=share(tp, lambda e: e['on_vessel'] >= CLASS_AT), median_score=float(np.median([e['score'] for e in tp])) if tp else None),
               fp=dict(in_cycle=share(fp, lambda e: e['in_cycle']), median_score=float(np.median([e['score'] for e in fp])) if fp else None))
    for c in ('redundant', 'on-vessel', 'off-vessel'):
        out['fp_by_class'][c] = dict(share=share(fp, lambda e: fp_class(e) == c), per_patch=sum(fp_class(e) == c for e in fp) / n)
    for t in ('MM', 'MU', 'UU'):
        sub = [e for e in fp if e['type'] == t]
        out['fp_by_endpoints_and_class'][t] = dict(share_of_fp=len(sub) / max(1, len(fp)),
                                                   **{c: share(sub, lambda e: fp_class(e) == c) for c in ('redundant', 'on-vessel', 'off-vessel')})
    hops = Counter('far or disconnected' if e['gt_hops'] is None else str(min(e['gt_hops'], 4)) + ('+' if e['gt_hops'] >= 4 else '')
                   for e in fp if 'gt_hops' in e)
    tot = sum(hops.values())
    out['mm_fp_gt_hops'] = {k: v / tot for k, v in sorted(hops.items())} if tot else {}
    base = np.array([x['base'] for x in res], float)
    out['pruning'] = {}
    for th in THETAS:
        v = np.array([x['variants'][str(th)]['vector'] for x in res], float)
        cmp = paired(v, base, ids)
        out['pruning'][str(th)] = dict(dropped_tp_per_patch=sum(x['variants'][str(th)]['dropped_tp'] for x in res) / n,
                                       dropped_fp_per_patch=sum(x['variants'][str(th)]['dropped_fp'] for x in res) / n,
                                       base=cmp['b'], variant=cmp['a'], difference=cmp['difference'])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('entry')
    p.add_argument('run')
    p.add_argument('--rows', default='final-v2-nms5-flipavg-edges')
    p.add_argument('--limit', type=int)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    d = RUNS / a.entry / a.run
    final = json.loads((d / f'{a.rows}.json').read_text())
    t = final['thresholds']['node'], final['thresholds']['edge']
    rows = pickle.loads((d / f'{a.rows}-validation-rows.pkl').read_bytes())
    if a.limit:
        rows = rows[:a.limit]
    CTX.update(rows=rows, t=t)
    with Pool(a.workers) as pool:
        res = pool.map(patch, range(len(rows)), chunksize=4)
    ids = [r['sample_id'] for r in rows]
    out = dict(entry=a.entry, run=a.run, rows=a.rows, thresholds=dict(node=t[0], edge=t[1]), reported_validation=final.get('validation'),
               **summarise(res, ids))
    b = out['pruning']['0.8']['base']
    print(f"{a.entry}: patches {out['patches']}, TP/FP per patch {out['tp_per_patch']:.2f}/{out['fp_per_patch']:.2f}; "
          f"recomputed edge F1 {b['edge_f1']:.4f} (reported {(final.get('validation') or {}).get('edge_f1')})", flush=True)
    print('FP classes', json.dumps(out['fp_by_class']), flush=True)
    print('FP by endpoints', json.dumps(out['fp_by_endpoints_and_class']), flush=True)
    print('MM FP GT hops', json.dumps(out['mm_fp_gt_hops']), '| TP', json.dumps(out['tp']), '| FP', json.dumps(out['fp']), flush=True)
    for th, x in out['pruning'].items():
        print(f"prune theta {th}: dropped TP/FP per patch {x['dropped_tp_per_patch']:.3f}/{x['dropped_fp_per_patch']:.3f}; " +
              ' '.join(f"{k} {v['point']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in x['difference'].items()), flush=True)
    dst = ROOT / 'experiments/selection_diagnosis_20261117'
    dst.mkdir(parents=True, exist_ok=True)
    (dst / f"{a.entry}-{a.run}{'-smoke' if a.limit else ''}.json").write_text(json.dumps(out, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
