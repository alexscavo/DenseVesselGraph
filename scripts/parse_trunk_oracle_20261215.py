#!/usr/bin/env python3
"""What is the PARSE trunk worth? (15 Dec 2026; user: "is it worth? For just 1 dataset?" -> "do that"). CPU, oracle.

Our PARSE model (traced_unet_wide_t2_sig_r1210, bidirectional fuse-and-decode, bidir_eval_20261212/parse_sig) at its
operating point 0.20 / 0.50, on the 15 gate volumes (held-out training patients; the protocol's scoring set) and the
8 validation volumes. Variants per volume:
  pred      the scored graph as today (stitch_select_20261202.graph_d1, traced only, 2 mm cleaning);
  +gt>=8    pred plus every 2 mm-GT edge whose median radius is >= 8 mm (the pulmonary trunk / main pulmonary arteries);
  +gt>=5    the same for >= 5 mm (+ lobar arteries).
An added GT edge attaches to a predicted node lying within max(2 mm, r) of its GT end node (r = GT radius there), else
to a new node; it is skipped when a predicted edge already joins the same two nodes. This is the best case of
recovering the thick vessels with everything else unchanged: it tells how much the trunk can change the reported
metrics, not how a model would do it.
Metrics: stitch_select_20261202.evaluate (node / edge F1, centreline P / R, beta0 / beta1, pieces, largest-piece share of
on-tree length, APLS 3D) + the share of GT tree length in edges >= 5 / >= 8 mm.
usage: parse_trunk_oracle_20261215.py [--workers 23]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import t2pilot_gate_20261210 as T2P  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
DEC = SCRATCH / 'experiments/gnbm/bidir_eval_20261212/parse_sig'
OUT = ROOT / 'experiments/parse_trunk_oracle_20261215'
T, E = 0.20, 0.50
LIMITS = (8.0, 5.0)


def add_gt(pred, gt, er, nr, limit):
    nodes = [np.asarray(p, float) for p in pred[0]]
    edges = list(pred[1])
    ptree = cKDTree(np.asarray(nodes)) if nodes else None
    have = {tuple(sorted((u, v))) for u, v, _ in edges}
    mapping, added = {}, 0
    for k, (a, b, pl) in enumerate(gt[1]):
        if er[k] < limit:
            continue
        ids = []
        for g in (a, b):
            if g not in mapping:
                p = np.asarray(gt[0][g], float)
                d, i = ptree.query(p) if ptree is not None else (np.inf, -1)
                if d <= max(2.0, nr[g]):
                    mapping[g] = int(i)
                else:
                    mapping[g] = len(nodes)
                    nodes.append(p)
            ids.append(mapping[g])
        key = tuple(sorted(ids))
        if ids[0] == ids[1] or key in have:
            continue
        poly = np.asarray(pl, float).copy()
        poly[0], poly[-1] = nodes[ids[0]], nodes[ids[1]]
        edges.append((ids[0], ids[1], poly))
        have.add(key)
        added += 1
    return (np.asarray(nodes).reshape(-1, 3), edges), added


def one(job):
    split, pid = job
    M.CTX['source_root'] = T2P.SRC
    gt, tree, _ = M.gt_of(pid)
    q, r, _, _ = T2P.gt_raw(pid)
    qt = cKDTree(q)
    er = [float(np.median(r[qt.query(np.asarray(pl, float))[1]])) for _, _, pl in gt[1]]
    nr = r[qt.query(np.asarray(gt[0], float))[1]]
    elen = [float(np.linalg.norm(np.diff(np.asarray(pl, float), axis=0), axis=1).sum()) for _, _, pl in gt[1]]
    gt_route = M.route(gt)
    pred = M.graph_d1(DEC / split, pid, T, E, {}, traced_only=True)
    out = dict(gt_length_mm=sum(elen), gt_edges=len(gt[1]),
               gt_ge8_mm=sum(l for l, x in zip(elen, er) if x >= 8), gt_ge5_mm=sum(l for l, x in zip(elen, er) if x >= 5),
               gt_ge8_edges=sum(x >= 8 for x in er), gt_ge5_edges=sum(x >= 5 for x in er),
               gt_pieces=M.evaluate(gt, gt, tree)['pieces'])
    out['pred'] = M.evaluate(pred, gt, tree, gt_route)
    for lim in LIMITS:
        g, added = add_gt(pred, gt, er, nr, lim)
        res = M.evaluate(g, gt, tree, gt_route)
        res['added_edges'] = added
        out[f'gt>={lim:g}'] = res
    print(split, pid, 'pieces', out['pred']['pieces'], '->', out['gt>=8']['pieces'], out['gt>=5']['pieces'], flush=True)
    return split, pid, out


def pooled(rows, key):
    sc = S.pooled([x[key]['score'] for x in rows])
    ap = [x[key]['apls']['apls_3d'] for x in rows if x[key].get('apls') and x[key]['apls']['apls_3d'] is not None]
    return dict(edge_f1=sc['edge_f1'], node_f1=sc['node_f1'], centreline_recall=sc['centreline_recall'],
                centreline_precision=sc['centreline_precision'], beta0_abs_error=sc['beta0_abs_error'],
                pieces_mean=float(np.mean([x[key]['pieces'] for x in rows])),
                largest_piece_share_mean=float(np.mean([x[key]['largest_piece_share'] for x in rows])),
                apls_mean=float(np.mean(ap)) if ap else None,
                added_edges_mean=float(np.mean([x[key].get('added_edges', 0) for x in rows])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=23)
    a = ap.parse_args()
    import json as _j
    gate = sorted(_j.loads((ROOT / 'experiments/thick_pilot_20261207/select.json').read_text())['gate_patients'])
    jobs = [('gate', p) for p in gate] + [('val', p) for p in sorted(T2P.VAL)]
    with Pool(a.workers) as pool:
        res = pool.map(one, jobs)
    out = dict(definition=__doc__, thresholds=[T, E], per_volume={f'{s}/{p}': o for s, p, o in res})
    for split in ('gate', 'val'):
        rows = [o for s, _, o in res if s == split]
        out[split] = dict(volumes=len(rows),
                          gt=dict(length_mm_mean=float(np.mean([x['gt_length_mm'] for x in rows])),
                                  share_ge8=sum(x['gt_ge8_mm'] for x in rows) / sum(x['gt_length_mm'] for x in rows),
                                  share_ge5=sum(x['gt_ge5_mm'] for x in rows) / sum(x['gt_length_mm'] for x in rows),
                                  edges_ge8_mean=float(np.mean([x['gt_ge8_edges'] for x in rows])),
                                  edges_ge5_mean=float(np.mean([x['gt_ge5_edges'] for x in rows])),
                                  edges_mean=float(np.mean([x['gt_edges'] for x in rows])),
                                  pieces_mean=float(np.mean([x['gt_pieces'] for x in rows]))),
                          **{k: pooled(rows, k) for k in ('pred', 'gt>=8', 'gt>=5')})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'parse_trunk_oracle_20261215.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(json.dumps({k: out[k] for k in ('gate', 'val')}, indent=1, default=float))


if __name__ == '__main__':
    main()
