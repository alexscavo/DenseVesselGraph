#!/usr/bin/env python3
"""Where Direction 1's edge F1 is lost: node and edge errors by kind (3 Dec 2026, CPU; validation, diagnostic only).

Direction 1 traced-only at its training-chosen thresholds (node 0.20, edge 0.70) on the 8 validation volumes, scored
as stitch_volume_20261112.score (one-to-one node matching within 2 mm; an edge is correct when both ends are matched
and the matched GT nodes are joined by a GT edge). Breakdown:
  GT nodes    by GT degree (terminal 1 / pass 2 / junction >= 3): found, or missed with the nearest predicted node
              < 2 mm (lost in the one-to-one matching), 2-4 mm (placement), 4-8 mm, >= 8 mm; and whether a missed
              node lies on the predicted centreline (<= 1.5 mm: vessel drawn, node not there) or not (vessel missing).
  pred nodes  by predicted degree: matched, or unmatched on the GT centreline (<= 1.5 mm) / off it.
  GT edges    terminal (one end of degree 1) / internal: found, or missed because an end node is missed, or both ends
              found but not joined by one predicted edge.
  pred edges  correct, or wrong because an end is unmatched (one / both), or both ends matched but not a GT edge.
usage: d1_node_errors_20261203.py --d1 DIR --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

VAL = '000239 000242 000245 000247 000255 000261 000263 000273'.split()
CTX = {}


def degrees(n, edges):
    d = np.zeros(n, int)
    for a, b, _ in edges:
        d[a] += 1
        d[b] += 1
    return d


def kind(deg):
    return 'terminal' if deg == 1 else 'pass' if deg == 2 else 'isolated' if deg == 0 else 'junction'


def dist_bin(x):
    return '<2 mm' if x < 2 else '2-4 mm' if x < 4 else '4-8 mm' if x < 8 else '>=8 mm'


def one(patient):
    gt, tree, _ = M.gt_of(patient)
    pn, pe = M.graph_d1(CTX['d1'], patient, CTX['t'][0], CTX['t'][1], {}, traced_only=True)
    gn, ge = gt
    pn, gn = np.asarray(pn, float).reshape(-1, 3), np.asarray(gn, float).reshape(-1, 3)
    m = S.node_matching(pn, gn)
    inv = {g: p for p, g in m.items()}
    gdeg, pdeg = degrees(len(gn), ge), degrees(len(pn), pe)
    ptree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in pe])) if pe else None
    pnode = cKDTree(pn) if len(pn) else None
    gnode = cKDTree(gn)
    out = Counter()
    for g in range(len(gn)):
        k = kind(gdeg[g])
        if g in inv:
            out[f'gt_node {k} found'] += 1
            continue
        dn = pnode.query(gn[g])[0] if pnode is not None else np.inf
        on = ptree is not None and ptree.query(gn[g])[0] <= 1.5
        out[f'gt_node {k} missed nearest {dist_bin(dn)}'] += 1
        out[f'gt_node {k} missed {"on predicted vessel" if on else "vessel not predicted"}'] += 1
    for p in range(len(pn)):
        k = kind(pdeg[p])
        if p in m:
            out[f'pred_node {k} matched'] += 1
        else:
            on = tree.query(pn[p])[0] <= 1.5
            dn = gnode.query(pn[p])[0]
            out[f'pred_node {k} unmatched {"on GT vessel" if on else "off GT vessel"}'] += 1
            out[f'pred_node {k} unmatched nearest GT node {dist_bin(dn)}'] += 1
    pool = Counter(tuple(sorted((m[a], m[b]))) for a, b, _ in pe if a in m and b in m and a != b)
    for a, b, _ in ge:
        k = 'terminal' if min(gdeg[a], gdeg[b]) == 1 else 'internal'
        key = tuple(sorted((a, b)))
        if pool[key] > 0:
            pool[key] -= 1
            out[f'gt_edge {k} found'] += 1
        elif a not in inv or b not in inv:
            out[f'gt_edge {k} missed: {"both ends" if (a not in inv and b not in inv) else "one end"} not found'] += 1
        else:
            out[f'gt_edge {k} missed: both ends found, not joined'] += 1
    gpool = Counter(tuple(sorted((a, b))) for a, b, _ in ge)
    for a, b, _ in pe:
        if a in m and b in m:
            key = tuple(sorted((m[a], m[b])))
            if gpool[key] > 0:
                gpool[key] -= 1
                out['pred_edge correct'] += 1
            else:
                out['pred_edge wrong: both ends matched, not a GT edge'] += 1
        else:
            out[f'pred_edge wrong: {"both ends" if (a not in m and b not in m) else "one end"} unmatched'] += 1
    out['gt_nodes'], out['pred_nodes'], out['gt_edges'], out['pred_edges'] = len(gn), len(pn), len(ge), len(pe)
    print(patient, dict(gt_nodes=len(gn), pred_nodes=len(pn), node_tp=len(m)), flush=True)
    return patient, dict(out)


def main():
    global VAL
    ap = argparse.ArgumentParser()
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--patients', nargs='+', default=VAL, help='validation volumes (default: the 8 PARSE ones)')
    ap.add_argument('--node-t', type=float, default=0.2, help="fuse-and-decode node threshold (default PARSE's chosen 0.20)")
    ap.add_argument('--edge-t', type=float, default=0.7, help="fuse-and-decode edge threshold (default PARSE's chosen 0.70)")
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    CTX['d1'], CTX['t'] = a.d1, (round(a.node_t, 4), round(a.edge_t, 4))
    VAL = sorted(a.patients)
    with mp.get_context('fork').Pool(min(len(VAL), int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))) as pool:
        per = dict(pool.map(one, VAL, chunksize=1))
    tot = Counter()
    for r in per.values():
        tot.update(r)
    a.out.write_text(json.dumps(dict(definition=__doc__, d1=str(a.d1), thresholds=list(CTX['t']), entry=a.entry, patients=VAL, total=dict(sorted(tot.items())),
                                     per_volume=per), indent=1) + '\n')
    for k, v in sorted(tot.items()):
        print(f'{k}: {v}', flush=True)


if __name__ == '__main__':
    main()
