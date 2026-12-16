#!/usr/bin/env python3
"""Headroom of node PLACEMENT for Direction 1 (3 Dec 2026, CPU; validation, diagnostic only, uses GT).

d1_node_errors_20261203.py found that 74% of missed GT nodes are terminals (terminal recall 0.195 vs junctions 0.678),
that most missed terminals are not on the predicted centreline, and that ~1,700 unmatched predicted terminals sit
2-8 mm from a GT node: the predicted tree seems to stop a few mm short of the annotated tips. Here, on Direction 1
traced-only at its training-chosen thresholds (0.20 / 0.70):
  shortfall  for every unmatched predicted terminal lying on (<= 1.5 mm) a GT terminal edge whose tip is unmatched:
             the distance along that GT edge from the predicted terminal to the tip;
  oracle T   such predicted terminals moved to their GT tip (one-to-one, nearest first; the predicted curve extended
             along the GT edge), within a maximum shortfall (all, <= 4, <= 8, <= 16 mm);
  oracle J   unmatched predicted nodes of degree >= 2 within 4 mm of an unmatched GT junction moved onto it;
  oracle T+J both.
Each oracle is rescored with the standard scorer (pooled over the 8 volumes). These are ceilings of one lever, not
methods: they say how much edge F1 is at stake in where the nodes are put, with the same graph otherwise.
usage: d1_terminal_headroom_20261203.py --d1 DIR --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

VAL = '000239 000242 000245 000247 000255 000261 000263 000273'.split()
LIMITS = [None, 4.0, 8.0, 16.0]
CTX = {}


def degrees(n, edges):
    d = np.zeros(n, int)
    for a, b, _ in edges:
        d[a] += 1
        d[b] += 1
    return d


def terminal_moves(pn, pe, gn, ge, m):
    """[(shortfall mm, pred node, gt tip, extension polyline from the predicted node to the tip)], one-to-one."""
    inv = set(m.values())
    gdeg, pdeg = degrees(len(gn), ge), degrees(len(pn), pe)
    pts, owner = [], []
    for k, (a, b, pl) in enumerate(ge):
        tips = [t for t in (a, b) if gdeg[t] == 1 and t not in inv]
        if not tips:
            continue
        d = S.densify(np.asarray(pl, float), 0.5)
        for t in tips:
            q = d if np.linalg.norm(d[-1] - gn[t]) <= np.linalg.norm(d[0] - gn[t]) else d[::-1]  # q ends at the tip
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
            for i in range(len(q)):
                pts.append(q[i])
                owner.append((t, k, i, arc[-1] - arc[i], q))
    if not pts:
        return []
    tree = cKDTree(np.asarray(pts))
    cand = []
    for p in range(len(pn)):
        if pdeg[p] != 1 or p in m:
            continue
        for j in tree.query_ball_point(pn[p], 1.5):
            t, k, i, short, q = owner[j]
            cand.append((short, float(np.linalg.norm(pts[j] - pn[p])), p, t, i, q))
    cand.sort(key=lambda c: (c[0], c[1]))
    used_p, used_t, out = set(), set(), []
    for short, _, p, t, i, q in cand:
        if p in used_p or t in used_t:
            continue
        used_p.add(p)
        used_t.add(t)
        out.append((short, p, t, q[i:]))
    return out


def junction_moves(pn, pe, gn, ge, m):
    inv = set(m.values())
    gdeg, pdeg = degrees(len(gn), ge), degrees(len(pn), pe)
    gj = [g for g in range(len(gn)) if gdeg[g] >= 3 and g not in inv]
    if not gj:
        return []
    tree = cKDTree(gn[gj])
    cand = []
    for p in range(len(pn)):
        if pdeg[p] >= 2 and p not in m:
            for j in tree.query_ball_point(pn[p], 4.0):
                cand.append((float(np.linalg.norm(gn[gj[j]] - pn[p])), p, gj[j]))
    cand.sort()
    used_p, used_g, out = set(), set(), []
    for d, p, g in cand:
        if p in used_p or g in used_g:
            continue
        used_p.add(p)
        used_g.add(g)
        out.append((d, p, g))
    return out


def moved(pn, pe, gn, tmoves, jmoves):
    pn = pn.copy()
    ext = {}
    for _, p, t, tail in tmoves:
        pn[p] = gn[t]
        ext[p] = tail
    for _, p, g in jmoves:
        pn[p] = gn[g]
    pe2 = []
    for a, b, pl in pe:
        pl = np.asarray(pl, float)
        if a in ext:
            pl = np.concatenate([ext[a][::-1], pl])
        if b in ext:
            pl = np.concatenate([pl, ext[b]])
        pe2.append((a, b, pl))
    return pn, pe2


def one(patient):
    gt, _, _ = M.gt_of(patient)
    pn, pe = M.graph_d1(CTX['d1'], patient, CTX['t'][0], CTX['t'][1], {}, traced_only=True)
    gn, ge = gt
    pn, gn = np.asarray(pn, float).reshape(-1, 3), np.asarray(gn, float).reshape(-1, 3)
    m = S.node_matching(pn, gn)
    tm, jm = terminal_moves(pn, pe, gn, ge, m), junction_moves(pn, pe, gn, ge, m)
    res = {'d1': S.score((pn, pe), gt)}
    for lim in LIMITS:
        sel = [x for x in tm if lim is None or x[0] <= lim]
        res[f'T<={lim or "all"}'] = S.score(moved(pn, pe, gn, sel, []), gt)
    res['J'] = S.score(moved(pn, pe, gn, [], jm), gt)
    res['T+J'] = S.score(moved(pn, pe, gn, tm, jm), gt)
    res = {k: {kk: int(vv) for kk, vv in v.items()} for k, v in res.items()}
    print(patient, f'{len(tm)} terminal moves (median shortfall {np.median([x[0] for x in tm]) if tm else 0:.1f} mm), {len(jm)} junction moves', flush=True)
    return patient, dict(scores=res, shortfall_mm=[float(x[0]) for x in tm], junction_move_mm=[float(x[0]) for x in jm],
                         unmatched_pred_terminals=int(sum(1 for p, d in enumerate(degrees(len(pn), pe)) if d == 1 and p not in m)))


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
    arms = list(per[VAL[0]]['scores'])
    pooled = {arm: S.pooled([per[p]['scores'][arm] for p in VAL]) for arm in arms}
    sh = np.concatenate([per[p]['shortfall_mm'] for p in VAL]) if any(per[p]['shortfall_mm'] for p in VAL) else np.zeros(0)
    summary = dict(terminal_moves=int(len(sh)), unmatched_pred_terminals=int(sum(per[p]['unmatched_pred_terminals'] for p in VAL)),
                   shortfall_quartiles_mm=np.percentile(sh, [25, 50, 75]).tolist() if len(sh) else None,
                   shortfall_share=dict((f'<= {x} mm', float((sh <= x).mean())) for x in (2, 4, 8, 16)) if len(sh) else None,
                   junction_moves=int(sum(len(per[p]['junction_move_mm']) for p in VAL)))
    a.out.write_text(json.dumps(dict(definition=__doc__, d1=str(a.d1), thresholds=list(CTX['t']), entry=a.entry, patients=VAL, summary=summary, pooled=pooled, per_volume=per), indent=1) + '\n')
    print(json.dumps(summary), flush=True)
    for arm, r in pooled.items():
        print(f"{arm:10s} node P/R {r['node_precision']:.3f}/{r['node_recall']:.3f}  edge P/R/F1 {r['edge_precision']:.3f}/{r['edge_recall']:.3f}/"
              f"{r['edge_f1']:.3f}  cl P/R {r['centreline_precision']:.3f}/{r['centreline_recall']:.3f}", flush=True)


if __name__ == '__main__':
    main()
