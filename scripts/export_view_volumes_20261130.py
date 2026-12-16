#!/usr/bin/env python3
"""Display geometry of whole PARSE validation volumes for the comparison page (30 Nov 2026, CPU): the GT tree, our
stitched graph and Trexplorer Super's tree, as polylines in mm, each point flagged against the other side.

Sources are exactly the scored ones (scripts/parse_volume_edges_20261130.py): our exported B-spline graphs
(densevesselgraph-bspline/1, mm), Trexplorer's saved predicted and target trees (val_compare_L500.pkl, voxels -> mm
with the export's voxel_to_mm, which that script checked equals the GT affine). GT = Trexplorer's target trees
(the reference of its point and branch metrics). Every graph is split into chains between nodes of degree != 2 and
resampled every STEP mm along arc length (vertices kept by sample_polyline_by_arclength's endpoints).
Flags (exact distance to the other side's continuous polylines, parse_volume_edges_20261130.near):
  ours.ok / trx.ok   the prediction point is within TOL mm of the GT (precision side);
  gt.ours / gt.trx   the GT point is within TOL mm of that prediction (recall side).
Check (printed): the length-weighted flag rates against the scorer's centreline P / R of that volume (1.5 mm, 0.5 mm
samples, 2 mm GT); they differ slightly (STEP sampling, original GT here), so it is reported, not a stop.
Output: one JSON per volume, coordinates as integers in 0.5 mm units from the volume's minimum corner.
usage: export_view_volumes_20261130.py --export DIR --trx PKL --scores JSON --out DIR <patient> ...
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402
from parse_volume_edges_20261130 import near, ours, xyz  # noqa: E402

STEP, TOL, UNIT = 1.5, 1.5, 0.5


def chains(G, pos):
    """Polylines of an undirected point graph: chains between nodes of degree != 2, plus anchor-free cycles."""
    U = nx.Graph(G)
    seen, lines = set(), []
    for a in U.nodes:
        if U.degree(a) == 2:
            continue
        for b in U.neighbors(a):
            if frozenset((a, b)) in seen:
                continue
            path, prev, cur = [a], a, b
            seen.add(frozenset((a, b)))
            while U.degree(cur) == 2:
                path.append(cur)
                nxt = next(n for n in U.neighbors(cur) if n != prev)
                seen.add(frozenset((cur, nxt)))
                prev, cur = cur, nxt
            path.append(cur)
            lines.append(np.asarray([pos[n] for n in path]))
    for comp in nx.connected_components(U):  # cycles with no anchor
        if all(U.degree(n) == 2 for n in comp):
            cyc = [c[0] for c in nx.find_cycle(U.subgraph(comp))]
            lines.append(np.asarray([pos[n] for n in cyc + cyc[:1]]))
    return lines


def resample(lines):
    return [sample_polyline_by_arclength(np.asarray(c, float), STEP) for c in lines if len(c) > 1]


def flags(lines, other):
    pts = np.concatenate(lines)
    ok = near(pts, other, TOL)
    out, k = [], 0
    for c in lines:
        out.append(''.join('1' if f else '0' for f in ok[k:k + len(c)]))
        k += len(c)
    return out, ok


def seglen(lines, ok_strings):
    """Length-weighted share of segments whose two ends are both flagged."""
    tot = good = 0.0
    for c, s in zip(lines, ok_strings):
        d = np.linalg.norm(np.diff(c, axis=0), axis=1)
        f = np.frombuffer(s.encode(), np.uint8) == ord('1')
        tot += d.sum()
        good += d[f[:-1] & f[1:]].sum()
    return good / tot if tot else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('patients', nargs='+')
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True)
    ap.add_argument('--scores', type=Path, required=True, help='volume_edges_val_*.json (per-volume centreline counts)')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    d = pickle.loads(a.trx.read_bytes())
    trx = {f'{i:06d}': (p, t) for i, p, t in zip(d['ids'], d['preds'], d['targets'])}
    scores = json.loads(a.scores.read_text())['per_volume']
    a.out.mkdir(parents=True, exist_ok=True)
    for patient in a.patients:
        (nodes, edges), A, th = ours(a.export / f'{a.entry}-{patient}.json')
        G, T = trx[patient]
        mm = lambda g: {n: xyz(at['position']) @ A.T for n, at in g.nodes(data=True)}  # noqa: E731
        layers = dict(gt=resample(chains(T, mm(T))), ours=resample([p for _, _, p in edges]), trx=resample(chains(G, mm(G))))
        lo = np.concatenate([np.concatenate(v) for v in layers.values()]).min(0)
        hi = np.concatenate([np.concatenate(v) for v in layers.values()]).max(0)
        doc = dict(patient=patient, unit_mm=UNIT, step_mm=STEP, tol_mm=TOL, extent_mm=(hi - lo).round(1).tolist(), thresholds=th)
        enc = lambda ls: [np.rint((c - lo) / UNIT).astype(int).ravel().tolist() for c in ls]  # noqa: E731
        rep = {}
        for m in ('ours', 'trx'):
            ok_s, _ = flags(layers[m], layers['gt'])
            cov_s, _ = flags(layers['gt'], layers[m])
            doc[m] = dict(lines=enc(layers[m]), ok=ok_s, length_mm=round(float(sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in layers[m])), 1))
            doc.setdefault('gt', dict(lines=enc(layers['gt'])))[m] = cov_s
            key = 'ours|gt2' if m == 'ours' else 'trx_gtrule|gt2'
            sc = scores[patient][key]
            rep[m] = dict(precision_here=seglen(layers[m], ok_s), recall_here=seglen(layers['gt'], cov_s),
                          precision_scorer=sc['cl_pred_ok'] / sc['cl_pred'], recall_scorer=sc['cl_gt_ok'] / sc['cl_gt'])
        doc['gt']['length_mm'] = round(float(sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in layers['gt'])), 1)
        doc['check'] = rep
        path = a.out / f'view_{patient}.json'
        path.write_text(json.dumps(doc, separators=(',', ':')))
        n = {k: sum(len(c) for c in v) for k, v in layers.items()}
        print(patient, f'{path.stat().st_size / 1e3:.0f} kB, points {n}, extent {doc["extent_mm"]} mm', json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
