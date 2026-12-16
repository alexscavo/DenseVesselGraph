#!/usr/bin/env python3
"""Add Direction 1 to the display geometry of the PARSE comparison page (2 Dec 2026, CPU; user: show the whole-volume
prediction of the best stitching found so far).

The page's view files (scripts/export_view_volumes_20261130.py) hold the GT tree, our stitched graph and Trexplorer
Super's tree as polylines in 0.5 mm units from the minimum corner of those three layers. That corner is not stored, so
the three layers are rebuilt here with the same code and the same inputs and must reproduce the existing file EXACTLY
(lines, flags, extent; the run stops otherwise); the new layer 'd1' is then encoded in the same frame:
  d1  Direction 1, traced pairs only (scripts/direction1_volume_decode_20261202.py; no 16-NN candidates), at its
      operating point chosen on the 24 training volumes (node 0.20 / edge 0.70; select_d1_traced_20261202.json),
      built by the same function that scored it (stitch_select_20261202.graph_d1: global nodes, kept edges chained
      along their curves, 2 mm cleaning), split into chains and resampled every 1.5 mm like the other layers;
      d1.ok = point within 1.5 mm of the GT polylines (precision side), gt.d1 = GT point within 1.5 mm of d1.
check.d1: the length-weighted flag rates next to the scorer's centreline precision / recall of that volume, and the
scorer's piece count (beta0), from the selection run.
usage: export_view_volumes_d1_20261202.py --existing DIR --out DIR --export DIR --trx PKL --d1 DIR
       --select JSON <patient> ...
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import export_view_volumes_20261130 as V  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
from parse_volume_edges_20261130 import ours, xyz  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('patients', nargs='+')
    ap.add_argument('--existing', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True, help='Direction 1 validation outputs')
    ap.add_argument('--select', type=Path, required=True, help='select_d1_traced_20261202.json')
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    sel = json.loads(a.select.read_text())
    assert sel['arm'] == 'd1_traced', sel['arm']
    t, e = sel['chosen']
    d = pickle.loads(a.trx.read_bytes())
    trx = {f'{i:06d}': (p, tt) for i, p, tt in zip(d['ids'], d['preds'], d['targets'])}
    a.out.mkdir(parents=True, exist_ok=True)
    for patient in a.patients:
        old = json.loads((a.existing / f'view_{patient}.json').read_text())
        (nodes, edges), A, _ = ours(a.export / f'{a.entry}-{patient}.json')
        G, T = trx[patient]
        mm = lambda g: {n: xyz(at['position']) @ A.T for n, at in g.nodes(data=True)}  # noqa: E731
        layers = dict(gt=V.resample(V.chains(T, mm(T))), ours=V.resample([p for _, _, p in edges]), trx=V.resample(V.chains(G, mm(G))))
        lo = np.concatenate([np.concatenate(v) for v in layers.values()]).min(0)
        hi = np.concatenate([np.concatenate(v) for v in layers.values()]).max(0)
        enc = lambda ls: [np.rint((c - lo) / V.UNIT).astype(int).ravel().tolist() for c in ls]  # noqa: E731
        same = (old['extent_mm'] == (hi - lo).round(1).tolist() and old['gt']['lines'] == enc(layers['gt'])
                and all(old[m]['lines'] == enc(layers[m]) and old[m]['ok'] == V.flags(layers[m], layers['gt'])[0] for m in ('ours', 'trx')))
        if not same:
            raise SystemExit(f'{patient}: the rebuilt layers differ from {a.existing}/view_{patient}.json; not writing')
        nodes_d1, edges_d1 = M.graph_d1(a.d1, patient, t, e, {}, traced_only=True)
        d1 = V.resample([p for _, _, p in edges_d1])  # graph() edges are already the chains between nodes of degree != 2
        ok_s, _ = V.flags(d1, layers['gt'])
        cov_s, _ = V.flags(layers['gt'], d1)
        doc = dict(old)
        doc['d1'] = dict(lines=enc(d1), ok=ok_s, length_mm=round(float(sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in d1)), 1),
                         operating_point=dict(node=t, edge=e), method='Direction 1, traced pairs only')
        doc['gt'] = dict(old['gt'])
        doc['gt']['d1'] = cov_s
        sc = sel['per_volume'][patient]['arm']['score']
        doc['check'] = dict(old['check'])
        doc['check']['d1'] = dict(precision_here=V.seglen(d1, ok_s), recall_here=V.seglen(layers['gt'], cov_s),
                                  precision_scorer=sc['cl_pred_ok'] / sc['cl_pred'], recall_scorer=sc['cl_gt_ok'] / sc['cl_gt'],
                                  pieces=int(sc['beta0']), loops=int(sc['beta1']),
                                  edge_f1=2 * sc['edge_tp'] / max(1, sc['edges'] + sc['gt_edges']))
        path = a.out / f'view_{patient}.json'
        path.write_text(json.dumps(doc, separators=(',', ':')))
        print(patient, f'{path.stat().st_size / 1e3:.0f} kB; existing layers reproduced exactly; d1 {sum(len(c) for c in d1)} points, '
              f'extent check {(np.concatenate(d1).min(0) >= lo - 1e-6).all() and (np.concatenate(d1).max(0) <= hi + 1e-6).all()} (inside the frame)',
              json.dumps(doc['check']['d1']), flush=True)


if __name__ == '__main__':
    main()
