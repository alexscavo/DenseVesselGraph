#!/usr/bin/env python3
"""Thick-vessel pilot gate (7 Dec 2026, CPU). Held-out TRAINING volumes only (gate patients of select.json, excluded from
every arm's fine-tune data); no validation or test volume is read.

Per arm: its fuse-and-decode output on the gate volumes (direction1_volume_decode_20261202.py, node threshold 0.20),
read at the frozen operating point 0.20 / 0.70 for every arm (no per-arm selection).
Metrics per volume, pooled over volumes:
  thick_node_recall   GT nodes (degree != 2 of the raw Trexplorer tree) lying on vessels of radius >= 5 mm (radius of
                      the nearest GT sample) with a predicted node (all decoded nodes) within max(2 mm, r)  [PRIMARY];
  thick_nodes_per_100mm  predicted nodes inside >= 5 mm vessels (within max(1.5, r) of their nearest GT sample);
  thick_drawn         share of >= 5 mm GT length (0.5 mm samples) with a scored-graph edge within max(1.5, r);
  edge_f1 / node_f1 / centreline_recall   the frozen scorer (graph_d1 traced-only, 2 mm cleaning, vs the 2 mm GT) [SAFETY].
Arm - ctl paired over gate volumes, bootstrap 2000 (seed 261207). Gate (fixed before training): an arm passes when
thick_node_recall CI lower bound > 0 AND edge_f1 CI lower bound > -0.01.
usage: thick_pilot_gate_20261207.py --select select.json --arm ctl=DIR --arm thick=DIR ... --out JSON
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import vessel_graph_tool as VT  # noqa: E402
import nibabel as nib  # noqa: E402
import pickle  # noqa: E402

SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
NODE_T, EDGE_T, THICK = 0.2, 0.7, 5.0


def gt(pid):
    seg = SRC / 'seg' / f'{pid}.nii.gz'
    t = nib.load(str(seg)).affine[:3, 3]
    g = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / pid, image=seg))
    q, r = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        rr = g.curve_radii(i, 0.5)
        q.append(c)
        r.append(np.full(len(c), np.nan) if rr is None else rr)
    q, r = np.concatenate(q) - t, np.concatenate(r)
    ok = np.isfinite(r)
    gn = (np.asarray(g.nodes) - t)[np.asarray(g.degree()) != 2]
    return q[ok], r[ok], gn


def one(d, pid, G):
    q, r, gn = G
    doc = pickle.loads((Path(d) / f'{pid}.pkl').read_bytes())
    res = doc['per_threshold'][NODE_T] if NODE_T in doc['per_threshold'] else doc['per_threshold'][min(doc['per_threshold'], key=lambda x: abs(x - NODE_T))]
    nodes = np.asarray(res['nodes_mm'])
    qt = cKDTree(q)
    jg = qt.query(gn)[1]
    thick_g = r[jg] >= THICK
    hit = cKDTree(nodes).query(gn)[0] <= np.maximum(2.0, r[jg]) if len(nodes) else np.zeros(len(gn), bool)
    dn, jn = qt.query(nodes) if len(nodes) else (np.zeros(0), np.zeros(0, int))
    inside = (dn <= np.maximum(1.5, r[jn])) & (r[jn] >= THICK) if len(nodes) else np.zeros(0, bool)
    g = M.graph_d1(d, pid, NODE_T, EDGE_T, {}, traced_only=True)
    pts = np.concatenate([S.densify(np.asarray(pl, float), 0.25) for _, _, pl in g[1]]) if g[1] else np.zeros((1, 3)) + 1e9
    drawn = cKDTree(pts).query(q[r >= THICK])[0] <= np.maximum(1.5, r[r >= THICK])
    sc = S.score(g, M.gt_of(pid)[0])
    return dict(thick_gt_nodes=int(thick_g.sum()), thick_gt_nodes_hit=int((hit & thick_g).sum()), thick_pred_nodes=int(inside.sum()),
                thick_mm=float((r >= THICK).sum() * 0.5), thick_drawn_mm=float(drawn.sum() * 0.5), score=sc)


def pooled(rows):
    t = lambda k: sum(x[k] for x in rows)
    p = S.pooled([x['score'] for x in rows])
    return dict(thick_node_recall=t('thick_gt_nodes_hit') / max(1, t('thick_gt_nodes')), thick_nodes_per_100mm=100 * t('thick_pred_nodes') / max(1e-9, t('thick_mm')),
                thick_drawn=t('thick_drawn_mm') / max(1e-9, t('thick_mm')), edge_f1=float(p['edge_f1']), node_f1=float(p['node_f1']),
                centreline_recall=float(p['centreline_recall']), edge_precision=float(p['edge_precision']), edge_recall=float(p['edge_recall']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--select', type=Path, required=True)
    ap.add_argument('--arm', action='append', required=True, help='name=decode_dir; the first one is the control')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    pts = sorted(json.loads(a.select.read_text())['gate_patients'])
    M.CTX['source_root'] = SRC
    arms = [x.split('=', 1) for x in a.arm]
    per = {n: {} for n, _ in arms}
    for pid in pts:
        G = gt(pid)
        for n, d in arms:
            per[n][pid] = one(d, pid, G)
        print(pid, {n: round(per[n][pid]['thick_gt_nodes_hit'] / max(1, per[n][pid]['thick_gt_nodes']), 3) for n, _ in arms}, flush=True)
    rng = np.random.default_rng(261207)
    ctl = arms[0][0]
    out = dict(definition=__doc__, gate_patients=pts, pooled={n: pooled(list(per[n].values())) for n, _ in arms}, paired={}, per_volume=per)
    for n, _ in arms[1:]:
        A, B = [per[n][p] for p in pts], [per[ctl][p] for p in pts]
        pa = {}
        for k in ('thick_node_recall', 'thick_nodes_per_100mm', 'thick_drawn', 'edge_f1', 'node_f1', 'centreline_recall'):
            point = pooled(A)[k] - pooled(B)[k]
            boot = []
            for _ in range(2000):
                ix = rng.integers(len(pts), size=len(pts))
                boot.append(pooled([A[i] for i in ix])[k] - pooled([B[i] for i in ix])[k])
            pa[k] = dict(point=point, ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
        pa['gate_pass'] = bool(pa['thick_node_recall']['ci95'][0] > 0 and pa['edge_f1']['ci95'][0] > -0.01)
        out['paired'][f'{n}-{ctl}'] = pa
    for n, _ in arms:
        x = out['pooled'][n]
        print(f'{n:12s} thick node recall {x["thick_node_recall"]:.3f} | thick nodes/100 mm {x["thick_nodes_per_100mm"]:.2f} | thick drawn {x["thick_drawn"]:.3f} | '
              f'edge F1 {x["edge_f1"]:.4f} node F1 {x["node_f1"]:.4f} cl R {x["centreline_recall"]:.3f}', flush=True)
    for k, v in out['paired'].items():
        print(k, 'GATE', 'PASS' if v['gate_pass'] else 'FAIL', ' | '.join(f'{m} {v[m]["point"]:+.4f} [{v[m]["ci95"][0]:+.4f}, {v[m]["ci95"][1]:+.4f}]' for m in v if m != 'gate_pass'), flush=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
