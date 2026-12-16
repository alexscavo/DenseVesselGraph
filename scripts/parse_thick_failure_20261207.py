#!/usr/bin/env python3
"""Where does fuse-and-decode fail on thick PARSE vessels? (7 Dec 2026, CPU, validation, diagnostic: nothing chosen.)

Frozen fuse-and-decode at 0.5 mm (PARSE val, node 0.20 / edge 0.70): the decode pkl (every candidate with
P(edge) >= 0.05: pair, P(edge), traced flag, 64-point curve; all predicted nodes), the exported final graph
(densevesselgraph/2) and the averaged centreline map. GT = raw Trexplorer centrelines with per-point radius r (mm),
sampled every 0.5 mm. A structure is "inside the vessel" at a GT sample when within max(1.5 mm, r) of it.
Each GT sample gets the FIRST class that holds:
  drawn      a final graph edge inside the vessel;
  rejected   a traced candidate inside the vessel, P(edge) < 0.70 (so not kept);
  knn_only   only 16-NN (untraced) candidates inside the vessel (traced-only drops them);
  no_cand    the map >= 0.5 at the sample but no candidate inside the vessel;
  map_off    the map < 0.5.
Nodes: predicted nodes (all, before the cleaning) inside each vessel bin per 100 mm of GT; GT nodes (degree != 2 of the
raw tree, radius = that of the nearest GT sample) with a predicted node within max(2 mm, r).
For 'no_cand' samples: the distance to the nearest predicted node (are there nodes to pair at all?).
usage: parse_thick_failure_20261207.py --out JSON
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import vessel_graph_tool as VT  # noqa: E402
import nibabel as nib  # noqa: E402

SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
FD = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/stitching_20261112/fuse_decode_export_20261207/PARSE-simp2/val')
SELECT = ROOT / 'experiments/parse_dvg_20261123/select_d1_traced_20261202.json'
NODE_T, EDGE_T = 0.2, 0.7
BINS = [0, 1, 2, 3, 5, 8, 100]
CLASSES = ('drawn', 'rejected', 'knn_only', 'no_cand', 'map_off')


def near_any(tree, q, rad):
    """bool per query point: any tree point within rad (array)."""
    if tree is None:
        return np.zeros(len(q), bool)
    return np.array([len(x) > 0 for x in tree.query_ball_point(q, rad)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    nb = len(BINS) - 1
    cls_mm = np.zeros((nb, len(CLASSES)))
    node_in = np.zeros(nb)
    gtn = np.zeros((nb, 2))
    nocand_dist = [[] for _ in range(nb)]
    for s in sorted(json.loads(SELECT.read_text())['val_patients']):
        seg = SRC / 'seg' / f'{s}.nii.gz'
        img = nib.load(str(seg))
        t = img.affine[:3, 3]
        g = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / s, image=seg))
        q, r = [], []
        for i in range(len(g.edges)):
            c = g.curve(i, 0.5)
            rr = g.curve_radii(i, 0.5)
            q.append(c)
            r.append(np.full(len(c), np.nan) if rr is None else rr)
        q, r = np.concatenate(q) - t, np.concatenate(r)  # decoder frame: world - affine translation
        ok = np.isfinite(r)
        q, r = q[ok], r[ok]
        b = np.clip(np.digitize(r, BINS) - 1, 0, nb - 1)
        rad = np.maximum(1.5, r)
        doc = pickle.loads((FD / 'decode' / f'{s}.pkl').read_bytes())
        res = doc['per_threshold'][NODE_T] if NODE_T in doc['per_threshold'] else list(doc['per_threshold'].values())[0]
        pred = VT.load(FD / 'export' / f'PARSE-simp2-{s}.json')
        fin = np.concatenate([pred.curve(i, 0.25) for i in range(len(pred.edges))]) - t
        sc, tr, cur = np.asarray(res['scores']), np.asarray(res['traced']).astype(bool), np.asarray(res['curves_mm'])
        def tree_of(sel):
            return cKDTree(cur[sel].reshape(-1, 3)) if sel.any() else None
        drawn = near_any(cKDTree(fin), q, rad)
        rej = near_any(tree_of(tr & (sc < EDGE_T)), q, rad)
        knn = near_any(tree_of(~tr), q, rad)
        cl = np.load(FD / 'decode' / f'{s}-centreline.npz')
        cl = cl[cl.files[0]]
        inv = np.linalg.inv(img.affine)
        v = np.clip(np.rint((q + t) @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.asarray(cl.shape) - 1)
        mapon = cl[tuple(v.T)] >= 128  # p >= 0.5 (stored as p * 255)
        c = np.where(drawn, 0, np.where(rej, 1, np.where(knn, 2, np.where(mapon, 3, 4))))
        np.add.at(cls_mm, (b, c), 0.5)
        nodes = np.asarray(res['nodes_mm'])
        nt = cKDTree(nodes)
        dn = nt.query(q)[0]
        for k in range(nb):
            sel = (b == k) & (c == 3)
            nocand_dist[k] += dn[sel].tolist()
        # predicted nodes inside a vessel: assign each node to its nearest GT sample, count if within that sample's radius
        d_node, j = cKDTree(q).query(nodes)
        inside = d_node <= rad[j]
        np.add.at(node_in, b[j[inside]], 1)
        # GT nodes (degree != 2) of the raw tree
        gn = np.asarray(g.nodes) - t
        deg = np.asarray(g.degree())
        gn = gn[deg != 2]
        jg = cKDTree(q).query(gn)[1]
        hit = nt.query(gn)[0] <= np.maximum(2.0, r[jg])
        np.add.at(gtn, (b[jg], 0), 1)
        np.add.at(gtn, (b[jg], 1), hit)
        print(s, 'done', flush=True)
    out = dict(definition=__doc__, classes=CLASSES, bins=[])
    for k in range(nb):
        tot = cls_mm[k].sum()
        nd = np.asarray(nocand_dist[k])
        x = dict(radius_mm=BINS[k:k + 2], gt_mm=float(tot), class_share={n: float(cls_mm[k, i] / tot) for i, n in enumerate(CLASSES)},
                 pred_nodes_inside_per_100mm=float(100 * node_in[k] / tot), gt_nodes=int(gtn[k, 0]),
                 gt_nodes_with_pred_node=float(gtn[k, 1] / gtn[k, 0]) if gtn[k, 0] else None,
                 no_cand_nearest_node_mm_median=float(np.median(nd)) if nd.size else None)
        out['bins'].append(x)
        print(f'radius {BINS[k]:>2}-{BINS[k + 1]:<3}: GT {tot:7.0f} mm | ' + ' '.join(f'{n} {100 * v:5.1f}%' for n, v in x['class_share'].items())
              + f' | pred nodes inside /100 mm {x["pred_nodes_inside_per_100mm"]:.1f} | GT nodes {x["gt_nodes"]} with pred node '
              + (f'{100 * x["gt_nodes_with_pred_node"]:.0f}%' if x['gt_nodes_with_pred_node'] is not None else '-')
              + (f' | no_cand: nearest pred node median {x["no_cand_nearest_node_mm_median"]:.1f} mm' if nd.size else ''), flush=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
