#!/usr/bin/env python3
"""One volume of the frozen fuse-and-decode recipe + its 2 mm GT as .vtp files for 3D Slicer (7 Dec 2026, CPU).

Prediction = graph_d1(..., traced_only=True) at the frozen operating point (docs/research/frozen_model_20261203.md),
exactly the graph that is scored (protect, 2 mm cleaning). GT = the scorer's GT (gt_of: source graph, 2 mm cleaning).
Both are written with vessel_graph_tool.write_vtp: graph nodes as vertices (point data degree, is_node) and each
edge as one polyline through its saved points (cell data edge_length_mm).
Coordinates: graph mm are voxel @ A.T (A = linear part of the segmentation's affine), so scanner RAS = mm + the
affine's translation; written in LPS (x, y negated), which 3D Slicer assumes for model files.
usage: export_fd_vtp_20261207.py ENTRY PATIENT OUT_DIR    (ENTRY: PARSE-simp2 | IXI-simp2)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import degree2_convention_20261204 as D  # noqa: E402  (CFG: frozen points, decode dirs; source_root)
import stitch_select_20261202 as M  # noqa: E402
from vessel_graph_tool import write_vtp  # noqa: E402


def to_vtp(graph, shift, path, label):
    nodes, edges = graph
    lps = np.array([-1., -1., 1.])
    pts = [(np.asarray(p, float) + shift) * lps for p in nodes]
    deg = np.bincount(np.asarray([x for a, b, _ in edges for x in (a, b)], int), minlength=len(nodes)).tolist() if edges else [0] * len(nodes)
    is_node, lines, length = [1] * len(nodes), [], []
    for a, b, pl in edges:
        pl = np.asarray(pl, float)
        ids = [a]
        for q in pl[1:-1]:
            pts.append((q + shift) * lps)
            deg.append(2)
            is_node.append(0)
            ids.append(len(pts) - 1)
        ids.append(b)
        lines.append(ids)
        length.append(float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum()))
    nv = len(nodes)
    write_vtp(path, np.asarray(pts), lines, verts=list(range(nv)),
              point_data=dict(degree=(deg, 'Int32'), is_node=(is_node, 'Int32')),
              cell_data=dict(edge_length_mm=(np.r_[np.zeros(nv), np.asarray(length)],)), frame=f'{label}; LPS scanner mm')
    return nv, len(edges)


def main():
    entry, patient, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    c = D.CFG[entry]
    src = D.source_root(entry)
    M.CTX['source_root'] = src
    import nibabel as nib
    seg = src / 'seg' / f'{patient}.nii.gz'
    shift = nib.load(str(seg)).affine[:3, 3]
    split = 'val' if patient in json.loads((ROOT / c['select']).read_text())['val_patients'] else 'train'
    t, e = c['frozen']
    pred = M.graph_d1(c[split], patient, t, e, {}, traced_only=True)
    gt, _, _ = M.gt_of(patient)
    tag = entry.split('-')[0].lower()
    for name, g in (('pred_fuse_decode', pred), ('gt_2mm', gt)):
        p = out / f'{tag}_{patient}_{name}.vtp'
        n, m = to_vtp(g, shift, p, f'{entry} {patient} {name} node/edge {t:g}/{e:g}')
        print(f'{p}: {n} nodes, {m} edges', flush=True)
    print('segmentation', seg)
    for k in ('images', 'image', 'img', 'imagesTr'):
        for cand in sorted((src / k).glob(f'{patient}*')) if (src / k).is_dir() else []:
            print('image', cand)
    print(f'split {split}; operating point {t:g}/{e:g}')


if __name__ == '__main__':
    main()
