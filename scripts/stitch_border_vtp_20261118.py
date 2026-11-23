#!/usr/bin/env python3
"""One subject stitched with border-node matching (the Vesselmerger rule), as a .vtp for 3D Slicer (18 Nov 2026, CPU).

For a side-by-side look with the core-stitched graph written by vessel_graph_tool.py from the spline export.
Border method = 'face, hungarian 2 mm' of stitch_volume_20261112 on the zero-overlap grid (tile0): patches do not
overlap; nodes the model detects within 3 voxels of a shared face are matched one-to-one (<= 2 mm) and merged; then the
same 2 mm cleaning. Edges are the stitcher's polylines (the 64 saved curve samples), not B-splines: the border method
has no spline version.
Coordinates: scanner coordinates of --image (RAS from the NIfTI affine; --lps flips x and y, as vessel_graph_tool.py).
Also prints the volume scores of this subject for the border method and for the core method (overlap grid, polyline
stitcher), against the same volume GT.
usage: stitch_border_vtp_20261118.py <entry> <run> <patient> --rows-tag nms5-flipavg-edges --image SEG.nii.gz --out X.vtp [--lps]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_volume_20261112 as S  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402
from vessel_graph_tool import write_vtp  # noqa: E402


def stitched(rows_dir, grid, patient, cfg):
    meta = S.load_meta(rows_dir / grid)[patient]
    node_t, edge_t = meta['decoding']['record_thresholds']['node'], meta['decoding']['record_thresholds']['edge']
    patches = S.rows_patches(rows_dir / grid / f'{patient}-node{node_t:g}.pkl', node_t, edge_t)
    g, st = S.stitch_rows(patches, meta, grid, np.asarray(meta['A']), cfg)
    simplify(g, 2.0)
    return g.graph(), np.asarray(meta['A']), meta['decoding'], st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('patient')
    ap.add_argument('--rows-tag', default='nms5-flipavg-edges')
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--lps', action='store_true')
    a = ap.parse_args()
    import nibabel as nib
    rows_dir = Path(S.DUMP) / 'rows' / f'{a.entry}-{a.run}-{a.rows_tag}'
    (nodes, edges), A, dec, st = stitched(rows_dir, 'tile0', a.patient, S.FACE)
    aff = nib.load(str(a.image)).affine
    if not np.allclose(A, aff[:3, :3], atol=1e-4):
        raise SystemExit('image affine differs from the grid affine')
    F = np.diag([-1., -1., 1.]) if a.lps else np.eye(3)
    world = lambda p: (np.asarray(p) + aff[:3, 3]) @ F.T  # graph mm = voxel @ A.T, so scanner = mm + offset  # noqa: E731
    pts, lines = [world(p) for p in nodes], []
    deg = np.zeros(len(nodes), int)
    for u, v, poly in edges:
        deg[u] += 1
        deg[v] += 1
        ids = [u]
        for q in poly[1:-1]:
            pts.append(world(q))
            ids.append(len(pts) - 1)
        ids.append(v)
        lines.append(ids)
    nv = len(nodes)
    length = [float(np.linalg.norm(np.diff(np.asarray(p), axis=0), axis=1).sum()) for _, _, p in edges]
    write_vtp(a.out, np.asarray(pts), lines, verts=list(range(nv)),
              point_data=dict(is_node=([1] * nv + [0] * (len(pts) - nv), 'Int32'), degree=(list(deg) + [2] * (len(pts) - nv), 'Int32')),
              cell_data=dict(edge_id=(np.r_[[-1] * nv, np.arange(len(edges))], 'Int32'), length_mm=(np.r_[[0.0] * nv, length],)),
              frame='scanner LPS (mm)' if a.lps else 'scanner RAS (mm)')
    print(f'wrote {a.out}: {len(nodes)} nodes, {len(edges)} edges (border stitching, tile0 grid, decoding {dec})')

    # scores of this subject, both methods, same volume GT
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    gt, _ = S.volume_gt(source_root, a.patient, 2.0)
    core, *_ = stitched(rows_dir, 'overlap', a.patient, dict(mode='core', tol=2.0, direction_penalty=0.0, greedy=False))
    for name, graph in (('border (tile0, face nodes)', (nodes, edges)), ('core (overlap, cut points)', core)):
        r = S.pooled([S.score(graph, gt)])
        print(f"{name}: nodes {len(graph[0])} edges {len(graph[1])} | node F1 {r['node_f1']:.3f} edge F1 {r['edge_f1']:.3f} "
              f"| centreline P/R {r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} | components {r['beta0_per_volume']:.0f} "
              f"(GT {r['gt_beta0_per_volume']:.0f}) loops {r['beta1_per_volume']:.0f} (GT {r['gt_beta1_per_volume']:.0f})")


if __name__ == '__main__':
    main()
