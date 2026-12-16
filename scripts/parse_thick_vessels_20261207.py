#!/usr/bin/env python3
"""Does fuse-and-decode miss the thick PARSE vessels? (7 Dec 2026, CPU, validation only, diagnostic: nothing chosen.)

User question: the big central vessel joining the two lungs is never predicted; is it because it is bigger than the
patch (64^3 voxels at 0.5 mm = 32 mm)?
Per validation volume: the raw GT tree (Trexplorer's centrelines, per-point radius in mm, vessel_graph_tool
import_source, no simplification) sampled every 0.5 mm; the frozen fuse-and-decode prediction (densevesselgraph/2
export, the model's own splines) sampled every 0.25 mm. For each GT sample: distance to the nearest predicted sample,
and the averaged centreline probability the decoder saved (<subject>-centreline.npz, p*255) at its voxel.
Pooled over volumes, by GT radius bin: GT length, share covered within 1.5 mm (the scorer's tolerance) and within
max(1.5 mm, radius) (inside the vessel), share where the map >= 0.5 (the decoder's TAU), and the map median.
usage: parse_thick_vessels_20261207.py --out JSON [--fd DIR --map-root DIR]  (test 2: the 1 mm decode and its resampled seg grid)
"""
import argparse
import json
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
BINS = [0, 1, 2, 3, 5, 8, 100]


def samples(g, spacing, radii=False):
    pts, rad = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, spacing)
        pts.append(c)
        if radii:
            r = g.curve_radii(i, spacing)
            rad.append(np.full(len(c), np.nan) if r is None else r)
    return np.concatenate(pts), (np.concatenate(rad) if radii else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--fd', type=Path, default=FD, help='fuse-and-decode split folder with decode/ and export/')
    ap.add_argument('--map-root', type=Path, default=SRC, help='folder whose seg/<subject>.nii.gz defines the grid of the saved map')
    a = ap.parse_args()
    rows = []
    for s in sorted(json.loads(SELECT.read_text())['val_patients']):
        seg = SRC / 'seg' / f'{s}.nii.gz'
        gt = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / s, image=seg))
        pred = VT.load(a.fd / 'export' / f'PARSE-simp2-{s}.json')
        q, r = samples(gt, 0.5, radii=True)
        p, _ = samples(pred, 0.25)
        d = cKDTree(p).query(q)[0]
        img = nib.load(str(a.map_root / 'seg' / f'{s}.nii.gz'))
        cl = np.load(a.fd / 'decode' / f'{s}-centreline.npz')
        cl = cl[cl.files[0]]
        assert cl.shape == img.shape, (cl.shape, img.shape)
        inv = np.linalg.inv(img.affine)
        v = np.clip(np.rint(q @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.asarray(cl.shape) - 1)
        m = cl[tuple(v.T)] / 255.0
        rows.append((s, r, d, m))
        print(s, len(q), 'GT samples; radius max %.1f mm' % np.nanmax(r), flush=True)
    r = np.concatenate([x[1] for x in rows]); d = np.concatenate([x[2] for x in rows]); m = np.concatenate([x[3] for x in rows])
    res = dict(definition=__doc__, patch_mm=32.0, bins=[])
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        k = (r >= lo) & (r < hi)
        if not k.any():
            continue
        b = dict(radius_mm=[lo, hi], gt_length_mm=float(k.sum() * 0.5), share_of_gt_length=float(k.mean()),
                 covered_1p5mm=float((d[k] <= 1.5).mean()), covered_within_radius=float((d[k] <= np.maximum(1.5, r[k])).mean()),
                 map_ge_0p5=float((m[k] >= 0.5).mean()), map_median=float(np.median(m[k])),
                 volumes_with_any=int(sum(((x[1] >= lo) & (x[1] < hi)).any() for x in rows)))
        res['bins'].append(b)
        print('radius %3g-%3g mm: GT %7.0f mm (%4.1f%%) | covered <=1.5 mm %.3f, <= radius %.3f | map>=0.5 %.3f (median %.2f) | volumes %d'
              % (lo, hi, b['gt_length_mm'], 100 * b['share_of_gt_length'], b['covered_1p5mm'], b['covered_within_radius'], b['map_ge_0p5'], b['map_median'], b['volumes_with_any']), flush=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
