#!/usr/bin/env python3
"""Test 1 (7 Dec 2026, CPU, training data only): did the model see thick PARSE vessels during training?

For every patch of the PARSE-simp2 training list (plan train_ids; 64^3 voxels at 0.5 mm = 32 mm, start from
patch_index.csv of the original cache), the raw GT tree of its volume (Trexplorer centrelines, per-point radius in mm,
vessel_graph_tool.import_source) sampled every 0.5 mm; a sample belongs to the patch when its voxel lies in
[start, start + 64). Reported by radius bin: training patches containing any such GT, GT length inside training patches
(a sample counted once per patch that contains it, i.e. what the model saw), and the same for the whole training
volumes (each sample once). Also, for samples of radius >= 8 mm: the share whose patch also contains a vessel wall,
i.e. the patch is not entirely inside that vessel (any voxel outside the artery mask within the patch).
usage: parse_thick_training_patches_20261207.py --out JSON
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import vessel_graph_tool as VT  # noqa: E402
import nibabel as nib  # noqa: E402

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
CACHE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/transfer_splines_k8_loops_20261128')
BINS = [0, 1, 2, 3, 5, 8, 100]
SIZE = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(PLAN.read_text())['datasets']['PARSE-simp2']
    train = set(plan['train_ids'])
    index = [r for r in csv.DictReader((CACHE / 'patch_index.csv').open()) if r['sample_id'] in train]
    by_vol = defaultdict(list)
    for r in index:
        by_vol[r['patient_id']].append(np.array([int(r['start_d']), int(r['start_h']), int(r['start_w'])]))
    nb = len(BINS) - 1
    patches_with = np.zeros(nb, int)
    seen_mm = np.zeros(nb)
    volume_mm = np.zeros(nb)
    thick_with_wall = [0, 0]
    for n, (pid, starts) in enumerate(sorted(by_vol.items())):
        seg_path = SRC / 'seg' / f'{pid}.nii.gz'
        g = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / pid, image=seg_path))
        q, r = [], []
        for i in range(len(g.edges)):
            c = g.curve(i, 0.5)
            rr = g.curve_radii(i, 0.5)
            q.append(c)
            r.append(np.full(len(c), np.nan) if rr is None else rr)
        q, r = np.concatenate(q), np.concatenate(r)
        img = nib.load(str(seg_path))
        inv = np.linalg.inv(img.affine)
        v = np.rint(q @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        b = np.clip(np.digitize(r, BINS) - 1, 0, nb - 1)
        ok = np.isfinite(r)
        volume_mm += np.bincount(b[ok], minlength=nb) * 0.5
        mask = None
        for s in starts:
            inside = ok & np.all((v >= s) & (v < s + SIZE), axis=1)
            if not inside.any():
                continue
            cnt = np.bincount(b[inside], minlength=nb)
            patches_with += cnt > 0
            seen_mm += cnt * 0.5
            if cnt[-1]:
                if mask is None:
                    mask = np.asarray(img.dataobj, dtype=np.uint8) > 0
                sl = tuple(slice(int(x), int(x) + SIZE) for x in s)
                wall = not mask[sl].all()
                thick_with_wall[0] += int(cnt[-1]) * wall
                thick_with_wall[1] += int(cnt[-1])
        print(f'{n + 1}/{len(by_vol)} {pid}: {len(starts)} training patches', flush=True)
    res = dict(definition=__doc__, training_patches=len(index), training_volumes=len(by_vol), bins=[])
    for k in range(nb):
        res['bins'].append(dict(radius_mm=BINS[k:k + 2], training_patches_with=int(patches_with[k]),
                                share_of_training_patches=float(patches_with[k] / len(index)),
                                gt_mm_seen_in_patches=float(seen_mm[k]), gt_mm_in_training_volumes=float(volume_mm[k]),
                                share_of_training_volume_gt=float(volume_mm[k] / volume_mm.sum())))
        x = res['bins'][-1]
        print(f'radius {BINS[k]:>3}-{BINS[k + 1]:<3} mm: {x["training_patches_with"]:5d} patches ({100 * x["share_of_training_patches"]:.1f}%), '
              f'GT seen {x["gt_mm_seen_in_patches"]:9.0f} mm, GT in training volumes {x["gt_mm_in_training_volumes"]:8.0f} mm '
              f'({100 * x["share_of_training_volume_gt"]:.1f}%)', flush=True)
    res['radius_ge_8mm_samples_in_patches_with_a_wall'] = thick_with_wall
    print('radius >= 8 mm samples whose patch contains non-artery voxels (a wall visible):', thick_with_wall, flush=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
