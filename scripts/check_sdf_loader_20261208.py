#!/usr/bin/env python3
"""Radius v1 loader check (8 Dec 2026): with random quarter turns and flips, the SDF target returned in geometry['sdf']
must be negative exactly on the augmented segmentation's vessel voxels, and -8 x SDF at the GT guide points must
match guide_radius_mm / 0.5 (augmentation keeps both aligned). Exit 1 on any mismatch.
usage: check_sdf_loader_20261208.py [N patches]"""
import json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_heatmap_probe_20261030 as NHP
NHP.SDF_TARGET = True
n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
plan = json.loads((ROOT / 'experiments/multidataset_continuous/plan.json').read_text())['datasets']['PARSE-simp2-radius']
ids = plan['train_ids'][::max(1, len(plan['train_ids']) // n)][:n]
bad = vox = 0
rad = []
for flip in (False, True):
    ds = NHP.make_dataset('PARSE-simp2-radius', ids, augment=True, flip=flip)
    for i in range(len(ids)):
        imgs, segs, nodes, edges, geoms, _ = ds[i]
        seg, g = segs[0][0] > 0, geoms[0]
        bad += int(((g['sdf'] < 0) != seg).sum()); vox += int(seg.sum())
        if len(g['guides']):
            idx = (g['guides'].reshape(-1, 3) * 64).round().long().clamp(0, 63)
            v = -8 * g['sdf'][idx[:, 0], idx[:, 1], idx[:, 2]]
            rad.append(float((v - g['guide_radius_mm'].reshape(-1) / 0.5).median()))
print(json.dumps(dict(samples=2 * len(ids), vessel_voxels=vox, sign_mismatches=bad, median_radius_diff_vox=float(np.median(rad)) if rad else None)))
sys.exit(1 if bad or (rad and abs(np.median(rad)) > 0.5) else 0)
