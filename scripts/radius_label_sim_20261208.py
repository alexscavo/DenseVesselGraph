#!/usr/bin/env python3
"""Radius label floor by simulation (9 Dec 2026; docs/research/radius_20261208.md "Is the label the limit?").

Question: how far is a mask-derived radius label (PARSE: Kimimaro = Euclidean distance from a skeleton voxel to the
nearest background voxel of the binary segmentation, 0.5 mm voxels) from the true radius of the vessel, even with a
PERFECT segmentation? That spread is error no image model can remove when scored against such labels.

Simulation: straight tube of true radius r (log-uniform 0.25-8 mm), random direction, random sub-voxel axis offset;
binary mask = voxel centres within r of the axis (the ideal segmentation); label = EDT of the mask (mm, background
voxel centres) at the skeleton voxel, taken as the voxel of largest EDT within 1 voxel of each axis sample (as a
medial-axis skeleton picks the ridge of the distance field). Optional --threshold-jitter s: the segmentation boundary
is placed at r + N(0, s) mm per tube (an annotator / threshold offset), a second, larger source of label noise.

Reported by true-radius bin (the bins of radius_head_20261208.py): label - truth bias and MAE, relative MAE, and the
spread of the label around its own median at fixed truth (best any predictor can do, even one that knows the truth
but not the sub-voxel geometry); also the share of labels at exactly 0.5 mm (one-voxel vessels).
usage: radius_label_sim_20261208.py --out JSON [--n 4000] [--threshold-jitter 0.0]
"""
import argparse
import json

import numpy as np
from scipy import ndimage

VOX = 0.5  # mm
BINS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf)


def one_tube(rng, r, jitter):
    rb = max(r + rng.normal(0, jitter), 0.05) if jitter else r
    n = int(np.ceil(2 * (rb + 3) / VOX)) + 8
    n = max(n, 24)
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    c = (n - 1) / 2 + rng.uniform(-0.5, 0.5, 3)  # axis through c (voxel units), random sub-voxel offset
    g = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1).astype(np.float32) - c
    dist = np.linalg.norm(g - (g @ d)[..., None] * d, axis=-1) * VOX  # mm to the axis
    mask = dist <= rb
    if not mask.any():
        return None
    edt = ndimage.distance_transform_edt(mask, sampling=VOX)  # mm to the nearest background voxel centre
    labels = []
    for s in np.linspace(-n / 6, n / 6, 9):  # axis samples away from the box faces
        p = c + s * d
        lo, hi = np.floor(p - 1).astype(int), np.ceil(p + 1).astype(int) + 1
        if (lo < 0).any() or (hi > n).any():
            continue
        win = edt[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        labels.append(float(win.max()))
    return labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=4000)
    p.add_argument('--threshold-jitter', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    R, L = [], []
    for _ in range(a.n):
        r = float(np.exp(rng.uniform(np.log(0.25), np.log(8.0))))
        lab = one_tube(rng, r, a.threshold_jitter)
        if lab:
            R += [r] * len(lab); L += lab
    R, L = np.array(R), np.array(L)
    out = dict(n_tubes=a.n, samples=len(R), threshold_jitter_mm=a.threshold_jitter, voxel_mm=VOX, bins=[])
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (R >= lo) & (R < hi)
        if m.sum() < 20:
            continue
        r, l = R[m], L[m]
        # spread at fixed truth: residual around a running median of label vs truth (20 quantile sub-bins)
        q = np.quantile(r, np.linspace(0, 1, 21)); idx = np.clip(np.digitize(r, q[1:-1]), 0, 19)
        med = np.array([np.median(l[idx == k]) if (idx == k).any() else np.nan for k in range(20)])[idx]
        out['bins'].append(dict(true_mm=f'{lo}-{hi}', samples=int(m.sum()), bias_mm=float((l - r).mean()),
                                mae_mm=float(np.abs(l - r).mean()), rel=float((np.abs(l - r) / r).mean()),
                                spread_mae_mm=float(np.abs(l - med).mean()), spread_rel=float((np.abs(l - med) / r).mean()),
                                share_label_0p5=float((np.abs(l - 0.5) < 1e-6).mean())))
    out['all_share_label_0p5_of_labels_below_2mm'] = float((np.abs(L[L < 2] - 0.5) < 1e-6).mean())
    print(json.dumps(out, indent=1))
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
