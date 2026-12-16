#!/usr/bin/env python3
"""Plots for radius_maps_20261209.py (9 Dec 2026): sdf_maps.png, radius_points.png, accuracy.png in DIR.
usage: radius_maps_plot_20261209.py DIR"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa: E402

D = Path(sys.argv[1])
INK, MUTED = '#191919', '#6b6b6b'
DIV = LinearSegmentedColormap.from_list('div', ['#0f4a96', '#338ced', '#efefef', '#ec4647', '#a31f20'])
SEQ = LinearSegmentedColormap.from_list('seq', ['#cce3fd', '#6aabf1', '#257de0', '#1757ac', '#0a3570'])
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.edgecolor': MUTED, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
names = [n for n in ('thick', 'medium', 'thin') if (D / f'patch_{n}.npz').exists()]
P = {n: np.load(D / f'patch_{n}.npz') for n in names}

# 1. SDF maps on the slice through the largest-radius GT point
fig, axes = plt.subplots(len(names), 4, figsize=(11, 2.9 * len(names)), squeeze=False)
for r, n in enumerate(names):
    z = P[n]; vox = float(z['vox'])
    k = np.unravel_index(np.argmax(z['gt']), z['gt'].shape)
    s = int(np.clip(round(z['ref'][k][0]), 0, 63))
    rmax = float(z['gt'].max())
    lo = -max(2.0, rmax * 1.1)
    norm = TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=4.0)
    panels = [('CT', z['ct'][s], None), ('target', z['sdf_target'][s] * 8 * vox, norm),
              ('v1 (voxel-mean loss)', z['sdf_v1'][s] * 8 * vox, norm), ('v1b (balanced loss), stage 1', z['sdf_v1b'][s] * 8 * vox, norm)]
    for c, (title, img, nm) in enumerate(panels):
        ax = axes[r, c]
        if nm is None:
            ax.imshow(img, cmap='gray', origin='lower')
        else:
            im = ax.imshow(np.clip(img, lo, 4.0), cmap=DIV, norm=nm, origin='lower')
        ax.contour(z['seg'][s] > 0, levels=[0.5], colors=INK, linewidths=0.7, origin='lower')
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(title)
        if c == 0:
            ax.set_ylabel(f'{n}: max GT r {rmax:.1f} mm', color=INK)
    cb = fig.colorbar(im, ax=axes[r, 1:].tolist(), fraction=0.025, pad=0.01)
    cb.set_label('signed distance to wall (mm)\ninside < 0 < outside', fontsize=8)
fig.suptitle('Distance-to-wall (SDF) maps, validation patches. Black line = GT vessel wall', x=0.02, ha='left', fontsize=10)
fig.savefig(D / 'sdf_maps.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# 2. radius along the GT centreline (projection along axis 0)
cols = [('GT', 'gt'), ('joint head', 'joint'), ('random head (last layer reset)', 'rand_last'), ('v1b SDF read at centreline', 'v1b_read')]
fig, axes = plt.subplots(len(names), 4, figsize=(11, 2.9 * len(names)), squeeze=False)
for r, n in enumerate(names):
    z = P[n]
    mip = 1 - (z['ct'].max(0) - z['ct'].min()) / (np.ptp(z['ct']) + 1e-6)
    mip = 0.75 + 0.25 * mip  # light, recessive background
    ref = z['ref'].reshape(-1, 3)
    vmax = max(2.0, float(z['gt'].max()))
    norm = LogNorm(vmin=0.3, vmax=vmax)
    for c, (title, key) in enumerate(cols):
        ax = axes[r, c]
        ax.imshow(mip, cmap='gray', origin='lower', vmin=0, vmax=1, alpha=0.35)
        v = np.clip(z[key].reshape(-1), 0.3, None)
        o = np.argsort(v)
        sc = ax.scatter(ref[o, 2], ref[o, 1], c=v[o], cmap=SEQ, norm=norm, s=7, linewidths=0)
        ax.set_xlim(0, 63); ax.set_ylim(0, 63); ax.set_xticks([]); ax.set_yticks([])
        g = z['gt'].reshape(-1)
        if key != 'gt':
            ax.set_xlabel(f'MAE {np.abs(z[key].reshape(-1) - g).mean():.2f} mm', fontsize=8, color=INK, labelpad=2)
        if r == 0:
            ax.set_title(title)
        if c == 0:
            ax.set_ylabel(n, color=INK)
    cb = fig.colorbar(sc, ax=axes[r, :].tolist(), fraction=0.02, pad=0.01)
    t = [x for x in (0.5, 1, 2, 4, 8) if x <= vmax]
    cb.set_ticks(t); cb.set_ticklabels([f'{x:g}' for x in t]); cb.minorticks_off()
    cb.set_label('radius (mm)', fontsize=8)
fig.suptitle('Radius at each GT centreline point (projection along one axis), validation patches. MAE = mean error in this patch', x=0.02, ha='left', fontsize=10)
fig.savefig(D / 'radius_points.png', dpi=150, bbox_inches='tight')
plt.close(fig)

# 3. accuracy: trained vs randomised heads
S = np.load(D / 'scatter.npz')
rep = json.loads((D / 'random_heads.json').read_text())
heads = [('joint', 'joint head (trained)'), ('rand_last', 'random head: last layer reset'), ('rand_all', 'random head: both layers reset')]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharex=True, sharey=True)
for ax, (k, title) in zip(axes, heads):
    G, Pr = S[f'{k}_0'], np.clip(S[f'{k}_1'], 0.05, None)
    ax.scatter(G, Pr, s=2, alpha=0.12, color='#2370cd', linewidths=0)
    ax.plot([0.3, 20], [0.3, 20], color=MUTED, lw=1)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.3, 20); ax.set_ylim(0.05, 50)
    g = rep[k]['gt']
    ax.set_title(f"{title}\nMAE {g['head']['mae_mm']:.3f} mm, rel. {100 * g['head']['rel']:.0f}%")
    ax.set_xlabel('GT radius (mm)')
axes[0].set_ylabel('predicted radius (mm)')
c = rep['joint']['gt']['constant']
fig.text(0.02, -0.04, f"Validation, edges between GT nodes, length-weighted points. Grey line: prediction = GT. "
         f"Baseline, training median radius for every edge: MAE {c['mae_mm']:.3f} mm, rel. {100 * c['rel']:.0f}%.",
         fontsize=8, color=MUTED)
fig.savefig(D / 'accuracy.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('wrote', [str(D / f) for f in ('sdf_maps.png', 'radius_points.png', 'accuracy.png')])
