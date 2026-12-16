#!/usr/bin/env python3
"""Schematic of fuse-and-decode in 4 steps (7 Dec 2026). Drawn shapes on a made-up vessel tree; no data.
usage: plot_fuse_decode_schematic_20261207.py OUT.png"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch


def bez(p0, p1, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0) + 2 * (1 - t) * t * np.asarray(p1) + t ** 2 * np.asarray(p2)


N = dict(R=(5.0, 0.6), J1=(5.1, 4.4), L=(2.2, 8.4), J2=(7.0, 6.3), E1=(6.0, 9.4), E2=(9.3, 8.4), S=(2.4, 3.2), S2=(1.4, 1.6))
B = {('R', 'J1'): bez(N['R'], (4.8, 2.5), N['J1']), ('J1', 'L'): bez(N['J1'], (3.4, 5.4), N['L']),
     ('J1', 'J2'): bez(N['J1'], (6.3, 4.9), N['J2']), ('J2', 'E1'): bez(N['J2'], (6.2, 7.8), N['E1']),
     ('J2', 'E2'): bez(N['J2'], (8.4, 6.9), N['E2']), ('S2', 'S'): bez(N['S2'], (1.6, 2.6), N['S'])}
BR = bez(N['S'], (3.8, 3.3), (5.0, 3.7))  # weak bridge in the map: why S-J1 becomes a candidate
COL = dict(R='#6aa9e9', J1='#1f6fc4', L='#9cc8f2', J2='#2f8f83', E1='#7fc8bb', E2='#b3d98a', S='#c9a0dc', S2='#e2c6ee')
BLUE, INK, MUTED, BG = '#2a7de1', '#1a1a1a', '#6b6b6b', '#f4f5f7'


def scan(a, alpha=1.0):
    for k, c in B.items():
        w = 9 if k == ('R', 'J1') else 6
        a.plot(*c.T, color='#b9bec7', lw=w, solid_capstyle='round', alpha=alpha, zorder=1)


def frame(a, title, text):
    a.set_xlim(0, 10.4); a.set_ylim(-0.2, 10.2); a.set_aspect('equal'); a.axis('off')
    a.add_patch(FancyBboxPatch((0.05, -0.1), 10.25, 10.2, boxstyle='round,pad=0,rounding_size=0.4', fc=BG, ec='none', zorder=0))
    a.set_title(title, loc='left', fontsize=14, fontweight='bold', color=INK, pad=8)
    a.text(0.0, -0.05, text, transform=a.transAxes, va='top', ha='left', fontsize=10.5, color='#333333', linespacing=1.4)


def node(a, k, z=6):
    a.plot(*N[k], 'o', ms=9, mfc='white', mec=INK, mew=1.6, zorder=z)


fig, ax = plt.subplots(1, 4, figsize=(17, 5.9), dpi=150)

# 1 windows
a = ax[0]; scan(a)
for (x, y), c in zip([(0.35, 0.15), (4.45, 0.15), (0.35, 4.25), (4.45, 4.25)], ['#2a7de1', '#2f8f83', '#2f8f83', '#2a7de1']):
    a.add_patch(Rectangle((x, y), 5.6, 5.6, fc=c, alpha=0.06, ec='none', zorder=2))
    a.add_patch(Rectangle((x, y), 5.6, 5.6, fill=False, ec=c, lw=1.8, alpha=0.9, zorder=3))
frame(a, '1  Predict per window', 'The trained patch model runs on\noverlapping windows of the scan.\nEach window gives a node heatmap,\na centreline map and features.')

# 2 fuse
a = ax[1]; scan(a, 0.35)
for k, c in B.items():
    for w, al in ((16, 0.12), (10, 0.25), (5, 0.55)):
        a.plot(*c.T, color=BLUE, lw=w, alpha=al, solid_capstyle='round', zorder=2)
a.plot(*BR.T, color=BLUE, lw=3, alpha=0.3, solid_capstyle='round', zorder=2)
for k in N:
    for r, al in ((0.75, 0.18), (0.45, 0.35), (0.22, 0.8)):
        a.add_patch(plt.Circle(N[k], r, color='#f0a030', alpha=al, zorder=4, lw=0))
frame(a, '2  Fuse', 'Overlapping outputs are averaged\ninto whole-volume maps\n(blue = centreline, orange = node heat):\nno seams between windows.')

# 3 nodes + regions + candidates
a = ax[2]
for (u, v), c in B.items():
    h = len(c) // 2
    a.plot(*c[:h + 1].T, color=COL[u], lw=9, solid_capstyle='butt', zorder=2)
    a.plot(*c[h:].T, color=COL[v], lw=9, solid_capstyle='butt', zorder=2)
h = len(BR) // 2
a.plot(*BR[:h + 1].T, color=COL['S'], lw=4, solid_capstyle='butt', zorder=2)
a.plot(*BR[h:].T, color=COL['J1'], lw=4, solid_capstyle='butt', zorder=2)
pairs = [('R', 'J1'), ('J1', 'L'), ('J1', 'J2'), ('J2', 'E1'), ('J2', 'E2'), ('S', 'J1'), ('S2', 'S')]
for u, v in pairs:
    p, q = np.asarray(N[u]), np.asarray(N[v])
    a.plot([p[0], q[0]], [p[1], q[1]], ls=(0, (3, 2.5)), color=INK, lw=1.3, zorder=5)
for k in N:
    node(a, k)
a.annotate('regions touch\n→ candidate', xy=tuple(BR[len(BR) // 2]), xytext=(0.5, 5.6), fontsize=9, color=MUTED,
           arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
frame(a, '3  Nodes + candidate links', 'Nodes = heatmap peaks, found once.\nThe centreline map is split into one\nregion per node (colours); nodes whose\nregions touch become candidates (dashed).')

# 4 decode
a = ax[3]; scan(a, 0.35)
keep = [('R', 'J1', 0.97), ('J1', 'L', 0.93), ('J1', 'J2', 0.95), ('J2', 'E1', 0.88), ('J2', 'E2', 0.91), ('S2', 'S', 0.81)]
for u, v, s in keep:
    a.plot(*B[(u, v)].T, color=BLUE, lw=2.6, zorder=3)
p, q = np.asarray(N['S']), np.asarray(N['J1'])
a.plot([p[0], q[0]], [p[1], q[1]], ls=(0, (3, 2.5)), color='#c0392b', lw=1.3, alpha=0.8, zorder=3)
m = (p + q) / 2
a.text(*m, '×', color='#c0392b', fontsize=16, ha='center', va='center', zorder=6)
a.text(m[0] - 0.2, m[1] - 0.75, 'P = 0.12\nrejected', color='#c0392b', fontsize=9, ha='center', va='top')
a.text(6.75, 4.75, 'P = 0.95', color=BLUE, fontsize=9, ha='left', va='center')
for k in N:
    node(a, k)
frame(a, '4  Keep edges, draw curves', 'The edge head scores each candidate\n(keep if P(edge) ≥ threshold); the\ngeometry head draws each kept edge\nas a B-spline → the final graph.')

for i in range(3):
    fig.text(0.258 + i * 0.2445, 0.56, '→', fontsize=28, color='#9a9a9a', ha='center', va='center')
fig.suptitle('Fuse-and-decode: the frozen patch model, decoded once on the whole volume (no new training)',
             fontsize=14.5, x=0.012, ha='left', y=0.985, color=INK)
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.21, wspace=0.1)
fig.savefig(sys.argv[1], facecolor='white')
print(sys.argv[1])
