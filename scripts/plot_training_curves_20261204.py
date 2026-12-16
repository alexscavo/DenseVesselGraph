#!/usr/bin/env python3
"""Training-loss and learning curves of the frozen runs (4 Dec 2026; user: "I'm interested in the training and
validation loss curves too"). What exists: training.jsonl = training loss terms of ONE batch every 100 updates (stage 1:
node, offset, centerline, edge, geometry_mm; stage 2: no offset term logged); learning-curve.jsonl = patch-level node /
edge F1 on the training monitor and the validation monitor at --eval-every (thresholds re-chosen on the training
monitor at each point). Validation LOSS was never logged and intermediate checkpoints were not kept.
Stage 2 steps are drawn after stage 1's (60,000 + its own step); the dotted rule is the stage boundary. Stage 1 scores
use its own decoding (16-NN candidate pairs), stage 2 the traced decoding, so a jump at the boundary is expected.
usage: plot_training_curves_20261204.py OUT_LOSS_PNG OUT_CURVE_PNG"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

O = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030'
RUNS = {'PARSE (CT pulmonary arteries)': ('PARSE-simp2', 'r1128'), 'IXI (brain TOF-MRA)': ('IXI-simp2', 'r1111')}
TRAIN, VAL, TXT, TXT2, GRID, RAW = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6', '#b6d5f8'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2})


def rows(entry, stage, run, name):
    f = O / entry / f'{"spline6" if stage == 1 else "traced"}_unet_wide_long_{run}' / name
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def run_median(y, k=9):
    y = np.asarray(y, float)
    h = k // 2
    return np.array([np.nanmedian(y[max(0, i - h):i + h + 1]) for i in range(len(y))])


TERMS = [('node', 'Node heat loss (focal)'), ('offset', 'Offset loss (L1, voxels)\nstage 1 only'), ('centerline', 'Centreline loss (BCE)'),
         ('edge', 'Edge loss (BCE)'), ('geometry_mm', 'Geometry loss (mm)')]
fig, axes = plt.subplots(len(TERMS), 2, figsize=(11, 12.5), sharex=True)
for c, (title, (entry, run)) in enumerate(RUNS.items()):
    s1, s2 = rows(entry, 1, run, 'training.jsonl'), rows(entry, 2, run, 'training.jsonl')
    last1 = s1[-1]['step']
    for i, (key, label) in enumerate(TERMS):
        ax = axes[i, c]
        for part, off in ((s1, 0), (s2, last1)):
            pts = [(r['step'] + off, r[key]) for r in part if key in r and r[key] is not None]
            if not pts:
                continue
            x, y = map(np.asarray, zip(*pts))
            ax.plot(x, y, color=RAW, lw=0.8, zorder=2)
            ax.plot(x, run_median(y), color=TRAIN, lw=2, zorder=3)
        ax.axvline(last1, color=TXT2, lw=1, ls=':', zorder=1)
        style(ax)
        if c == 0:
            ax.set_ylabel(label)
        if i == 0:
            ax.set_title(title, fontsize=11, color=TXT, loc='left')
            ax.annotate('stage 1 → stage 2', (last1, 1.0), xycoords=('data', 'axes fraction'), xytext=(-4, -12), textcoords='offset points',
                        fontsize=8.5, color=TXT2, ha='right')
    axes[-1, c].set_xlabel('update (stage 1: 60,000; stage 2: +7,500)')
from matplotlib.lines import Line2D  # noqa: E402
fig.legend([Line2D([], [], color=RAW, lw=0.8), Line2D([], [], color=TRAIN, lw=2)],
           ['training loss, one batch per point (every 100 updates)', 'running median (9 points)'], loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.995))
fig.suptitle('Training-loss curves of the frozen runs (validation loss was not logged)', y=0.962, fontsize=11.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(sys.argv[1], dpi=150)
print('saved', sys.argv[1])

METRICS = [('edge_f1', 'Edge F1 (patch level)'), ('node_f1', 'Node F1 (patch level)')]
fig, axes = plt.subplots(len(METRICS), 2, figsize=(11, 7), sharex=True)
for c, (title, (entry, run)) in enumerate(RUNS.items()):
    s1, s2 = rows(entry, 1, run, 'learning-curve.jsonl'), rows(entry, 2, run, 'learning-curve.jsonl')
    last1 = rows(entry, 1, run, 'training.jsonl')[-1]['step']
    for i, (key, label) in enumerate(METRICS):
        ax = axes[i, c]
        for part, col, mk, lab in (('train_monitor', TRAIN, 'o', 'training monitor'), ('validation_monitor', VAL, 's', 'validation monitor')):
            for seg, off in ((s1, 0), (s2, last1)):
                xs = [r['step'] + off for r in seg]
                ys = [r[part][key] for r in seg]
                ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=6, zorder=3, label=lab if off == 0 else None)
            ax.annotate(lab, (xs[-1], ys[-1]), xytext=(6, 5 if part == 'train_monitor' else -7), textcoords='offset points', va='center', fontsize=9, color=TXT)
        ax.axvline(last1, color=TXT2, lw=1, ls=':', zorder=1)
        style(ax)
        ax.set_xlim(right=last1 + 7500 + 9000)
        if c == 0:
            ax.set_ylabel(label)
        if i == 0:
            ax.set_title(title, fontsize=11, color=TXT, loc='left')
            ax.annotate('stage 1 → stage 2', (last1, 0.0), xycoords=('data', 'axes fraction'), xytext=(-4, 6), textcoords='offset points',
                        fontsize=8.5, color=TXT2, ha='right')
    axes[-1, c].set_xlabel('update (stage 1: 60,000; stage 2: +7,500)')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, ['training monitor (patches of training subjects)', 'validation monitor (patches of validation subjects)'], loc='upper center', ncol=2,
           frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle('Learning curves: patch-level F1, thresholds re-chosen on the training monitor at each point', y=0.935, fontsize=11.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(sys.argv[2], dpi=150)
print('saved', sys.argv[2])
