#!/usr/bin/env python3
"""Figure for edge_threshold_sensitivity_20261204.json (4 Dec 2026; descriptive). Columns PARSE / IXI; rows edge F1,
centreline recall (drawn vessel length), |beta1| error per volume; training (24 volumes, where the point was chosen) and
validation; dotted line = the frozen edge threshold. Palette: dataviz default slots 1-2 (validated, light mode)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
d = json.loads(src.read_text())
TRAIN, VAL, TXT, TXT2, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e6e6e6'
rows = [('edge_f1', 'Edge F1'), ('centreline_recall', 'Drawn vessel length\n(centreline recall)'), ('beta1_abs_error', 'Loop-count error\n|β₁| per volume')]
names = {'PARSE-simp2': 'PARSE (CT pulmonary arteries)', 'IXI-simp2': 'IXI (brain TOF-MRA)'}
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT, 'xtick.color': TXT2, 'ytick.color': TXT2})
fig, axes = plt.subplots(3, 2, figsize=(10, 9.5), sharex=True)
for c, (entry, r) in enumerate(d['results'].items()):
    edges = sorted(float(k) for k in r['validation'])
    chosen = r['chosen'][1]
    for i, (key, label) in enumerate(rows):
        ax = axes[i, c]
        ends = {}
        for part, col, mk, lab, n in (('training', TRAIN, 'o', 'training', r['training_volumes']), ('validation', VAL, 's', 'validation', r['validation_volumes'])):
            xs = [e for e in edges if f'{e:g}' in r[part] and key in r[part][f'{e:g}']]
            ys = [r[part][f'{e:g}'][key] for e in xs]
            ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=6, label=f'{lab} ({n} volumes)', zorder=3)
            if xs:
                ends[lab] = (xs[-1], ys[-1])
        lo, hi = ax.get_ylim()
        dy = {k: 0 for k in ends}
        if len(ends) == 2 and abs(ends['training'][1] - ends['validation'][1]) < 0.06 * (hi - lo):  # separate close end labels
            up = 'training' if ends['training'][1] >= ends['validation'][1] else 'validation'
            dy = {k: (6 if k == up else -6) for k in ends}
        for lab, (x, y) in ends.items():
            ax.annotate(lab, (x, y), xytext=(6, dy[lab]), textcoords='offset points', va='center', fontsize=9, color=TXT)
        ax.axvline(chosen, color=TXT2, lw=1, ls=':', zorder=2)
        if i == 0:
            ax.set_title(names.get(entry, entry), fontsize=11, color=TXT, loc='left')
            ax.annotate(f'chosen on training: {chosen:g}', (chosen, 0.0), xycoords=('data', 'axes fraction'), xytext=(-4, 6),
                        textcoords='offset points', fontsize=8.5, color=TXT2, ha='right')
        if c == 0:
            ax.set_ylabel(label)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0.48, 0.97)
    axes[-1, c].set_xlabel('edge threshold (node threshold frozen: %g)' % r['node_t'])
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, ['training (24 volumes)', 'validation (PARSE 8 / IXI 26 volumes)'], loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle('Fuse-and-decode: sensitivity to the edge threshold (descriptive; headline = edge-F1 maximum on training)', y=0.955, fontsize=11.5, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(dst, dpi=150)
print('saved', dst)
