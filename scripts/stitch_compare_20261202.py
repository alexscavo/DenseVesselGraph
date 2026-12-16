#!/usr/bin/env python3
"""Paired comparison of the 2 Dec stitching methods on the 8 validation volumes (CPU, login node: reads the outputs of
scripts/stitch_select_20261202.py, recomputes nothing). Each method was scored at its own operating point chosen on the
24 training volumes; every output also holds the current pipeline (current stitcher, 0.30 / 0.80) on the same volumes.
Reports each method's pooled scores and its paired difference [95% CI, 2000 resamples over volumes] against the
re-chosen baseline and against the current pipeline.
usage: stitch_compare_20261202.py --out FILE JSON...   (the first JSON is the re-chosen baseline)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('jsons', type=Path, nargs='+')
a = ap.parse_args()
docs = [json.loads(p.read_text()) for p in a.jsons]
pts = docs[0]['val_patients']
assert all(d['val_patients'] == pts for d in docs), 'different validation volumes'
per = {p: {'current': docs[0]['per_volume'][p]['current']} for p in pts}
names = []
for d in docs:
    name = d.get('name') or d['arm']
    names.append(name)
    for p in pts:
        per[p][name] = d['per_volume'][p]['arm']
        cur = d['per_volume'][p]['current']['score']
        assert cur == per[p]['current']['score'], f'{name}: current pipeline differs on {p}'
pooled = {n: M.summary(per, n, range(len(pts))) for n in ['current'] + names}
comp = {f'{n}-{names[0]}': M.paired(per, n, names[0]) for n in names[1:]}
comp.update({f'{n}-current': M.paired(per, n, 'current') for n in names})
chosen = {(d.get('name') or d['arm']): d['chosen'] for d in docs}
a.out.write_text(json.dumps(dict(definition=__doc__, inputs=[str(p) for p in a.jsons], chosen=chosen, val_patients=pts, pooled=pooled,
                                 paired=comp), indent=1, default=float) + '\n')
keys = ['edge_f1', 'node_f1', 'edge_precision', 'edge_recall', 'centreline_precision', 'centreline_recall', 'beta0_abs_error',
        'beta1_abs_error', 'largest_piece_share', 'apls']
print('method (operating point) | ' + ' | '.join(keys))
for n in ['current'] + names:
    op = '0.3/0.8' if n == 'current' else '/'.join(f'{x:g}' for x in chosen[n])
    print(f'{n} ({op}) | ' + ' | '.join(f'{pooled[n][k]:.3f}' if 'error' not in k else f'{pooled[n][k]:.1f}' for k in keys))
for name, c in comp.items():
    print(name, ' '.join(f"{k} {c[k]['point']:+.3f} [{c[k]['ci95'][0]:+.3f}, {c[k]['ci95'][1]:+.3f}] ({c[k]['higher']}/{len(pts)})" for k in keys))
