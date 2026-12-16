#!/usr/bin/env python3
"""Paired comparison of stitchers on the same model output (30 Nov 2026, login node: reads saved scores only).

Inputs: results files of `stitch_volume_20261112.py --rows-dir ... --grid {overlap|tile0}` (per-subject cleaned scores
per configuration). Every configuration is compared with the reference ('overlap | core, hungarian 2 mm', the current
stitcher's polyline version) by subject-paired bootstrap (2000 resamples) of pooled scores; 'higher' = volumes where the
configuration's per-volume value is higher.
usage: compare_stitchers_20261130.py RESULT.json [RESULT.json ...] --out FILE
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from stitch_volume_20261112 import pooled  # noqa: E402

KEYS = ['node_precision', 'node_recall', 'node_f1', 'edge_precision', 'edge_recall', 'edge_f1', 'centreline_precision', 'centreline_recall',
        'beta0_abs_error', 'beta1_abs_error', 'nodes_per_volume', 'edges_per_volume']
REF = 'overlap | core, hungarian 2 mm'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    per, patients = {}, None
    for f in a.results:
        d = json.loads(f.read_text())
        ps = sorted(d['per_subject'])
        patients = patients or ps
        assert ps == patients, (f, ps, patients)
        for p in ps:
            for key, sc in d['per_subject'][p].items():
                source, name, stage = key.split(' | ')
                if stage == 'cleaned':
                    per.setdefault(f"{d['grid']} | {name}", {})[p] = sc
    assert REF in per, f'{REF} missing: run the overlap grid too'
    rng = np.random.default_rng(261130)
    idxs = [rng.integers(len(patients), size=len(patients)) for _ in range(2000)]
    val = lambda c, idx: pooled([per[c][patients[i]] for i in idx])  # noqa: E731
    out = dict(definition=__doc__, reference=REF, patients=patients, pooled={c: val(c, range(len(patients))) for c in per}, minus_reference={})
    for c in per:
        base = {k: out['pooled'][c][k] - out['pooled'][REF][k] for k in KEYS}
        boot = {k: [] for k in KEYS}
        for idx in idxs:
            x, y = val(c, idx), val(REF, idx)
            for k in KEYS:
                boot[k].append(x[k] - y[k])
        higher = {k: sum(val(c, [i])[k] > val(REF, [i])[k] for i in range(len(patients))) for k in KEYS}
        out['minus_reference'][c] = {k: dict(point=base[k], ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))],
                                             higher=int(higher[k])) for k in KEYS}
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for c, r in out['pooled'].items():
        d = out['minus_reference'][c]
        print(f"{c}: node F1 {r['node_f1']:.3f} edge P/R/F1 {r['edge_precision']:.3f}/{r['edge_recall']:.3f}/{r['edge_f1']:.3f} cl P/R "
              f"{r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f}"
              + ('' if c == REF else f"  | edge F1 {d['edge_f1']['point']:+.3f} [{d['edge_f1']['ci95'][0]:+.3f}, {d['edge_f1']['ci95'][1]:+.3f}] "
                                    f"({d['edge_f1']['higher']}/{len(patients)})"))


if __name__ == '__main__':
    main()
