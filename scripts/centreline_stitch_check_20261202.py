#!/usr/bin/env python3
"""Check of scripts/centreline_stitch_20261202.py on one validation volume (2 Dec 2026, CPU; smoke, nothing chosen):
(1) arm 'current' (the split-out code path with the 2 mm rule) must give exactly the scores of
stitch_splines_20261117.stitch; (2) arms 'connect' and 'fill' at the run's own 0.30 / 0.80: scores, stitch statistics,
timing. usage: centreline_stitch_check_20261202.py --rows DIR --maps DIR [--patient ID]"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import centreline_stitch_20261202 as CL  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--rows', type=Path, required=True)
ap.add_argument('--maps', type=Path, required=True)
ap.add_argument('--patient', default='000239')
a = ap.parse_args()
plan = json.loads(S.PLAN.read_text())['datasets']['PARSE-simp2']
original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
M.CTX['source_root'] = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
meta = S.load_meta(a.rows / 'overlap')[a.patient]
gt, tree, _ = M.gt_of(a.patient)
rows = pickle.loads((a.rows / 'overlap' / f'{a.patient}-node0.3.pkl').read_bytes())
A = np.asarray(meta['A'], float)
patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, 0.3, 0.8)) for r in rows]
with np.load(a.maps / f'{a.patient}-centreline.npz') as z:
    prob = z['prob_u8']


def scored(g, spl):
    simplify(g, SS.SCALE)
    nodes, edges, _ = SS.export_graph(g, spl)
    graph = (nodes, [(x, y, p) for x, y, p, _ in edges])
    return M.evaluate(graph, gt, tree)


t = time.time()
g, spl, _ = SS.stitch(patches, meta['starts'], A)
ref = scored(g, spl)
print(f'stitch_splines.stitch: {time.time() - t:.0f} s', flush=True)
out = {}
for arm in ('current', 'connect', 'fill'):
    t = time.time()
    g, spl, st = CL.stitch(patches, meta['starts'], A, arm, prob)
    t1 = time.time()
    out[arm] = scored(g, spl)
    sc = out[arm]['score']
    f1 = lambda tp, a_, b_: 2 * tp / max(1, a_ + b_)  # noqa: E731
    print(f"{arm}: stitch {t1 - t:.0f} s; node F1 {f1(sc['node_tp'], sc['nodes'], sc['gt_nodes']):.4f} edge F1 {f1(sc['edge_tp'], sc['edges'], sc['gt_edges']):.4f} "
          f"cl P/R {sc['cl_pred_ok'] / max(1, sc['cl_pred']):.3f}/{sc['cl_gt_ok'] / max(1, sc['cl_gt']):.3f} b0 {sc['beta0']} b1 {sc['beta1']} "
          f"largest {out[arm]['largest_piece_share']:.3f}; stats {dict(st)}", flush=True)
same = out['current']['score'] == ref['score']
print(f'CHECK current arm == stitch_splines.stitch: {same}', flush=True)
if not same:
    print('reference', ref['score'], '\ncurrent', out['current']['score'])
    raise SystemExit('CHECK FAILED')
