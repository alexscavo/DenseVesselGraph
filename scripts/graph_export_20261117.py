#!/usr/bin/env python3
"""Final predicted graphs as B-spline graphs, one per patch (17 Nov 2026).

The evaluation rows (`*-validation-rows.pkl`) are a cache of every candidate with its score, for threshold choice and
decoding studies. This module writes what the model actually predicts at the run's thresholds, as a portable file:
JSON Lines, one patch per line, format 'densevesselgraph-bspline/1':

  {"format": "densevesselgraph-bspline/1", "run": ..., "sample_id": ...,
   "units": "mm", "frame": "patch (origin at patch corner)", "voxel_to_mm": [[3x3]],
   "thresholds": {"node": ..., "edge": ...},
   "nodes": [{"id": 0, "xyz": [x, y, z], "score": s}, ...],
   "edges": [{"u": 0, "v": 3, "score": p,
              "spline": {"degree": 3, "knots": [0,0,0,0, ..., 1,1,1,1], "controls": [[x, y, z], ...]}}, ...]}

Content: the kept nodes (score >= node threshold), including those left without an edge, and the kept edges
(P(edge) >= edge threshold, both nodes kept), exactly the graph that the metrics score. Each edge is the model's
clamped uniform cubic B-spline after compression (8 / 16 / 24 controls), oriented u -> v; its first and last controls
are the node positions. Evaluate it with scipy: BSpline(knots, controls, 3)(np.linspace(0, 1, n)).
Coordinates: mm in the patch frame (origin at the patch corner; voxel coordinates = xyz @ inv(voxel_to_mm).T).

The controls are recovered from the 64 saved curve samples: the samples are basis(K) @ controls at u = linspace(0, 1, 64)
with the model's own basis (models/spline.cubic_basis), so a least-squares solve returns them exactly (float error).
Every written edge is checked against the curve the metrics use.

usage (existing runs, CPU): graph_export_20261117.py <plan entry> <run> [--rows final-v2-nms5-flipavg-edges]
Writes <run dir>/<rows>-validation-graphs.jsonl next to the rows.
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from models.spline import cubic_basis  # noqa: E402

FORMAT = 'densevesselgraph-bspline/1'
SIZE = 64
CHECK_TOL_MM = 1e-3
_BASIS = {}


def basis(K):
    if K not in _BASIS:
        B = cubic_basis(K, 64)[0].numpy()
        _BASIS[K] = (B, np.linalg.pinv(B))
    return _BASIS[K]


def knots(K):
    return [0.0] * 4 + [i / (K - 3) for i in range(1, K - 3)] + [1.0] * 4


def patch_graph(row, node_t, edge_t, metric, run, sample_id=None):
    """Final graph of one evaluation row. metric: 3x3 mapping the row's normalised coordinates to mm (the `metric`
    of the patch's GT cache)."""
    metric = np.asarray(metric, float)
    keep = np.flatnonzero(row['node_scores'] >= node_t)
    index = {int(k): i for i, k in enumerate(keep)}
    nodes_mm = row['nodes'] @ metric.T
    doc = dict(format=FORMAT, run=run, sample_id=sample_id or row.get('sample_id'), units='mm', frame='patch (origin at patch corner)',
               voxel_to_mm=(metric / SIZE).tolist(), thresholds=dict(node=float(node_t), edge=float(edge_t)),
               nodes=[dict(id=index[int(k)], xyz=nodes_mm[k].tolist(), score=float(row['node_scores'][k])) for k in keep], edges=[])
    worst = 0.0
    if row['edge_scores'] is not None and len(row['pairs']):
        ic = row.get('interior_compressed')
        for k, (a, b) in enumerate(row['pairs']):
            a, b = int(a), int(b)
            if a not in index or b not in index or row['edge_scores'][k] < edge_t:
                continue
            K = int(ic[k]) + 2 if ic is not None else 24
            B, pinv = basis(K)
            Y = np.asarray(row['curves'][k], float)  # normalised, oriented a -> b
            C = pinv @ Y
            C[0], C[-1] = row['nodes'][a], row['nodes'][b]  # the scored curve also ends at the node positions
            ref = np.concatenate([row['nodes'][a][None], Y[1:-1], row['nodes'][b][None]]) @ metric.T
            Cmm = C @ metric.T
            worst = max(worst, float(np.abs(B[1:-1] @ Cmm - ref[1:-1]).max()))
            doc['edges'].append(dict(u=index[a], v=index[b], score=float(row['edge_scores'][k]),
                                     spline=dict(degree=3, knots=knots(K), controls=Cmm.tolist())))
    return doc, worst


def write_patch_graphs(rows, node_t, edge_t, path, run, metric_of=None):
    """Write the final graphs of `rows` to `path` (JSON Lines). metric_of(row) -> 3x3; default: the GT cache's metric."""
    def default_metric(row):
        with np.load(row['cache']) as z:
            return z['metric']
    metric_of = metric_of or default_metric
    worst, n_nodes, n_edges = 0.0, 0, 0
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w') as f:
        for row in rows:
            doc, w = patch_graph(row, node_t, edge_t, metric_of(row), run)
            worst = max(worst, w)
            n_nodes += len(doc['nodes'])
            n_edges += len(doc['edges'])
            f.write(json.dumps(doc, separators=(',', ':')) + '\n')
    if worst > CHECK_TOL_MM:
        raise ValueError(f'exported splines differ from the scored curves by {worst:.2e} mm (> {CHECK_TOL_MM})')
    tmp.replace(path)
    return dict(patches=len(rows), nodes=n_nodes, edges=n_edges, max_check_error_mm=worst, path=str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--rows', default='final-v2-nms5-flipavg-edges', help='Evaluation name: <rows>.json and <rows>-validation-rows.pkl')
    a = ap.parse_args()
    d = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030' / a.entry / a.run
    final = json.loads((d / f'{a.rows}.json').read_text())
    if (final.get('passthrough') or {}).get('threshold') is not None:
        raise SystemExit('pass-through contraction changes the scored graph; export from the contracted rows instead')
    rows = pickle.loads((d / f'{a.rows}-validation-rows.pkl').read_bytes())
    info = write_patch_graphs(rows, final['thresholds']['node'], final['thresholds']['edge'], d / f'{a.rows}-validation-graphs.jsonl', a.run)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
