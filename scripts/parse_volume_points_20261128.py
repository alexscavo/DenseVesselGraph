#!/usr/bin/env python3
"""Our stitched PARSE volume graphs scored with Trexplorer Super's own point metric, paired with Trexplorer (28 Nov 2026).

Inputs
  --export DIR  stitched B-spline graphs, one JSON per validation volume (stitch_splines_20261117.py --export; core
                stitching, Hungarian 2 mm, cleaned at 2 mm), frame = volume voxel grid scaled by voxel_to_mm;
  --trx PKL     dump of Graph-Competitors/Trexplorer-Super/jean_zay/val_compare_20261128.py: Trexplorer's predicted and
                target graphs for the 8 validation volumes (best checkpoint, test-time limits 500/500).

The metric (Trexplorer's calculate_scores, threshold 1.5 voxels): every GT point takes its nearest predicted point; a
predicted point is credited at most once ('ND' = no duplicates, the paper table: precision = credited / predicted
points, recall = credited / GT points). So the ND scores depend on how densely each side is sampled: predicted points
denser than the GT points lower the precision (more points, at most one credit per GT point), sparser ones lower the
recall. They are fair only at matched spacing. Measured on these 8 volumes (28 Nov): GT points are 1.00 voxel apart
along the centreline (median 1.00, p95 1.03), and so are Trexplorer's predicted points (mean 1.005).

Scores written
  paper      the primary comparison: our curves sampled every 1 voxel (the GT's and Trexplorer's spacing), Trexplorer's
             predictions as they are; ND precision / recall / F1 (avg_scores[1] / [3] / [5]);
  spacing    ours only, sampled every 0.5 / 1 / 2 voxels: how much the sampling alone moves the ND scores;
  length     spacing-free cross-check: GT, ours and Trexplorer's tracks all resampled every 0.25 voxel, scores with
             duplicates allowed (avg_scores[0] / [2] / [4]) = fraction of predicted centreline length within 1.5 voxels of
             the GT and fraction of GT length within 1.5 voxels of the prediction;
  topology   Betti-0 = connected components, Betti-1 = cycle rank |E| - |V| + components, errors against one tree (1, 0)
             as the paper (the paper's betti() enumerates simple cycles: equal on trees, Trexplorer's case, but it
             explodes on graphs with interlinked loops).
Check before scoring (the script stops on failure): Trexplorer's target points coincide with our own copy of the same
GT trees (PARSE2022_dvg_20261123/sources, converted on 23 Nov), max nearest-neighbour distance < 0.01 voxel.
Statistics: per volume; ours - Trexplorer paired over the 8 volumes (bootstrap over volumes, 2000 resamples, seed 261128).
Radius: our model predicts none (n/a). Validation volumes only.
Environment: the Trexplorer repo root and src/ on PYTHONPATH (its jean_zay/env.sh, or the module's python with
PYTHONPATH=<repo>:<repo>/src), run from the Trexplorer repo root.
usage: parse_volume_points_20261128.py --export DIR --trx PKL --out JSON
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import networkx as nx
import nibabel as nib
import numpy as np
import torch
from scipy.spatial import cKDTree

DVG = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DVG / 'scripts'), str(DVG)]
from vessel_graph_tool import load  # noqa: E402
from audit_synthetic_mri_grid import SourceGraph  # noqa: E402
from trxsuper.util.eval_utils import get_score_nx  # noqa: E402

SOURCES = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
PRIMARY, SENSITIVITY, DENSE = 1.0, (0.5, 1.0, 2.0), 0.25
ND = dict(precision=1, recall=3, f1=5)          # avg_scores indices, paper table (no duplicates)
DUP = dict(precision=0, recall=2, f1=4)         # duplicates allowed (spacing-free at dense sampling)


def positions(g):
    return np.asarray([np.asarray(torch.as_tensor(v).cpu(), float) for v in nx.get_node_attributes(g, 'position').values()])


def topology(G):
    U = G.to_undirected()
    cc = nx.number_connected_components(U)
    return cc, U.number_of_edges() - U.number_of_nodes() + cc


def point_graph(points, links):
    G = nx.Graph()
    for i, p in enumerate(points):
        G.add_node(i, position=np.asarray(p, float), radius=0.0)
    G.add_edges_from(links)
    return G


def ours(path, spacing_voxels):
    """Stitched graph sampled every `spacing_voxels` voxels along each spline (nodes shared), in voxel coordinates.
    Each edge gets round(L / step) intervals of equal arc length, so the mean step is the requested one (the GT's and
    Trexplorer's points are 1.00 voxel apart on average); vessel_graph_tool.dense rounds up instead, which samples
    about 5% denser and would cost ND precision."""
    g = load(path)
    M = np.asarray(g.meta['voxel_to_mm'], float)
    step_mm = spacing_voxels * float(abs(np.linalg.det(M)) ** (1 / 3))  # PARSE: isotropic 0.5 mm
    pts, links = [np.asarray(p, float) for p in g.nodes], []
    for i, e in enumerate(g.edges):
        n = max(2, int(round(g.length(i) / step_mm)) + 1)
        c = g.curve(i, n=n)
        chain = [e.u] + list(range(len(pts), len(pts) + n - 2)) + [e.v]
        pts.extend(np.asarray(q, float) for q in c[1:-1])
        links += list(zip(chain[:-1], chain[1:]))
    return point_graph(np.asarray(pts).reshape(-1, 3) @ np.linalg.inv(M).T, links)


def link_spacing(G):
    P = nx.get_node_attributes(G, 'position')
    L = [float(np.linalg.norm(np.asarray(torch.as_tensor(P[a]).cpu(), float) - np.asarray(torch.as_tensor(P[b]).cpu(), float)))
         for a, b in G.edges()]
    return dict(mean=float(np.mean(L)), median=float(np.median(L))) if L else dict(mean=None, median=None)


def resample(G, step):
    """Every link of a point graph cut into pieces of at most `step` voxels (original points kept)."""
    P = {n: np.asarray(torch.as_tensor(v).cpu(), float) for n, v in nx.get_node_attributes(G, 'position').items()}
    ids = {n: i for i, n in enumerate(P)}
    pts, links = [P[n] for n in P], []
    for a, b in G.to_undirected().edges():
        k = max(1, math.ceil(np.linalg.norm(P[b] - P[a]) / step))
        chain = [ids[a]]
        for j in range(1, k):
            pts.append(P[a] + (P[b] - P[a]) * j / k)
            chain.append(len(pts) - 1)
        chain.append(ids[b])
        links += list(zip(chain[:-1], chain[1:]))
    return point_graph(pts, links)


def frame_check(patient, target):
    affine = nib.load(str(SOURCES / 'seg' / f'{patient}.nii.gz')).affine
    full = SourceGraph.from_directory(SOURCES / 'graphs' / 'adaptive' / patient).transformed(np.linalg.inv(affine))
    ref = np.concatenate([np.asarray(p, float) for p in full.edge_polylines])
    return float(cKDTree(ref).query(positions(target))[0].max())


def scores(preds, targets, idx):
    s = get_score_nx(preds, targets)
    return [{k: float(s['scores'][v][i]) for k, i in idx.items()} for v in range(len(preds))]


def paired(a, b, keys, rng, higher_better=True):
    out = {}
    for key in keys:
        d = np.array([x[key] - y[key] for x, y in zip(a, b)], float)
        boot = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        out[key] = dict(point=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                        ours_better=int((d > 0).sum() if higher_better else (d < 0).sum()), volumes=len(d))
    return out


def mean(rows, keys):
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    trx = pickle.loads(a.trx.read_bytes())
    ids, targets, theirs = trx['ids'], trx['targets'], trx['preds']
    patients = [f'{i:06d}' for i in ids]
    checks = {}
    for p, t in zip(patients, targets):
        checks[p] = frame_check(p, t)
        if checks[p] > 0.01:
            raise SystemExit(f'{p}: Trexplorer target points are {checks[p]:.3f} voxel from our copy of the GT: frames differ')
    mine = {s: [ours(a.export / f'{a.entry}-{p}.json', s) for p in patients] for s in SENSITIVITY}
    rng = np.random.default_rng(261128)
    res = {}
    # primary: paper metric, matched spacing
    m, t = scores(mine[PRIMARY], targets, ND), scores(theirs, targets, ND)
    res['paper'] = dict(spacing_voxels_ours=PRIMARY, ours=mean(m, ND), trexplorer=mean(t, ND),
                        ours_minus_trexplorer=paired(m, t, ND, rng), per_volume=dict(ours=m, trexplorer=t))
    # sensitivity of our ND scores to the sampling step alone (with the realised mean step, voxels)
    res['spacing'] = {f'{s:g}': dict(mean(scores(mine[s], targets, ND), ND),
                                     realised_step=float(np.mean([link_spacing(G)['mean'] for G in mine[s]])))
                      for s in SENSITIVITY}
    res['spacing']['reference'] = dict(gt_step=float(np.mean([link_spacing(G)['mean'] for G in targets])),
                                       trexplorer_step=float(np.mean([link_spacing(G)['mean'] for G in theirs])))
    # spacing-free cross-check: everything resampled every DENSE voxel, duplicates allowed
    dense_t = [resample(g, DENSE) for g in targets]
    m_l = scores([ours(a.export / f'{a.entry}-{p}.json', DENSE) for p in patients], dense_t, DUP)
    t_l = scores([resample(g, DENSE) for g in theirs], dense_t, DUP)
    res['length'] = dict(step_voxels=DENSE, ours=mean(m_l, DUP), trexplorer=mean(t_l, DUP),
                         ours_minus_trexplorer=paired(m_l, t_l, DUP, rng), per_volume=dict(ours=m_l, trexplorer=t_l))
    # topology against one tree
    topo = {name: [dict(zip(('betti0', 'betti1'), topology(G))) for G in graphs] for name, graphs in (('ours', mine[PRIMARY]), ('trexplorer', theirs))}
    for rows in topo.values():
        for r in rows:
            r.update(betti0_error=abs(r['betti0'] - 1), betti1_error=abs(r['betti1']))
    res['topology'] = dict(ours=mean(topo['ours'], ('betti0_error', 'betti1_error')), trexplorer=mean(topo['trexplorer'], ('betti0_error', 'betti1_error')),
                           per_volume=topo)
    out = dict(entry=a.entry, export=str(a.export), trexplorer_dump=str(a.trx), trexplorer_limits=trx.get('limits'),
               trexplorer_epoch=trx.get('epoch'), patients=patients, frame_check_max_voxel=checks,
               points=dict(target=[g.number_of_nodes() for g in targets], ours=[g.number_of_nodes() for g in mine[PRIMARY]],
                           trexplorer=[g.number_of_nodes() for g in theirs]),
               note='validation volumes only; ours: whole-volume prediction (no root), stitched; Trexplorer: GT root given; '
                    'radius n/a for ours; Betti-1 = cycle rank', **res)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    for k in ('paper', 'length'):
        r = res[k]
        print(k, 'ours', {x: round(v, 4) for x, v in r['ours'].items()}, 'trexplorer', {x: round(v, 4) for x, v in r['trexplorer'].items()},
              'diff', {x: (round(v['point'], 4), [round(c, 4) for c in v['ci95']]) for x, v in r['ours_minus_trexplorer'].items()}, flush=True)
    print('spacing (ours, ND)', res['spacing'], flush=True)
    print('topology', {n: res['topology'][n] for n in ('ours', 'trexplorer')}, flush=True)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
