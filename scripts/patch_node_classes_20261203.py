#!/usr/bin/env python3
"""Patch level: are the node / edge errors at real vessel ends or at window exits? (3 Dec 2026, CPU; diagnostic)

User (3 Dec): "check if also at patch level our main problem are these terminations (real vessel terminations) rather
than edges / vessels leaving the patch boundaries". Adopted PARSE model traced_unet_wide_long_r1128, adopted decoding
(final-v2-nms5-flipavg-edges: flip-averaged heat and edges, NMS 5) at the run's own train-monitor thresholds.
GT node classes per patch cache (as pu_finetune_compare_20261126.node_detail; inserted anchors excluded):
  exit      the cache 'boundary' flag: where the volume graph is cut at the patch face (a vessel leaving the window);
  tip       degree 1 and not an exit: a real vessel end inside the window;
  junction  degree >= 3;  other  anything else (degree 2).
A. Validation patches (the run's saved validation rows), nodes matched one-to-one within 2 mm (match_nodes):
   recall per class and share of the misses; for missed tips / exits the nearest predicted node (< 2 lost in the
   matching, 2-4, 4-8, >= 8 mm); GT edges by the classes of their ends (any exit / else any tip / internal): found or
   missed (an edge is found when both ends are matched and the matched predicted nodes are joined by a kept edge);
   unmatched predicted nodes: at the face (< 3 voxels) or interior. Official totals of the patch scorer
   (compare_dense_anchored_20261030.dense_patch) printed alongside.
B. Training patches (caches only, no prediction): how the GT nodes the model is trained on split into the classes,
   i.e. how many of the degree-1 nodes it learns are real ends versus window exits.
usage: patch_node_classes_20261203.py --out JSON [--workers 16]
"""
import argparse
import csv
import json
import os
import pickle
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from compare_dense_anchored_20261030 import dense_patch  # noqa: E402
from diagnose_branch_relations import match_nodes  # noqa: E402
from node_heatmap_probe_20261030 import PLAN  # noqa: E402

ENTRY, RUN, TAG = 'PARSE-simp2', 'traced_unet_wide_long_r1128', 'final-v2-nms5-flipavg-edges'
RUN_DIR = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030' / ENTRY / RUN
SIZE = 64


def classes(z):
    nodes, edges = z['nodes'], z['edges'].reshape(-1, 2).astype(int)
    bnd = z['boundary'].astype(bool)
    ins = z['inserted'].astype(bool) if 'inserted' in z.files else np.zeros(len(nodes), bool)
    deg = np.bincount(edges.reshape(-1), minlength=len(nodes))
    cls = np.where(bnd, 'exit', np.where(deg >= 3, 'junction', np.where(deg == 1, 'tip', 'other')))
    return nodes, edges, cls, ins


def dist_bin(x):
    return '<2 mm' if x < 2 else '2-4 mm' if x < 4 else '4-8 mm' if x < 8 else '>=8 mm'


def val_patch(args):
    r, node_t, edge_t = args
    with np.load(r['cache']) as z:
        gn, ge, cls, ins = classes(z)
        metric = z['metric']
    keep = np.nonzero(r['node_scores'] >= node_t)[0]
    remap = {int(k): i for i, k in enumerate(keep)}
    pn = r['nodes'][keep]
    pairs = r['pairs'] if r['edge_scores'] is not None else np.zeros((0, 2), int)
    ok = np.isin(pairs, keep).all(1) if len(pairs) else np.zeros(0, bool)
    kept = [(remap[int(a)], remap[int(b)]) for (a, b), s in zip(pairs[ok], (r['edge_scores'][ok] if len(pairs) else [])) if s >= edge_t]
    p_mm, g_mm = pn @ metric.T, gn @ metric.T
    m = match_nodes(p_mm, g_mm, 2.0) if len(pn) and len(gn) else {}
    inv = {g: p for p, g in m.items()}
    out = Counter()
    for g in range(len(gn)):
        if ins[g]:
            continue
        c = cls[g]
        out[f'gt_{c}'] += 1
        if g in inv:
            out[f'found_{c}'] += 1
        else:
            d = float(np.min(np.linalg.norm(p_mm - g_mm[g], axis=1))) if len(pn) else np.inf
            out[f'missed_{c} nearest {dist_bin(d)}'] += 1
    pset = Counter(tuple(sorted(e)) for e in kept)
    for a, b in ge:
        ca, cb = cls[a], cls[b]
        k = 'exit' if 'exit' in (ca, cb) else 'tip' if 'tip' in (ca, cb) else 'internal'
        out[f'gt_edge_{k}'] += 1
        if a in inv and b in inv and pset[tuple(sorted((inv[a], inv[b])))] > 0:
            pset[tuple(sorted((inv[a], inv[b])))] -= 1
            out[f'gt_edge_{k} found'] += 1
        else:
            why = 'both ends missed' if (a not in inv and b not in inv) else 'one end missed' if (a not in inv or b not in inv) else 'ends found, not joined'
            out[f'gt_edge_{k} missed: {why}'] += 1
    vox = pn * SIZE
    face = np.minimum(vox + 0.5, SIZE - 0.5 - vox).min(1) < 3 if len(pn) else np.zeros(0, bool)
    for p in range(len(pn)):
        if p not in m:
            out[f'pred_unmatched {"face" if face[p] else "interior"}'] += 1
    out['pred_nodes'] += len(pn)
    off = dense_patch(r, node_t, edge_t)
    for k in ('node_tp', 'node_fp', 'node_fn', 'tp', 'fp', 'fn'):
        out[f'official_{k}'] += int(off[k])
    return dict(out)


def train_patch(path):
    with np.load(path) as z:
        _, _, cls, ins = classes(z)
    return dict(Counter(c for c, i in zip(cls, ins) if not i))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    ap.add_argument('--entry', default=ENTRY)
    ap.add_argument('--run', default=RUN)
    ap.add_argument('--node-t', type=float, help="override the run's own node threshold (rows must hold nodes that low)")
    ap.add_argument('--edge-t', type=float, help="override the run's own edge threshold")
    a = ap.parse_args()
    run_dir = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030' / a.entry / a.run
    th = json.loads((run_dir / f'{TAG}.json').read_text())['thresholds']
    node_t, edge_t = float(th['node']), float(th['edge'])
    rows = pickle.loads((run_dir / f'{TAG}-validation-rows.pkl').read_bytes())
    floor = min(float(r['node_scores'].min()) for r in rows if len(r['node_scores']))
    if a.node_t is not None:
        assert a.node_t >= floor - 1e-6, f'rows are cut at node score {floor:.3f}: cannot score at {a.node_t}'
        node_t = a.node_t
    if a.edge_t is not None:
        edge_t = a.edge_t
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    split = {r['sample_id']: r['split'] for r in csv.DictReader((original / 'patch_index.csv').open())}
    train_paths = [Path(plan['root']) / split[s] / 'spline' / f'{s}.npz' for s in plan['train_ids']]
    print(f'{a.entry} {a.run} {TAG}: thresholds node {node_t} / edge {edge_t}; {len(rows)} validation patches, {len(train_paths)} training patches', flush=True)
    with Pool(a.workers) as pool:
        val = pool.map(val_patch, [(r, node_t, edge_t) for r in rows], chunksize=16)
        tr = pool.map(train_patch, train_paths, chunksize=32)
    V, Tn = Counter(), Counter()
    for c in val:
        V.update(c)
    for c in tr:
        Tn.update(c)
    rec = {c: V[f'found_{c}'] / max(V[f'gt_{c}'], 1) for c in ('exit', 'tip', 'junction', 'other')}
    miss = {c: V[f'gt_{c}'] - V[f'found_{c}'] for c in ('exit', 'tip', 'junction', 'other')}
    tot_miss = sum(miss.values())
    erec = {k: V[f'gt_edge_{k} found'] / max(V[f'gt_edge_{k}'], 1) for k in ('exit', 'tip', 'internal')}
    emiss = {k: V[f'gt_edge_{k}'] - V[f'gt_edge_{k} found'] for k in ('exit', 'tip', 'internal')}
    deg1 = Tn['exit'] + Tn['tip']
    summary = dict(
        entry=a.entry, run=a.run, thresholds=dict(node=node_t, edge=edge_t), validation_patches=len(rows), training_patches=len(train_paths),
        val_gt_nodes={c: V[f'gt_{c}'] for c in ('exit', 'tip', 'junction', 'other')}, val_node_recall=rec,
        val_share_of_node_misses={c: miss[c] / max(tot_miss, 1) for c in miss},
        val_gt_edges={k: V[f'gt_edge_{k}'] for k in ('exit', 'tip', 'internal')}, val_edge_recall=erec,
        val_share_of_edge_misses={k: emiss[k] / max(sum(emiss.values()), 1) for k in emiss},
        val_pred_unmatched=dict(face=V['pred_unmatched face'], interior=V['pred_unmatched interior'], pred_nodes=V['pred_nodes']),
        official=dict(node_f1=2 * V['official_node_tp'] / max(2 * V['official_node_tp'] + V['official_node_fp'] + V['official_node_fn'], 1),
                      edge_f1=2 * V['official_tp'] / max(2 * V['official_tp'] + V['official_fp'] + V['official_fn'], 1)),
        train_gt_nodes=dict(Tn), train_degree1_exit_share=Tn['exit'] / max(deg1, 1), train_tips_per_patch=Tn['tip'] / max(len(train_paths), 1),
        train_exits_per_patch=Tn['exit'] / max(len(train_paths), 1))
    a.out.write_text(json.dumps(dict(definition=__doc__, summary=summary, validation_counts=dict(sorted(V.items())),
                                     training_counts=dict(Tn)), indent=1) + '\n')
    print(json.dumps(summary, indent=1), flush=True)
    for k, v in sorted(V.items()):
        if k.startswith(('missed_', 'gt_edge_')):
            print(f'{k}: {v}', flush=True)


if __name__ == '__main__':
    main()
