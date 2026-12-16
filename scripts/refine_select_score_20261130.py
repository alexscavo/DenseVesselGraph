#!/usr/bin/env python3
"""Learned edge re-scoring (option 2, 30 Nov 2026, CPU): pick each arm's edge threshold on HOLDOUT TRAINING volumes,
then score the validation volumes, paired.

Arms (node threshold 0.30 everywhere; the stitcher is the unchanged spline stitcher, stitch_splines_20261117:
patch_splines -> stitch -> 2 mm cleaning -> export_graph, scored by stitch_volume_20261112.score on its vertex
polylines against the 2 mm GT, as every other volume result here):
  raw@0.80   the current pipeline (the run's own edge threshold, from the patch-level training monitor);
  raw@sel    the same rows, edge threshold re-chosen at volume level on the holdout training volumes;
  pos@sel    rows re-scored by the graph network with positional features, threshold chosen on the holdout volumes;
  nopos@sel  the same without positional features.
Selection: pooled edge F1 over the holdout volumes (ties: node F1). Validation: pooled scores per arm, the share of the
on-tree length in the largest piece (1.5 mm), and paired bootstrap differences (2000 resamples) against raw@0.80.
usage: refine_select_score_20261130.py --raw-train DIR --raw-val DIR --refined DIR --holdout P.. --out FILE
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from fused_volume_score_20261130 import connected_share  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

NODE_T = 0.3
RAW_GRID = [round(t, 2) for t in np.arange(0.50, 0.951, 0.05)]
REF_GRID = [round(t, 2) for t in np.arange(0.10, 0.901, 0.05)]
KEYS = ['node_precision', 'node_recall', 'node_f1', 'edge_precision', 'edge_recall', 'edge_f1', 'centreline_precision', 'centreline_recall',
        'beta0_abs_error', 'beta1_abs_error', 'nodes_per_volume', 'edges_per_volume']
CTX = {}


def stitched(rows_dir, patient, edge_t):
    meta = CTX['meta'][str(rows_dir)][patient]
    rows = pickle.loads((rows_dir / 'overlap' / f'{patient}-node{NODE_T:g}.pkl').read_bytes())
    A = np.asarray(meta['A'], float)
    patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, NODE_T, edge_t)) for r in rows]
    g, spl, _ = SS.stitch(patches, meta['starts'], A)
    simplify(g, SS.SCALE)
    nodes, edges, _ = SS.export_graph(g, spl)
    return nodes, [(x, y, p) for x, y, p, _ in edges]


def task(t):
    arm, rows_dir, patient, edge_t, full = t
    gt, gt_tree = CTX['gt'][patient]
    graph = stitched(Path(rows_dir), patient, edge_t)
    sc = {k: int(v) for k, v in S.score(graph, gt).items()}
    res = dict(score=sc)
    if full:
        res['largest_piece_share'], res['pieces'] = connected_share(graph, gt_tree)
    return (arm, patient, edge_t), res


def gt_of(patient):
    g, _, _ = S.volume_gt_dense(CTX['source_root'], patient)
    simplify(g, 2.0)
    gt = g.graph()
    tree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in gt[1]]))
    return patient, (gt, tree)


def paired(per, arm, ref, patients, B=2000, seed=261130):
    val = lambda a_, idx: {**{k: S.pooled([per[a_][patients[i]]['score'] for i in idx])[k] for k in KEYS},  # noqa: E731
                           'largest_piece_share': float(np.mean([per[a_][patients[i]]['largest_piece_share'] for i in idx]))}
    keys = KEYS + ['largest_piece_share']
    allidx = list(range(len(patients)))
    base = {k: val(arm, allidx)[k] - val(ref, allidx)[k] for k in keys}
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(len(patients), size=len(patients))
        x, y = val(arm, idx), val(ref, idx)
        for k in keys:
            boot[k].append(x[k] - y[k])
    higher = {k: sum(val(arm, [i])[k] > val(ref, [i])[k] for i in allidx) for k in keys}
    return {k: dict(point=float(base[k]), ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))], higher=int(higher[k]))
            for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-train', type=Path, required=True)
    ap.add_argument('--raw-val', type=Path, required=True)
    ap.add_argument('--refined', type=Path, required=True, help='output of refine_gnn_20261130.py (<variant>/overlap/...)')
    ap.add_argument('--holdout', nargs='+', required=True)
    ap.add_argument('--variants', nargs='+', default=['pos', 'nopos'])
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    train_p = {index[i]['patient_id'] for i in plan['train_ids']}
    val_p = sorted({index[i]['patient_id'] for i in plan['val_ids']})
    assert set(a.holdout) <= train_p, f'holdout volumes must be training volumes: {sorted(set(a.holdout) - train_p)}'
    dirs = {'raw': (a.raw_train, a.raw_val), **{v: (a.refined / v, a.refined / v) for v in a.variants}}
    meta = {str(d): S.load_meta(d / 'overlap') for pair in dirs.values() for d in pair}
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    CTX.update(meta=meta, source_root=source_root)
    with mp.get_context('fork').Pool(workers) as pool:
        CTX['gt'] = dict(pool.map(gt_of, a.holdout + val_p))
    # 1. selection on the holdout training volumes
    sel_tasks = [(arm, str(dirs[arm][0]), p, t, False) for arm in dirs for p in a.holdout for t in (RAW_GRID if arm == 'raw' else REF_GRID)]
    with mp.get_context('fork').Pool(workers) as pool:
        sel = dict(pool.map(task, sel_tasks))
    selected, tables = {}, {}
    for arm in dirs:
        grid = RAW_GRID if arm == 'raw' else REF_GRID
        table = []
        for t in grid:
            r = S.pooled([sel[(arm, p, t)]['score'] for p in a.holdout])
            table.append(dict(edge_t=t, **{k: r[k] for k in KEYS}))
        best = max(table, key=lambda r: (r['edge_f1'], r['node_f1']))
        selected[arm], tables[arm] = best['edge_t'], table
        print(f"SELECT {arm}: edge threshold {best['edge_t']} (holdout edge F1 {best['edge_f1']:.3f}, node F1 {best['node_f1']:.3f})", flush=True)
    # 2. validation
    arms = {'raw@0.80': ('raw', 0.8), 'raw@sel': ('raw', selected['raw']), **{f'{v}@sel': (v, selected[v]) for v in a.variants}}
    val_tasks = [(name, str(dirs[arm][1]), p, t, True) for name, (arm, t) in arms.items() for p in val_p]
    with mp.get_context('fork').Pool(workers) as pool:
        res = dict(pool.map(task, val_tasks))
    per = {name: {p: res[(name, p, t)] for p in val_p} for name, (_, t) in arms.items()}
    pooled = {name: {**S.pooled([per[name][p]['score'] for p in val_p]),
                     'largest_piece_share': float(np.mean([per[name][p]['largest_piece_share'] for p in val_p]))} for name in arms}
    comps = {name: paired(per, name, 'raw@0.80', val_p) for name in arms if name != 'raw@0.80'}
    out = dict(definition=__doc__, holdout=a.holdout, val=val_p, selected=selected, selection_tables=tables, arms={k: list(v) for k, v in arms.items()},
               pooled=pooled, minus_raw080=comps, per_volume=per)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for name, r in pooled.items():
        print(f"VAL {name}: node P/R/F1 {r['node_precision']:.3f}/{r['node_recall']:.3f}/{r['node_f1']:.3f} edge P/R/F1 {r['edge_precision']:.3f}/"
              f"{r['edge_recall']:.3f}/{r['edge_f1']:.3f} cl P/R {r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| "
              f"{r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f} largest {r['largest_piece_share']:.3f}", flush=True)
    for name, c in comps.items():
        print(f'{name} - raw@0.80', ' '.join(f"{k} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({d['higher']}/{len(val_p)})"
                                             for k, d in c.items()), flush=True)


if __name__ == '__main__':
    main()
