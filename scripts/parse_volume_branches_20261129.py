#!/usr/bin/env python3
"""Branch precision / recall / F1 of Trexplorer Super's paper table, for both models on PARSE (29 Nov 2026).

The released metric cannot run: get_score_nx_branch calls graph_utils.get_branches, which returns only (start, end)
per branch (and needs a DiGraph with Trexplorer's node names), while calculate_scores_branch expects each branch as the
list of its node ids. Reconstruction (ours, labelled as such): a branch is a chain of the graph between two nodes of
degree != 2 (forks and free ends), both included; a ring without such a node is one branch. On Trexplorer's trees this
is exactly its named branches '<b>-0 .. <b>-<max>' with the parent fork prepended (checked 29 Nov on validation volume
239: 1,258 named branches = 1,258 chains for the GT, 141 = 141 for Trexplorer; no child keeps its parent's name), and
it applies unchanged to our stitched graphs, which have no names.
Scoring = Trexplorer's own calculate_scores_branch, unchanged: a GT branch is found when one of the (up to 10) predicted
branches with points within 1.5 voxels of it recovers more than 80% of its points (one-to-one, get_recall);
TP = found GT branches, FP = predicted branches - TP, FN = GT branches - TP; per-volume P / R / F1 averaged over volumes
(get_score_nx_branch, avg_scores[3..5]).

Modes
  val   ours (stitched, sampled every voxel as parse_volume_points_20261128.py) and Trexplorer on the 8 validation volumes
        (val_compare_20261128.py dump), paired over volumes (bootstrap 2000, seed 261129);
  test  sanity check of the reconstruction on Trexplorer's saved TEST predictions only (the user-approved Trexplorer test
        evaluation; our model is not run on test): compare with the paper's 23.46 +/- 1.09.
Run from the Trexplorer repo root with it and src/ on PYTHONPATH.
usage: parse_volume_branches_20261129.py val --export DIR --trx PKL --out JSON
       parse_volume_branches_20261129.py test --pred-dir <run>/test_result --out JSON
"""
import argparse
import functools
import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch

DVG = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DVG / 'scripts')]
torch.load = functools.partial(torch.load, map_location='cpu')  # Trexplorer predictions were saved with CUDA tensors
from trxsuper.util.eval_utils import calculate_scores_branch  # noqa: E402

KEYS = ('precision', 'recall', 'f1')


def numpy_graph(G):
    """Undirected copy with numpy positions (the scorer stacks node positions)."""
    U = nx.Graph()
    for n, a in G.nodes(data=True):
        U.add_node(n, position=np.asarray(torch.as_tensor(a['position']).cpu(), float).reshape(3))
    U.add_edges_from(G.to_undirected().edges())
    return U


def branches(U):
    """Chains between nodes of degree != 2 (both ends included); rings without such a node: one branch each."""
    crit = {n for n in U if U.degree(n) != 2}
    seen, out = set(), []
    for c in crit:
        for nb in U.neighbors(c):
            if frozenset((c, nb)) in seen:
                continue
            chain, prev, cur = [c, nb], c, nb
            seen.add(frozenset((c, nb)))
            while cur not in crit:
                nxt = next(x for x in U.neighbors(cur) if x != prev)
                seen.add(frozenset((cur, nxt)))
                chain.append(nxt)
                prev, cur = cur, nxt
            out.append(chain)
    for comp in nx.connected_components(U):  # rings: every node of degree 2
        if not comp & crit and len(comp) > 2:
            start = next(iter(comp))
            ring = [start] + [v for _, v in nx.dfs_edges(U.subgraph(comp), start)]
            out.append(ring + [start])
    return out


def score(pred, target):
    P, T = numpy_graph(pred), numpy_graph(target)
    pb, tb = branches(P), branches(T)
    if not pb or not tb:
        return dict(tp=0, fp=len(pb), fn=len(tb), precision=0.0, recall=0.0, f1=0.0, pred_branches=len(pb), gt_branches=len(tb))
    tp, fp, fn, p, r, f = calculate_scores_branch(T, tb, P, pb)
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), precision=float(p), recall=float(r), f1=float(f), pred_branches=len(pb), gt_branches=len(tb))


def val(a):
    from parse_volume_points_20261128 import ours
    trx = pickle.loads(a.trx.read_bytes())
    patients = [f'{i:06d}' for i in trx['ids']]
    rows = []
    for p, t, g in zip(patients, trx['targets'], trx['preds']):
        m = score(ours(a.export / f'{a.entry}-{p}.json', 1.0), t)
        x = score(g, t)
        rows.append(dict(patient=p, ours=m, trexplorer=x))
        print(p, 'ours', {k: round(m[k], 3) for k in KEYS}, m['pred_branches'], '| trexplorer', {k: round(x[k], 3) for k in KEYS},
              x['pred_branches'], '| GT branches', m['gt_branches'], flush=True)
    rng = np.random.default_rng(261129)
    paired = {}
    for k in KEYS:
        d = np.array([r['ours'][k] - r['trexplorer'][k] for r in rows])
        boot = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        paired[k] = dict(point=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                         ours_better=int((d > 0).sum()), volumes=len(d))
    mean = {m: {k: float(np.mean([r[m][k] for r in rows])) for k in KEYS + ('pred_branches', 'gt_branches')} for m in ('ours', 'trexplorer')}
    return dict(mode='val', export=str(a.export), trexplorer_dump=str(a.trx), mean_over_volumes=mean, ours_minus_trexplorer=paired, volumes=rows)


def test(a):
    from src.trxsuper.datasets.compute_test_metrics import load_graphs
    preds, targets, ids = load_graphs(a.pred_dir, Path('./data/parse2022/annots_test'), 'parse2022')
    rows = [dict(id=str(i), **score(p, t)) for i, p, t in zip(ids, preds, targets)]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in KEYS + ('pred_branches', 'gt_branches')}
    print('Trexplorer test (reconstructed branch metric)', {k: round(v, 4) for k, v in mean.items()}, '| paper branch F1 23.46 +/- 1.09', flush=True)
    return dict(mode='test', pred_dir=str(a.pred_dir), mean_over_volumes=mean, paper_branch_f1='23.46 +/- 1.09', volumes=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['val', 'test'])
    ap.add_argument('--export', type=Path)
    ap.add_argument('--trx', type=Path)
    ap.add_argument('--pred-dir', type=Path)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    out = val(a) if a.mode == 'val' else test(a)
    out['definition'] = ('reconstructed: branches = chains between nodes of degree != 2; scoring = Trexplorer calculate_scores_branch '
                         '(80% of GT branch points within 1.5 voxels by one predicted branch)')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    if a.mode == 'val':
        for m in ('ours', 'trexplorer'):
            print(m, {k: round(v, 4) for k, v in out['mean_over_volumes'][m].items()}, flush=True)
        print('ours - trexplorer', {k: (round(v['point'], 4), [round(c, 4) for c in v['ci95']]) for k, v in out['ours_minus_trexplorer'].items()}, flush=True)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
