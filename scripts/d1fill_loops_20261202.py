#!/usr/bin/env python3
"""Where do the extra loops of Direction 1 + fill come from? (2 Dec 2026, CPU; validation, diagnostic only.)
Both graphs are rebuilt exactly as scored (stitch_select_20261202: Direction 1 traced-only at 0.20 / 0.70; + fill at the
operating point of the given selection JSON). Every independent loop of the fill graph (networkx cycle basis, parallel
edges counted) is sampled every 0.5 mm and classified by the share of its length that the fill ADDED (farther than
1.5 mm from the Direction 1 graph):
  direction1   nothing added: a loop Direction 1 already had;
  duplicate    the added part runs alongside a Direction 1 vessel (>= 50% of its samples within 3 mm of it): the same
               vessel drawn twice, just beyond the 1.5 mm "already drawn" test;
  bridge       the added part is mostly away from Direction 1: an added piece whose two ends attach to parts that were
               already connected another way.
Also the loop lengths (short loops < 10 mm are local tangles).
usage: d1fill_loops_20261202.py --rows DIR --d1 DIR --select JSON --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

CTX = {}


def one(patient):
    a = CTX['a']
    t, e = CTX['chosen']
    d1 = M.graph_d1(a.d1, patient, 0.2, 0.7, {}, traced_only=True)
    fill = M.graph_d1_fill(a.rows, patient, t, e, {})
    d1pts = np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in d1[1]])
    dt = cKDTree(d1pts)
    G = nx.MultiGraph()
    for k, (u, v, pl) in enumerate(fill[1]):
        G.add_edge(int(u), int(v), key=k, poly=np.asarray(pl, float))
    loops = []
    simple = nx.Graph(G)
    simple.remove_edges_from(list(nx.selfloop_edges(simple)))
    for cyc in nx.cycle_basis(simple):
        es = list(zip(cyc, cyc[1:] + cyc[:1]))
        loops.append([min(G.get_edge_data(u, v).values(), key=lambda d: len(d['poly']))['poly'] for u, v in es])
    for u, v in simple.edges():  # parallel edges: each extra copy closes one loop (self-loops counted below)
        data = list(G.get_edge_data(u, v).values())
        for d in sorted(data, key=lambda d: len(d['poly']))[1:]:
            loops.append([d['poly'], min(data, key=lambda d: len(d['poly']))['poly']])
    for u in [n for n in G.nodes if G.has_edge(n, n)]:  # self-loops
        for d in G.get_edge_data(u, u).values():
            loops.append([d['poly']])
    kinds, lengths = Counter(), []
    for polys in loops:
        q = np.concatenate([S.densify(p, 0.5) for p in polys])
        dist = dt.query(q)[0]
        added = dist > 1.5
        length = float(sum(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in polys))
        lengths.append(length)
        if not added.any():
            k = 'direction1'
        elif np.mean(dist[added] <= 3.0) >= 0.5:
            k = 'duplicate'
        else:
            k = 'bridge'
        kinds[k] += 1
        kinds[f'{k} < 10 mm' if length < 10 else f'{k} >= 10 mm'] += 1
    res = dict(loops=len(loops), kinds=dict(kinds), loop_mm_median=float(np.median(lengths)) if lengths else 0.0)
    print(patient, json.dumps(res), flush=True)
    return patient, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--select', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    sel = json.loads(a.select.read_text())
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']),
                 meta={str(a.rows): S.load_meta(a.rows / 'overlap')}, maps={str(a.rows): str(a.d1)})
    CTX.update(a=a, chosen=tuple(sel['chosen']))
    patients = sorted(M.CTX['meta'][str(a.rows)])
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(patients))) as pool:
        per = dict(pool.map(one, patients))
    tot = Counter()
    for r in per.values():
        tot.update(r['kinds'])
    n = len(patients)
    summ = dict(chosen=list(CTX['chosen']), loops_per_volume=float(np.mean([r['loops'] for r in per.values()])),
                kinds_per_volume={k: v / n for k, v in sorted(tot.items())})
    a.out.write_text(json.dumps(dict(definition=__doc__, summary=summ, per_volume=per), indent=1) + '\n')
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == '__main__':
    main()
