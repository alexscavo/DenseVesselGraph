#!/usr/bin/env python3
"""Fuse-and-decode: GT edges whose two end nodes are both found but not joined (3 Dec 2026, CPU; validation, diagnostic).

d1_node_errors_20261203.py: on IXI 722 of 4,117 internal GT edges (18%) are missed with both ends matched, on PARSE
424 of 4,632 (9%). Here, for every GT edge (a, b) missed that way (a, b matched to predicted nodes pa, pb), at the
chosen thresholds of the dataset (traced-only graph, scored as stitch_volume_20261112.score):
  decoder     the pair as the volume decoder saw it (per_threshold[node t] of the fuse-and-decode pkl; pa / pb mapped
              back to the decoder's nodes, exact position, else 'merged by the 2 mm cleaning'):
              proposed by the geodesic tracing and kept by the edge head (>= edge t) / proposed, edge head below
              edge t (score bin) / never proposed (not geodesic neighbours);
  prediction  how pa and pb are linked in the predicted graph instead: directly (one predicted edge, already used by a
              parallel GT edge between the same two nodes); two hops through one unmatched predicted node
              (an extra node splits the vessel), through a matched node, 3-5 hops, > 5 hops or not connected;
  GT          whether the GT edge closes a GT loop (not a bridge of the GT graph), its length (mm), and whether its
              vessel is drawn (>= 80% of its 0.5 mm samples within 1.5 mm of a predicted edge);
the same GT descriptors for all GT edges and for the found ones, as reference shares.
usage: d1_join_misses_20261203.py --d1 DIR --entry E --patients ... --node-t T --edge-t E --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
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


def arc(pl):
    pl = np.asarray(pl, float)
    return float(np.linalg.norm(np.diff(pl, axis=0), axis=1).sum()) if len(pl) > 1 else 0.


def len_bin(x):
    return '<4 mm' if x < 4 else '4-8 mm' if x < 8 else '8-16 mm' if x < 16 else '>=16 mm'


def score_bin(s):
    return '<0.1' if s < 0.1 else '0.1-0.3' if s < 0.3 else '0.3-0.5' if s < 0.5 else f'0.5-{CTX["t"][1]:g}'


def one(patient):
    t, e = CTX['t']
    gt, _, _ = M.gt_of(patient)
    gn, ge = gt
    pn, pe = M.graph_d1(CTX['d1'], patient, t, e, {}, traced_only=True)
    gn, pn = np.asarray(gn, float).reshape(-1, 3), np.asarray(pn, float).reshape(-1, 3)
    m = S.node_matching(pn, gn)
    inv = {g: p for p, g in m.items()}
    doc = pickle.loads((CTX['d1'] / f'{patient}.pkl').read_bytes())
    r = doc['per_threshold'][t]
    raw = np.asarray(r['nodes_mm'], float).reshape(-1, 3)
    rd, ri = cKDTree(raw).query(pn) if len(pn) else (np.zeros(0), np.zeros(0, int))
    pair_info = {}
    for (i, j), s, tr in zip(r['pairs'], r['scores'], r['traced']):
        if tr and i != j:
            k = (min(int(i), int(j)), max(int(i), int(j)))
            pair_info[k] = max(pair_info.get(k, -1.), float(s))
    P = nx.Graph()
    P.add_nodes_from(range(len(pn)))
    P.add_edges_from((a, b) for a, b, _ in pe if a != b)
    G = nx.MultiGraph()
    G.add_nodes_from(range(len(gn)))
    G.add_edges_from((a, b) for a, b, _ in ge)
    simple = nx.Graph(G)
    simple.remove_edges_from(list(nx.selfloop_edges(simple)))
    multi = Counter(tuple(sorted((a, b))) for a, b, _ in ge)
    bridges = {tuple(sorted(x)) for x in nx.bridges(simple)}
    ptree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in pe])) if pe else None
    pool = Counter(tuple(sorted((m[a], m[b]))) for a, b, _ in pe if a in m and b in m and a != b)
    out = Counter()
    for a, b, pl in ge:
        key = tuple(sorted((a, b)))
        loop = 'closes a GT loop' if (a == b or multi[key] > 1 or key not in bridges) else 'GT bridge'
        L = len_bin(arc(pl))
        if ptree is not None:
            smp = S.densify(np.asarray(pl, float), 0.5)
            drawn = float((ptree.query(smp)[0] <= 1.5).mean()) >= 0.8
        else:
            drawn = False
        cls = 'found' if pool[key] > 0 else 'joinmiss' if (a in inv and b in inv) else 'endmiss'
        if cls == 'found':
            pool[key] -= 1
        for c in ('all', cls):
            out[f'{c} | n'] += 1
            out[f'{c} | {loop}'] += 1
            out[f'{c} | length {L}'] += 1
            out[f'{c} | vessel {"drawn" if drawn else "not drawn"}'] += 1
        if cls != 'joinmiss':
            continue
        out[f'joinmiss | GT {"parallel" if multi[key] > 1 else "single"} edge between the two nodes'] += 1
        pa, pb = inv[a], inv[b]
        if rd[pa] > 1e-6 or rd[pb] > 1e-6:
            out['joinmiss decoder | an end merged by the 2 mm cleaning'] += 1
        else:
            k = (min(int(ri[pa]), int(ri[pb])), max(int(ri[pa]), int(ri[pb])))
            if k not in pair_info:
                out['joinmiss decoder | never proposed (not geodesic neighbours)'] += 1
            elif pair_info[k] >= e:
                out[f'joinmiss decoder | proposed and kept ({"parallel GT edge" if multi[key] > 1 else "lost in the cleaning"})'] += 1
            else:
                out['joinmiss decoder | proposed, edge head below threshold'] += 1
                out[f'joinmiss decoder | edge head score {score_bin(pair_info[k])}'] += 1
        try:
            path = nx.shortest_path(P, pa, pb)
        except nx.NetworkXNoPath:
            path = None
        if path is None:
            h = 'not connected'
        elif len(path) == 2:
            h = 'joined directly, the predicted edge already used by a parallel GT edge' if multi[key] > 1 else 'joined directly (other)'
        elif len(path) == 3:
            h = 'two hops via an unmatched predicted node' if path[1] not in m else 'two hops via a matched predicted node'
        elif len(path) <= 6:
            h = '3-5 hops'
        else:
            h = '> 5 hops'
        out[f'joinmiss prediction | {h}'] += 1
        if path is not None and len(path) == 3 and path[1] not in m:
            out[f'joinmiss prediction | extra node degree {min(P.degree[path[1]], 3)}{"+" if P.degree[path[1]] >= 3 else ""}'] += 1
    print(patient, out['joinmiss | n'], 'join misses of', out['all | n'], 'GT edges', flush=True)
    return patient, dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', required=True)
    ap.add_argument('--patients', nargs='+', required=True)
    ap.add_argument('--node-t', type=float, required=True)
    ap.add_argument('--edge-t', type=float, required=True)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    CTX['d1'], CTX['t'] = a.d1, (round(a.node_t, 4), round(a.edge_t, 4))
    pts = sorted(a.patients)
    with mp.get_context('fork').Pool(min(len(pts), int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))) as pool:
        per = dict(pool.map(one, pts, chunksize=1))
    tot = Counter()
    for v in per.values():
        tot.update(v)
    shares = {}
    for c in ('all', 'found', 'joinmiss', 'endmiss'):
        n = max(tot[f'{c} | n'], 1)
        shares[c] = {k.split(' | ')[1]: round(v / n, 4) for k, v in tot.items() if k.startswith(f'{c} | ') and not k.endswith('| n')}
        shares[c]['n'] = tot[f'{c} | n']
    jm = max(tot['joinmiss | n'], 1)
    for part in ('decoder', 'prediction'):
        shares[f'joinmiss {part}'] = {k.split(' | ')[1]: round(v / jm, 4) for k, v in tot.items() if k.startswith(f'joinmiss {part} | ')}
    a.out.write_text(json.dumps(dict(definition=__doc__, d1=str(a.d1), entry=a.entry, thresholds=list(CTX['t']), patients=pts, shares=shares,
                                     total=dict(sorted(tot.items())), per_volume=per), indent=1) + '\n')
    print(json.dumps(shares, indent=1), flush=True)


if __name__ == '__main__':
    main()
