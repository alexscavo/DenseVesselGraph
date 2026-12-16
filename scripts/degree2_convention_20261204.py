#!/usr/bin/env python3
"""Node-definition / cleaning checks for fuse-and-decode (4 Dec 2026, CPU). --compare convention (default): review finding 1, verified in the code:
graph_d1 protects every predicted node (kept at any degree, spurs ending on it not deleted), while the volume GT and
Trexplorer's graph keep only nodes of degree != 2).

For PARSE and IXI, on the 24 training volumes and the validation volumes, the frozen fuse-and-decode outputs are scored
(stitch_volume_20261112.score, pooled) over the node x edge threshold grid under two conventions:
  protect   graph_d1(..., protect=True): every predicted node protected (all results so far);
  contract  graph_d1(..., protect=False): predicted nodes are plain vertices, so degree-2 nodes are contracted and the
            2 mm cleaning deletes spurs / merges junctions as on the GT.
Per convention the operating point is chosen on the training volumes (max pooled edge F1, then node F1, the frozen
rule); validation is reported at each convention's own point and at the frozen point, with contract - protect paired
over validation volumes (bootstrap 2000, seed 261204). Also the share of predicted nodes of degree 2 under protect.
--compare cleaning (4 Dec, user: avoid post-processing unless there are reasons): both arms keep every predicted node
(protect); 'clean' = the 2 mm cleaning as frozen, 'raw' = the decoded graph without simplify; plus, at the frozen point,
what the cleaning removes (simplify's operation counts) and the isolated (degree-0) nodes of the raw graph.
usage: degree2_convention_20261204.py --out JSON [--compare convention|cleaning]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

ST = Path(os.environ['SCRATCH']) / 'experiments/gnbm/stitching_20261112'
CFG = {
    'PARSE-simp2': dict(train=ST / 'direction1_20261202/train', val=ST / 'direction1_20261202/val', frozen=(0.2, 0.7),
                        select='experiments/parse_dvg_20261123/select_d1_traced_20261202.json'),
    'IXI-simp2': dict(train=ST / 'fuse_decode_ixi_20261203/train', val=ST / 'fuse_decode_ixi_20261203/val', frozen=(0.3, 0.8),
                      select='experiments/ixi_fuse_decode_20261203/select_fd_ixi_20261203.json'),
}
EDGE = [round(0.5 + 0.05 * k, 2) for k in range(9)]
COMPARE = 'convention'
ARMS = (('protect', dict(protect=True)), ('contract', dict(protect=False)))
KEYS = ('edge_f1', 'edge_precision', 'edge_recall', 'node_f1', 'node_precision', 'node_recall', 'centreline_recall', 'beta0_abs_error', 'beta1_abs_error')


def source_root(entry):
    plan = json.loads(S.PLAN.read_text())['datasets'][entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    return Path(json.loads((original / 'generation_config.json').read_text())['source_root'])


def one(job):
    entry, split, patient = job
    c = CFG[entry]
    M.CTX['source_root'] = source_root(entry)
    gt, _, _ = M.gt_of(patient)
    d = c[split]
    import pickle
    node_grid = sorted(round(float(t), 4) for t in pickle.loads((d / f'{patient}.pkl').read_bytes())['per_threshold'])
    out, cache, deg2 = {}, {}, None
    for t in node_grid:
        for e in EDGE:
            for conv, kw in ARMS:
                g = M.graph_d1(d, patient, t, e, cache, traced_only=True, **kw)
                out[f'{conv}|{t:g}/{e:g}'] = S.score(g, gt)
                if conv == ARMS[0][0] and (t, e) == c['frozen'] and COMPARE == 'cleaning':
                    raw = M.graph_d1(d, patient, t, e, cache, traced_only=True, clean=False)
                    vol = S.Volume()
                    r_ = cache['doc']['per_threshold'][t]
                    ids = [vol.add(np.asarray(p_, float), boundary=True) for p_ in r_['nodes_mm']]
                    for (i, j), s_, cc, tr in zip(r_['pairs'], r_['scores'], r_['curves_mm'], r_['traced']):
                        if s_ >= e and i != j and tr:
                            vol.chain(ids[i], [np.asarray(q, float) for q in cc[1:-1]], ids[j])
                    ops, _ = M.simplify(vol, 2.0)
                    rn, re_ = raw
                    rdeg = np.bincount(np.asarray([x for a_, b_, _ in re_ for x in (a_, b_)], int), minlength=len(rn)) if len(re_) else np.zeros(len(rn), int)
                    deg2 = dict(ops={k: int(v) for k, v in ops.items()}, raw_nodes=int(len(rn)), raw_edges=int(len(re_)), raw_isolated=int((rdeg == 0).sum()))
                if conv == 'protect' and (t, e) == c['frozen'] and COMPARE == 'convention':
                    nodes, edges = g
                    dg = np.bincount(np.asarray([x for a, b, _ in edges for x in (a, b)], int), minlength=len(nodes)) if len(edges) else np.zeros(len(nodes), int)
                    deg2 = [int((dg == 2).sum()), int(len(nodes))]
    print(entry, split, patient, flush=True)
    return entry, split, patient, out, deg2


def pooled(rows):
    p = S.pooled(rows)
    return {k: float(p[k]) for k in KEYS if k in p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--compare', choices=('convention', 'cleaning'), default='convention')
    a = ap.parse_args()
    global COMPARE, ARMS
    COMPARE = a.compare
    if COMPARE == 'cleaning':
        ARMS = (('clean', dict(protect=True, clean=True)), ('raw', dict(protect=True, clean=False)))
    jobs, pts = [], {}
    for entry, c in CFG.items():
        sel = json.loads((ROOT / c['select']).read_text())
        pts[entry] = dict(train=sorted(sel['train_patients']), val=sorted(sel['val_patients']))
        jobs += [(entry, sp, p) for sp in ('train', 'val') for p in pts[entry][sp]]
    with mp.get_context('fork').Pool(min(len(jobs), int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))) as pool:
        done = pool.map(one, jobs, chunksize=1)
    per = {}
    for entry, sp, p, out, deg2 in done:
        per.setdefault(entry, {}).setdefault(sp, {})[p] = dict(scores=out, deg2_at_frozen=deg2)
    res = {}
    rng = np.random.default_rng(261204)
    for entry, c in CFG.items():
        tr, va = per[entry]['train'], per[entry]['val']
        keys = sorted({k.split('|')[1] for p in tr for k in tr[p]['scores']})
        r = dict(frozen=list(c['frozen']))
        a0, a1 = ARMS[0][0], ARMS[1][0]
        for conv in (a0, a1):
            table = {k: pooled([tr[p]['scores'][f'{conv}|{k}'] for p in pts[entry]['train']]) for k in keys}
            best = max(table, key=lambda k: (round(table[k]['edge_f1'], 6), table[k]['node_f1']))
            r[conv] = dict(chosen=best, train_at_chosen=table[best],
                           val_at_chosen=pooled([va[p]['scores'][f'{conv}|{best}'] for p in pts[entry]['val']]),
                           val_at_frozen=pooled([va[p]['scores'][f'{conv}|{c["frozen"][0]:g}/{c["frozen"][1]:g}'] for p in pts[entry]['val']]),
                           train_table=table)
        vp = pts[entry]['val']
        A = [va[p]['scores'][f'{a1}|{r[a1]["chosen"]}'] for p in vp]
        B = [va[p]['scores'][f'{a0}|{r[a0]["chosen"]}'] for p in vp]
        paired = {}
        for k in ('edge_f1', 'node_f1', 'edge_precision', 'edge_recall', 'beta1_abs_error'):
            point = pooled(A)[k] - pooled(B)[k]
            boot = []
            for _ in range(2000):
                ix = rng.integers(len(vp), size=len(vp))
                boot.append(pooled([A[i] for i in ix])[k] - pooled([B[i] for i in ix])[k])
            higher = sum(pooled([A[i]])[k] > pooled([B[i]])[k] for i in range(len(vp)))
            paired[k] = dict(point=point, ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], higher=int(higher), n=len(vp))
        r[f'val_{a1}_minus_{a0}_at_own_points'] = paired
        d2 = [va[p]['deg2_at_frozen'] for p in vp if va[p]['deg2_at_frozen']]
        if COMPARE == 'convention':
            r['val_degree2_share_protect_at_frozen'] = [sum(x[0] for x in d2), sum(x[1] for x in d2)]
            print(f'== {entry}: degree-2 predicted nodes at the frozen point (protect, validation) {r["val_degree2_share_protect_at_frozen"]}', flush=True)
        else:
            from collections import Counter
            ops = Counter()
            for x in d2:
                ops.update(x['ops'])
            r['val_cleaning_at_frozen'] = dict(ops=dict(ops), raw_nodes=sum(x['raw_nodes'] for x in d2), raw_edges=sum(x['raw_edges'] for x in d2),
                                               raw_isolated=sum(x['raw_isolated'] for x in d2), volumes=len(d2))
            print(f'== {entry}: what the cleaning does at the frozen point (validation, {len(d2)} volumes): {r["val_cleaning_at_frozen"]}', flush=True)
        res[entry] = r
        for conv in (a0, a1):
            x = r[conv]
            print(f'  {conv:8s} chosen on training {x["chosen"]}: train edge F1 {x["train_at_chosen"]["edge_f1"]:.4f} | val edge F1 {x["val_at_chosen"]["edge_f1"]:.4f} '
                  f'node F1 {x["val_at_chosen"]["node_f1"]:.4f} |b1| {x["val_at_chosen"]["beta1_abs_error"]:.1f} | val at frozen {c["frozen"]}: edge F1 {x["val_at_frozen"]["edge_f1"]:.4f}', flush=True)
        for k, v in paired.items():
            print(f'  {a1} - {a0} ({k}): {v["point"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}] higher {v["higher"]}/{v["n"]}', flush=True)
    a.out.write_text(json.dumps(dict(definition=__doc__, results=res), indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
