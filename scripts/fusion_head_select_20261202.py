#!/usr/bin/env python3
"""Learned patch-graph fusion head, step 4: decision thresholds on the training holdout, then validation (2 Dec 2026, CPU).

Graphs are assembled exactly as the fusion ceilings (scripts/patch_fusion_oracle_20261202.assemble, one copy per stretch
by geometry) from the per-patch graphs and the trained heads' probabilities instead of GT labels:
  drop   patch edges with P(keep) < t_keep, P(keep) from the geometric- or the strict-rule output (variant);
  merge  node pairs with P(same) >= t_same; node-on-curve cases with P(same) >= t_on (spliced);
  link   node pairs with P(connected) >= t_conn (or no links), geometric or strict output.
Thresholds chosen on the 6 holdout training volumes only (pooled edge F1, ties by node F1), by coordinate search:
  A  variant x t_keep (merges at 0.5, no links);  B  t_same x t_on at A's best;  C  links (none or a threshold) at B's best.
Validation (8 volumes): scored once at the chosen point (with APLS), paired against Direction 1 traced-only ('vs') and
the current pipeline ('current'), both copied from the Direction 1 selection JSON (same GT, same scorer).
--prev JSON (v2, 3 Dec 2026): also paired against an earlier selection's arm ('prev', e.g. fusion head v1).
usage: fusion_head_select_20261202.py --rows-train DIR --rows-val DIR --data DIR --pred DIR --vs JSON --out JSON [--prev JSON]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import patch_fusion_oracle_20261202 as PF  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

KEEP = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SAME = [0.3, 0.5, 0.7, 0.9]
CONN = [0.5, 0.7, 0.9]
CTX = {}
CACHE = {}


def volume(split, patient):
    if CACHE.get('key') != (split, patient):
        a = CTX['a']
        rows_dir = a.rows_train if split == 'train' else a.rows_val
        meta = CTX['meta'][split][patient]
        A = np.asarray(meta['A'], float)
        rows = pickle.loads((rows_dir / 'overlap' / f'{patient}-node{PF.NODE_T:g}.pkl').read_bytes())
        nodes, npatch, nscore, nface, edges, grid = PF.patch_graphs(rows, A, meta['starts'])
        with np.load(a.data / split / f'{patient}.npz') as z:
            d = dict(pair_uv=z['pair_uv'], on_uek=z['on_uek'], n_nodes=int(z['n_nodes']), n_edges=int(z['n_edges']))
        assert (len(nodes), len(edges)) == (d['n_nodes'], d['n_edges']), (patient, len(nodes), len(edges), d['n_nodes'], d['n_edges'])
        with np.load(a.pred / split / f'{patient}.npz') as z:
            pr = {k: z[k] for k in z.files}
        assert len(pr['pair_p']) == len(d['pair_uv']) and len(pr['on_p']) == len(d['on_uek']) and len(pr['edge_p']) == len(edges)
        gt, tree, _ = M.gt_of(patient)
        CACHE.clear()
        CACHE.update(key=(split, patient), nodes=nodes, nface=nface, edges=edges, d=d, pr=pr, gt=gt, tree=tree)
    return CACHE


def graph(c, th):
    variant, t_keep, t_same, t_on, conn = th
    pr, d = c['pr'], c['d']
    drop = set(np.flatnonzero(pr['edge_p'][:, 0 if variant == 'geom' else 1] < t_keep).tolist())
    same = [tuple(x) for x in d['pair_uv'][pr['pair_p'][:, 1] >= t_same]]
    on_same = [tuple(x) for x in d['on_uek'][pr['on_p'][:, 0] >= t_on]]
    links = []
    if conn is not None:
        cv, t_conn = conn
        links = [tuple(x) for x in d['pair_uv'][pr['pair_p'][:, 2 if cv == 'geom' else 3] >= t_conn]]
    return PF.assemble(c['nodes'], c['nface'], c['edges'], same, on_same, links, geom=True, drop=drop)


def score_job(job):
    split, patient, th = job
    c = volume(split, patient)
    t0 = time.time()
    g = graph(c, th)
    return patient, th, {k: int(v) for k, v in S.score(g, c['gt']).items()}, time.time() - t0


def val_job(patient):
    c = volume('val', patient)
    t0 = time.time()
    g = graph(c, CTX['chosen'])
    sec = time.time() - t0
    r = M.evaluate(g, c['gt'], c['tree'], M.route(c['gt']))
    r['assembly_seconds'] = sec
    print(f"VAL {patient}: edge F1 {2 * r['score']['edge_tp'] / max(1, r['score']['edges'] + r['score']['gt_edges']):.3f} APLS "
          f"{r['apls']['apls_3d']:.3f} largest {r['largest_piece_share']:.3f}; assembly {sec:.0f} s", flush=True)
    return patient, r


def search(pool, hold, thetas):
    jobs = [('train', p, th) for p in hold for th in thetas]
    res = pool.map(score_job, jobs, chunksize=max(1, -(-len(thetas) // 3)))  # 3 workers per volume; each loads its volume once
    table = {}
    for th in thetas:
        p = S.pooled([r for (_, t, r, _) in res if t == th])
        table[th] = dict(edge_f1=p['edge_f1'], node_f1=p['node_f1'], edge_precision=p['edge_precision'], edge_recall=p['edge_recall'],
                         centreline_recall=p['centreline_recall'], beta0_abs_error=p['beta0_abs_error'], beta1_abs_error=p['beta1_abs_error'])
    best = max(thetas, key=lambda t: (round(table[t]['edge_f1'], 6), table[t]['node_f1']))
    for th in thetas:
        r = table[th]
        print(f"  {th}: edge F1 {r['edge_f1']:.4f} (P {r['edge_precision']:.3f} R {r['edge_recall']:.3f}) node F1 {r['node_f1']:.3f} "
              f"cl R {r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f}" + ('   <- best' if th == best else ''), flush=True)
    return best, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows-train', type=Path, required=True)
    ap.add_argument('--rows-val', type=Path, required=True)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--pred', type=Path, required=True)
    ap.add_argument('--vs', type=Path, required=True, help='Direction 1 traced-only selection JSON (its arm = vs, its current = current)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', default='fusion_head')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--prev', type=Path, help="an earlier selection JSON of this script: its arm becomes 'prev' (paired arm-prev)")
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    CTX.update(a=a, meta=dict(train=S.load_meta(a.rows_train / 'overlap'), val=S.load_meta(a.rows_val / 'overlap')))
    hold = sorted(f.stem for f in (a.pred / 'train').glob('*.npz'))
    val = sorted(f.stem for f in (a.pred / 'val').glob('*.npz'))
    vs = json.loads(a.vs.read_text())
    assert sorted(vs['per_volume']) == val, (sorted(vs['per_volume']), val)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    print(f'{a.name}: thresholds on {len(hold)} holdout training volumes {hold}; validation {val}; {workers} workers', flush=True)
    tables = {}
    with mp.get_context('fork').Pool(min(workers, len(hold) * len(KEEP) * 2)) as pool:
        print('A: variant x t_keep (merges at 0.5, no links)', flush=True)
        bA, tables['A'] = search(pool, hold, [(v, k, 0.5, 0.5, None) for v in ('geom', 'strict') for k in KEEP])
        print('B: t_same x t_on', flush=True)
        bB, tables['B'] = search(pool, hold, [(bA[0], bA[1], s, o, None) for s in SAME for o in SAME])
        print('C: links', flush=True)
        bC, tables['C'] = search(pool, hold, [bB] + [(bB[0], bB[1], bB[2], bB[3], (cv, c)) for cv in ('geom', 'strict') for c in CONN])
    CTX['chosen'] = bC
    print(f'CHOSEN on holdout training volumes: {bC}: pooled edge F1 {tables["C"][bC]["edge_f1"]:.4f}', flush=True)
    with mp.get_context('fork').Pool(min(workers, len(val))) as pool:
        ours = dict(pool.map(val_job, val, chunksize=1))
    per = {p: dict(arm=ours[p], current=vs['per_volume'][p]['current'], vs=vs['per_volume'][p]['arm']) for p in val}
    arms = ['arm', 'current', 'vs']
    if a.prev is not None:
        prev = json.loads(a.prev.read_text())
        assert sorted(prev['per_volume']) == val, (sorted(prev['per_volume']), val)
        for p in val:
            per[p]['prev'] = prev['per_volume'][p]['arm']
        arms.append('prev')
    pooled = {arm: M.summary(per, arm, range(len(val))) for arm in arms}
    comp = {'arm-current': M.paired(per, 'arm', 'current'), 'arm-vs': M.paired(per, 'arm', 'vs')}
    if a.prev is not None:
        comp['arm-prev'] = M.paired(per, 'arm', 'prev')
    out = dict(definition=__doc__, arm='fusion_head', name=a.name, chosen=list(map(str, bC)), holdout=hold, val_patients=val,
               train_tables={k: {str(t): r for t, r in tb.items()} for k, tb in tables.items()}, pooled=pooled, paired=comp, per_volume=per,
               vs=dict(arm=vs['arm'], name=vs.get('name'), chosen=vs['chosen'], json=str(a.vs)), pred=str(a.pred), data=str(a.data),
               prev=dict(name=prev.get('name'), chosen=prev.get('chosen'), json=str(a.prev)) if a.prev is not None else None)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for arm, r in pooled.items():
        print(f"POOLED {arm}: node F1 {r['node_f1']:.3f} edge P/R/F1 {r['edge_precision']:.3f}/{r['edge_recall']:.3f}/{r['edge_f1']:.3f} cl P/R "
              f"{r['centreline_precision']:.3f}/{r['centreline_recall']:.3f} |b0| {r['beta0_abs_error']:.1f} |b1| {r['beta1_abs_error']:.1f} "
              f"largest {r['largest_piece_share']:.3f} APLS {r['apls']:.3f}", flush=True)
    for name, c in comp.items():
        print(name, ' '.join(f"{k} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] ({d['higher']}/{len(val)})" for k, d in c.items()), flush=True)
    print(f"assembly seconds per validation volume: {np.mean([ours[p]['assembly_seconds'] for p in val]):.0f}", flush=True)


if __name__ == '__main__':
    main()
