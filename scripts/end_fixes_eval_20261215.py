#!/usr/bin/env python3
"""End fixes (15 Dec 2026, docs/research/end_fixes_20261215.md): pre-registered paired readout of A / B / AB vs ctl.

IXI (IXI-t1-iso0469): stage1_ablations_eval_20261214 protocol. Operating point per arm on train16 (T1 grids, highest
pooled Edge F1, ties by Node F1), the 26 validation volumes scored at it (bidir_compare_20261212._ixi_eval_one, which
now also gives thick / thin node recall on the 2 mm GT, + whole-volume Curve F1), paired bootstrap over subjects
(2,000, seed 261214). ctl = the stage-1 ablations' control decode (same model, same decoder settings).
PARSE (PARSE-t2pilot run, decoded as PARSE-simp2): bidir_compare_20261212 protocol. Operating point per arm on the 8
validation volumes (node grid 0.10-0.50 for every arm and ctl, edge grid of stitch_select_20261202), the 15 gate volumes
scored at it (bidir_compare_20261212._parse_eval_one + thick / thin node recall on the 2 mm GT, thin = r < 1.5 mm),
paired bootstrap over the gate volumes (2,000, seed 261210).
Verdict (pre-registered): better = Edge F1 CI lower bound > 0, or thin_node_recall_g2 CI lower bound > 0 with Edge F1 CI
lower bound > -0.01; worse = Edge F1 CI upper bound < 0; else no detectable difference. Single seed per arm.
usage: end_fixes_eval_20261215.py ixi|parse --out JSON [--workers 20]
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
import bidir_compare_20261212 as BC  # noqa: E402
import stage1_ablations_eval_20261214 as S1E  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import t1_ixi_eval_20261211 as T1E  # noqa: E402
import t2pilot_gate_20261210 as T2P  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
DEC = SCRATCH / 'experiments/gnbm/end_fixes_20261215/decode'
O = SCRATCH / 'experiments/gnbm/dense_graph_20261030'
IXI_ARMS = dict(ctl=(SCRATCH / 'experiments/gnbm/stage1_ablations_20261214/decode/control',
                     O / 'IXI-t1-iso0469/spline6_unet_wide_t1_iso_sig_r1211', O / 'IXI-t1-iso0469/traced_unet_wide_t1_iso_sig_r1211'),
                **{k: (DEC / 'ixi' / k, O / f'IXI-t1-iso0469/spline6_unet_wide_{k}_r1215', O / f'IXI-t1-iso0469/traced_unet_wide_{k}_r1215')
                   for k in ('A', 'B', 'AB')})
PARSE_ARMS = dict(ctl=(DEC / 'parse' / 'ctl', O / 'PARSE-t2pilot/spline6_unet_wide_t2_sig_r1210', O / 'PARSE-t2pilot/traced_unet_wide_t2_sig_r1210'),
                  **{k: (DEC / 'parse' / k, O / f'PARSE-t2pilot/spline6_unet_wide_{k}_r1215', O / f'PARSE-t2pilot/traced_unet_wide_{k}_r1215')
                     for k in ('A', 'B', 'AB')})
PARSE_NODE_GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
PARSE_THIN = 1.5
PARSE_KEYS = BC.PARSE_KEYS + ('thick_node_recall_g2', 'thin_node_recall_g2')
SHOW = ('edge_f1', 'node_f1', 'thin_node_recall_g2', 'thick_node_recall_g2', 'centreline_recall', 'centreline_precision',
        'beta0_abs_error', 'beta1_abs_error', 'radius_mae_mm')


def verdict(c):
    e, t = c['edge_f1']['ci95'], c['thin_node_recall_g2']['ci95']
    if e[0] > 0 or (t[0] > 0 and e[0] > -0.01):
        return 'better'
    if e[1] < 0:
        return 'worse'
    return 'no detectable difference'


def _parse_one(job):
    pid, configs = job
    pid_, out = BC._parse_eval_one((pid, configs))
    M.CTX['source_root'] = T2P.SRC
    q, r, _, _ = T2P.gt_raw(pid)
    gt2 = M.gt_of(pid)[0]
    for name, (d, (t, e)) in configs.items():
        nodes = np.asarray(pickle.loads((Path(d) / f'{pid}.pkl').read_bytes())['per_threshold'][t]['nodes_mm'])
        out[name].update(T1E.g2_node_hits(gt2[0], q, r, nodes, thick=PARSE_THIN))
    return pid_, out


def parse_pooled(rows):
    p = BC.parse_pooled(rows)
    t = lambda k: sum(x[k] for x in rows)  # noqa: E731
    p.update(thick_node_recall_g2=t('thick_g2_nodes_hit') / max(1, t('thick_g2_nodes')),
             thin_node_recall_g2=t('thin_g2_nodes_hit') / max(1, t('thin_g2_nodes')))
    return p


def run_ixi(pool, out):
    arms = {k: v[0] for k, v in IXI_ARMS.items()}
    train16 = sorted(p.stem for p in (arms['ctl'] / 'train16').glob('*.pkl'))
    val = sorted(p.stem for p in (arms['ctl'] / 'val').glob('*.pkl'))
    assert len(train16) == 16 and len(val) == 26
    for n, d in arms.items():
        assert sorted(p.stem for p in (d / 'train16').glob('*.pkl')) == train16 and sorted(p.stem for p in (d / 'val').glob('*.pkl')) == val, n
    chosen, tables = BC.select_thresholds(pool, {n: d / 'train16' for n, d in arms.items()}, train16, T1E.ISO_SRC, T1E.NODE_GRID, T1E.EDGE_GRID)
    print('IXI selection on train16:', chosen, flush=True)
    configs = {n: (str(d / 'val'), chosen[n]) for n, d in arms.items()}
    per = dict(pool.map(S1E._val_one, [(p, configs) for p in val]))
    rows = {n: [per[p][n] for p in val] for n in arms}
    res = dict(dataset='IXI-t1-iso0469', selection='train16', scored='val26', chosen=chosen, train16_tables=tables,
               grid_edge={n: [chosen[n][0] in (min(T1E.NODE_GRID), max(T1E.NODE_GRID)), chosen[n][1] in (min(T1E.EDGE_GRID), max(T1E.EDGE_GRID))] for n in arms},
               pooled={n: S1E.pooled(rows[n]) for n in arms}, paired={}, verdict={},
               training={n: dict(stage1=S1E.training_cost(IXI_ARMS[n][1]), stage2=S1E.training_cost(IXI_ARMS[n][2])) for n in arms},
               per_volume=per)
    for n in arms:
        if n != 'ctl':
            c = S1E.contrast(rows[n], rows['ctl'])
            res['paired'][f'{n}-ctl'], res['verdict'][n] = c, verdict(c)
    return res


def run_parse(pool, out):
    arms = {k: v[0] for k, v in PARSE_ARMS.items()}
    val_pids = sorted(T2P.VAL)
    gate = sorted(json.loads((ROOT / 'experiments/thick_pilot_20261207/select.json').read_text())['gate_patients'])
    for n, d in arms.items():
        assert sorted(p.stem for p in (d / 'val').glob('*.pkl')) == val_pids and sorted(p.stem for p in (d / 'gate').glob('*.pkl')) == gate, n
    chosen, tables = BC.select_thresholds(pool, {n: d / 'val' for n, d in arms.items()}, val_pids, T2P.SRC, PARSE_NODE_GRID, M.EDGE_GRID)
    print('PARSE selection on val8:', chosen, flush=True)
    configs = {n: (str(d / 'gate'), chosen[n]) for n, d in arms.items()}
    per = dict(pool.map(_parse_one, [(p, configs) for p in gate]))
    rows = {n: [per[p][n] for p in gate] for n in arms}
    res = dict(dataset='PARSE-t2pilot', selection='val8', scored='gate15', chosen=chosen, val8_tables=tables,
               grid_edge={n: [chosen[n][0] in (min(PARSE_NODE_GRID), max(PARSE_NODE_GRID)), chosen[n][1] in (min(M.EDGE_GRID), max(M.EDGE_GRID))] for n in arms},
               pooled={n: parse_pooled(rows[n]) for n in arms}, paired={}, verdict={},
               training={n: dict(stage1=S1E.training_cost(PARSE_ARMS[n][1]), stage2=S1E.training_cost(PARSE_ARMS[n][2])) for n in arms},
               per_volume=per)
    for n in arms:
        if n != 'ctl':
            c = BC.bootstrap_contrast(rows[n], rows['ctl'], parse_pooled, PARSE_KEYS, seed=261210)
            res['paired'][f'{n}-ctl'], res['verdict'][n] = c, verdict(c)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ds', choices=('ixi', 'parse'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=20)
    a = ap.parse_args()
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        res = run_ixi(pool, a.out) if a.ds == 'ixi' else run_parse(pool, a.out)
    res.update(definition=__doc__, seconds=time.time() - t0)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    for n, p in res['pooled'].items():
        print(f"{n} @ {res['chosen'][n]}: " + ' '.join(f"{k} {p[k]:.4f}" for k in SHOW if k in p), flush=True)
    for key, c in res['paired'].items():
        print(f"{key} [{res['verdict'][key.split('-')[0]]}]: " + ' '.join(
            f"{k} {c[k]['diff']:+.4f} [{c[k]['ci95'][0]:+.4f}, {c[k]['ci95'][1]:+.4f}]" for k in SHOW if k in c), flush=True)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
