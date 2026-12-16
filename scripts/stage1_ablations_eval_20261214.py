#!/usr/bin/env python3
"""Stage-1 ablations (14 Dec 2026, docs/research/stage1_ablations_20261214.md): pre-registered paired CPU evaluation.

Every arm (and the control) is a whole-volume fuse-and-decode of IXI-t1-iso0469 (direction1_volume_decode_20261202.py,
--save-radius --bidirectional-edges, node thresholds 0.15-0.50, sources_iso0469_20261211) with <arm>/train16 (the 16
training volumes of the T1 protocol) and <arm>/val (the 26 validation volumes). Test volumes are never read.
1. Operating point per arm on train16 only: NODE_GRID x EDGE_GRID of t1_ixi_eval_20261211 (as the T1 control),
   frozen scorer (stitch_select_20261202.graph_d1 traced-only, 2 mm cleaning, stitch_volume_20261112.score vs the 2 mm
   volume GT); highest pooled Edge F1, ties by Node F1 (bidir_compare_20261212.select_thresholds).
2. The 26 validation volumes, each arm at its own operating point: bidir_compare_20261212._ixi_eval_one (Edge / Node
   F1, P, R; centreline P / R at 1.5 mm; |d beta0|, |d beta1|; thick (GT r >= 1.4 mm) and thin node recall; radius MAE)
   + whole-volume Curve F1 (option_a_eval_20261213._curve_counts: degree-2 contracted branches, 0.25 mm samples, 1.0 mm).
3. Paired bootstrap over the 26 subjects (2,000 resamples, seed 261214, pooled metrics recomputed per resample):
   arm - control for every metric. Decision rule (pre-registered): 'better' = Edge F1 CI lower bound > 0, or
   Curve F1 CI lower bound > 0 with Edge F1 CI lower bound > -0.01; 'worse' = Edge F1 CI upper bound < 0; else
   'no detectable difference'. Single seed, validation only.
4. Training cost per arm from the runs' training.jsonl: median s/update (100-update gaps) and wall seconds per stage.
usage: stage1_ablations_eval_20261214.py --arm NAME=DECODE_DIR[:S1_RUN_DIR:S2_RUN_DIR] ... --control NAME --out JSON
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import bidir_compare_20261212 as BC  # noqa: E402
import option_a_eval_20261213 as OA  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import t1_ixi_eval_20261211 as T1E  # noqa: E402

KEYS = BC.IXI_KEYS + ('curve_f1', 'curve_precision', 'curve_recall')
SEED, N_BOOT = 261214, 2000


def _val_one(job):
    pid, configs = job
    pid, out = BC._ixi_eval_one((pid, configs))
    M.CTX['source_root'] = T1E.ISO_SRC
    gt2 = M.gt_of(pid)[0]
    for name, (d, (t, e)) in configs.items():
        out[name].update(OA._curve_counts(M.graph_d1(Path(d), pid, t, e, {}, traced_only=True), gt2))
    print(f'VAL {pid}: ' + ' '.join(f"{n} eF1 {BC.ixi_pooled([o])['edge_f1']:.3f}" for n, o in out.items()), flush=True)
    return pid, out


def pooled(rows):
    p = BC.ixi_pooled(rows)
    cp = sum(r['curve_pred_ok'] for r in rows) / max(1, sum(r['curve_pred_tot'] for r in rows))
    cr = sum(r['curve_gt_ok'] for r in rows) / max(1, sum(r['curve_gt_tot'] for r in rows))
    p.update(curve_precision=float(cp), curve_recall=float(cr), curve_f1=float(2 * cp * cr / (cp + cr)) if cp + cr > 0 else 0.0)
    return p


def contrast(rows_a, rows_b):
    n = len(rows_a)
    pa, pb = pooled(rows_a), pooled(rows_b)
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(n, size=n) for _ in range(N_BOOT)]
    ba = [pooled([rows_a[i] for i in ix]) for ix in idx]
    bb = [pooled([rows_b[i] for i in ix]) for ix in idx]
    sa, sb = [pooled([r]) for r in rows_a], [pooled([r]) for r in rows_b]
    out = {}
    for k in KEYS:
        d = [x[k] - y[k] for x, y in zip(ba, bb)]
        out[k] = dict(arm=pa[k], control=pb[k], diff=pa[k] - pb[k], ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                      higher=int(sum(x[k] > y[k] for x, y in zip(sa, sb))), lower=int(sum(x[k] < y[k] for x, y in zip(sa, sb))), n=n)
    return out


def verdict(c):
    e, cf = c['edge_f1']['ci95'], c['curve_f1']['ci95']
    if e[0] > 0 or (cf[0] > 0 and e[0] > -0.01):
        return 'better'
    if e[1] < 0:
        return 'worse'
    return 'no detectable difference'


def training_cost(run_dir):
    if not run_dir:
        return None
    f = Path(run_dir) / 'training.jsonl'
    if not f.exists():
        return dict(run=str(run_dir), missing=True)
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    gaps = [(b['seconds'] - a['seconds']) / (b['step'] - a['step']) for a, b in zip(rows, rows[1:]) if b['step'] > a['step']]
    return dict(run=str(run_dir), updates=rows[-1]['step'], wall_seconds=rows[-1]['seconds'],
                median_s_per_update=float(np.median(gaps)) if gaps else None, max_memory_gb=max(r.get('max_memory_gb', 0) for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True, help='NAME=DECODE_DIR[:S1_RUN_DIR:S2_RUN_DIR]')
    ap.add_argument('--control', default='control')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=20)
    a = ap.parse_args()
    arms, runs = {}, {}
    for spec in a.arm:
        name, rest = spec.split('=', 1)
        parts = rest.split(':')
        arms[name] = Path(parts[0])
        runs[name] = parts[1:3] if len(parts) >= 3 else [None, None]
    assert a.control in arms
    train16 = sorted(p.stem for p in (arms[a.control] / 'train16').glob('*.pkl'))
    val = sorted(p.stem for p in (arms[a.control] / 'val').glob('*.pkl'))
    assert len(train16) == 16 and len(val) == 26 and not set(train16) & set(val), (len(train16), len(val))
    for name, d in arms.items():
        assert sorted(p.stem for p in (d / 'train16').glob('*.pkl')) == train16, name
        assert sorted(p.stem for p in (d / 'val').glob('*.pkl')) == val, name
    t0 = time.time()
    with mp.get_context('fork').Pool(a.workers) as pool:
        chosen, tables = BC.select_thresholds(pool, {n: d / 'train16' for n, d in arms.items()}, train16, T1E.ISO_SRC,
                                              T1E.NODE_GRID, T1E.EDGE_GRID)
        print(f'selection on train16 ({time.time() - t0:.0f} s): {chosen}', flush=True)
        configs = {n: (str(d / 'val'), chosen[n]) for n, d in arms.items()}
        per = dict(pool.map(_val_one, [(p, configs) for p in val]))
    for p in val:
        for n in arms:
            assert per[p][n]['bidirectional_edges'] and per[p][n]['has_radius'], (n, p)
    rows = {n: [per[p][n] for p in val] for n in arms}
    res = dict(definition=__doc__, control=a.control, train16=train16, val=val, chosen=chosen, train16_tables=tables,
               pooled={n: pooled(rows[n]) for n in arms}, radius_by_bin={n: T1E.radius_bins(rows[n]) for n in arms},
               paired={}, verdict={}, training={n: dict(stage1=training_cost(runs[n][0]), stage2=training_cost(runs[n][1])) for n in arms},
               bootstrap=dict(resamples=N_BOOT, seed=SEED), per_volume=per, seconds=time.time() - t0)
    for n in arms:
        if n == a.control:
            continue
        c = contrast(rows[n], rows[a.control])
        res['paired'][f'{n}-{a.control}'] = c
        res['verdict'][n] = verdict(c)
    a.out.write_text(json.dumps(res, indent=1))
    show = ('edge_f1', 'node_f1', 'curve_f1', 'centreline_precision', 'centreline_recall', 'thick_node_recall', 'thin_node_recall',
            'radius_mae_mm', 'beta0_abs_error', 'beta1_abs_error')
    for n in arms:
        print(f"{n} @ {chosen[n]}: " + ' '.join(f"{k} {res['pooled'][n][k]:.4f}" for k in show), flush=True)
    for key, c in res['paired'].items():
        print(f"{key} [{res['verdict'][key.split('-')[0]]}]: " + ' '.join(
            f"{k} {c[k]['diff']:+.4f} [{c[k]['ci95'][0]:+.4f}, {c[k]['ci95'][1]:+.4f}] ({c[k]['higher']}/{c[k]['n']})" for k in show), flush=True)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
