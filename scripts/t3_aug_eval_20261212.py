#!/usr/bin/env python3
"""Track A (T3 scale augmentation {0.71, 1.0, 1.41}, 12 Dec 2026) paired CPU evaluation.

All arms evaluated with --save-radius --bidirectional-edges decode outputs:
1. PARSE: t3_aug vs sig (PARSE-t2pilot sig bidir baseline).
   - Threshold selection per arm on the 8 PARSE validation volumes (1.0x):
     NODE_GRID x EDGE_GRID (traced_only, 2 mm cleaning, highest pooled Edge F1, ties Node F1).
   - Paired evaluation on the 15 PARSE gate volumes at each arm's chosen operating point across:
     * nominal (1.0x, 0.500 mm)
     * 0.71x (0.355 mm)
     * 1.41x (0.705 mm)
   - Paired bootstrap CIs (2000 draws, seed 261210): t3_aug - sig at each scale + scale drop (0.71x - 1.0x, 1.41x - 1.0x).
2. IXI: t3_aug vs iso_sig (IXI-t1-iso0469 iso_sig bidir baseline).
   - Threshold selection per arm on the 16 IXI training volumes (train16, 1.0x):
     IXI_NODE_GRID x EDGE_GRID.
   - Paired evaluation on the 26 IXI validation volumes (1.0x) at each arm's chosen operating point.
   - Paired evaluation on the 15 TopBrain MRA training volumes (zero-shot, legacy_mad_clip_v1_nonzero) at each arm's
     IXI-chosen operating point across tb_native, tb_iso0332 (k=2 rule 0.332 mm), and tb_iso0469 (0.469 mm).
   - Paired bootstrap CIs (2000 draws, seed 261211): t3_aug - iso_sig on IXI val and each TopBrain MRA spacing.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import bidir_compare_20261212 as BC  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import radius_metric_20261216 as RM  # noqa: E402
import t1_ixi_eval_20261211 as T1E  # noqa: E402
import t2pilot_gate_20261210 as T2P  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
PARSE_BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
PARSE_SRC_10 = T2P.SRC
PARSE_SRC_071 = PARSE_BASE / 'sources_gate_0355_20261212'
PARSE_SRC_141 = PARSE_BASE / 'sources_gate_0705_20261212'
TB_ISO0332 = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrainMRA_t4v2_iso0332_20261212')

TB_KEYS = (
    'edge_f1', 'edge_precision', 'edge_recall',
    'node_f1', 'node_precision', 'node_recall',
    'centreline_precision', 'centreline_recall',
    'beta0_abs_error', 'beta1_abs_error',
)


def _bootstrap_contrast(rows_a, rows_b, pool_fn, keys, seed, label_a='a', label_b='b', n_boot=2000):
    assert len(rows_a) == len(rows_b)
    n = len(rows_a)
    pa_pt = pool_fn(rows_a)
    pb_pt = pool_fn(rows_b)
    rng = np.random.default_rng(seed)
    idxs = [rng.integers(n, size=n) for _ in range(n_boot)]
    ba = [pool_fn([rows_a[i] for i in ix]) for ix in idxs]
    bb = [pool_fn([rows_b[i] for i in ix]) for ix in idxs]
    sa = [pool_fn([rows_a[i]]) for i in range(n)]
    sb = [pool_fn([rows_b[i]]) for i in range(n)]
    out = {}
    for k in keys:
        diffs = [float(x[k] - y[k]) for x, y in zip(ba, bb)]
        out[k] = {
            label_a: float(pa_pt[k]),
            label_b: float(pb_pt[k]),
            'diff': float(pa_pt[k] - pb_pt[k]),
            'ci95': [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            'higher': int(sum(x[k] > y[k] for x, y in zip(sa, sb))),
            'lower': int(sum(x[k] < y[k] for x, y in zip(sa, sb))),
            'n': n,
        }
    return out


def _parse_scale_eval_one(job):
    pid, configs, src_root_str = job
    src_root = Path(src_root_str)
    M.CTX['source_root'] = src_root

    # Raw native GT in world coords, mapped into resampled decoder frame (world - resamp_aff[:3, 3])
    q_nat, r, gn_nat, nat_aff = T2P.gt_raw(pid)
    q_world = q_nat + nat_aff[:3, 3]
    gn_world = gn_nat + nat_aff[:3, 3]
    resamp_img = nib.load(str(src_root / 'seg' / f'{pid}.nii.gz'))
    aff = resamp_img.affine
    resamp_shape = tuple(int(x) for x in resamp_img.shape)
    q = q_world - aff[:3, 3]
    gn = gn_world - aff[:3, 3]

    gt2 = M.gt_of(pid)[0]
    qt = cKDTree(q)
    jg = qt.query(gn)[1]
    g_thick, g_thick8 = r[jg] >= T2P.THICK, r[jg] >= T2P.THICK8
    s5, s8 = r >= T2P.THICK, r >= T2P.THICK8
    inv = np.linalg.inv(aff)
    vox = np.rint(q_world @ inv[:3, :3].T + inv[:3, 3]).astype(int)
    rbin = np.clip(np.digitize(r, T2P.RBINS) - 1, 0, len(T2P.RBINS) - 2)

    out = {}
    for cname, (d_str, (t, e)) in configs.items():
        d = Path(d_str)
        doc = pickle.loads((d / f'{pid}.pkl').read_bytes())
        res = doc['per_threshold'][t]
        nodes = np.asarray(res['nodes_mm'])
        hit = cKDTree(nodes).query(gn)[0] <= np.maximum(2.0, r[jg]) if len(nodes) else np.zeros(len(gn), bool)
        dn, jn = qt.query(nodes) if len(nodes) else (np.zeros(0), np.zeros(0, int))
        inside = (dn <= np.maximum(1.5, r[jn])) & (r[jn] >= T2P.THICK) if len(nodes) else np.zeros(0, bool)
        g = M.graph_d1(d, pid, t, e, {}, traced_only=True)
        pts = np.concatenate([S.densify(np.asarray(pl, float), 0.25) for _, _, pl in g[1]]) if g[1] else np.zeros((1, 3)) + 1e9
        drawn = cKDTree(pts).query(q)[0] <= np.maximum(1.5, r)
        with np.load(d / f'{pid}-centreline.npz') as z:
            cl = z['prob_u8']
        assert tuple(cl.shape) == resamp_shape, (pid, cl.shape, resamp_shape)
        v = np.clip(vox, 0, np.asarray(cl.shape) - 1)
        mapon = cl[tuple(v.T)] >= 128
        del cl
        sc, tr, cur = np.asarray(res['scores']), np.asarray(res['traced']).astype(bool), np.asarray(res['curves_mm'])
        keep = (sc >= e) & tr
        rad_err = RM.radius_errors(res, e, q, r)  # 16 Dec 2026: shared audit-fixed metric (scripts/radius_metric_20261216.py)
        ok = np.isfinite(rad_err)
        out[cname] = dict(
            threshold=[t, e],
            bidirectional_edges=bool(doc.get('bidirectional_edges', False)),
            thick_gt_nodes=int(g_thick.sum()),
            thick_gt_nodes_hit=int((hit & g_thick).sum()),
            thick8_gt_nodes=int(g_thick8.sum()),
            thick8_gt_nodes_hit=int((hit & g_thick8).sum()),
            thick_pred_nodes=int(inside.sum()),
            thick_mm=float(s5.sum() * 0.5),
            thick8_mm=float(s8.sum() * 0.5),
            drawn5_mm=float((drawn & s5).sum() * 0.5),
            drawn8_mm=float((drawn & s8).sum() * 0.5),
            map5_mm=float((mapon & s5).sum() * 0.5),
            map8_mm=float((mapon & s8).sum() * 0.5),
            radius_err_sum=float(rad_err[ok].sum()),
            radius_n=int(ok.sum()),
            radius_gt_n=int(len(q)),
            radius_bins=[[float(rad_err[ok & (rbin == b)].sum()), int((ok & (rbin == b)).sum()), int((rbin == b).sum())] for b in range(len(T2P.RBINS) - 1)],
            has_radius='radius_mm' in res,
            score=S.score(g, gt2),
        )
    return pid, out


def eval_parse(pool, a):
    val_pids = sorted(T2P.VAL)
    gate_pids = sorted(json.loads(a.select.read_text())['gate_patients'])
    assert not (set(val_pids) & set(gate_pids))

    t0 = time.time()
    chosen, tables = BC.select_thresholds(
        pool,
        {'sig': a.parse_sig_10 / 'val', 't3_aug': a.parse_t3 / 'val'},
        val_pids,
        PARSE_SRC_10,
        T2P.NODE_GRID,
        T2P.EDGE_GRID,
    )
    print(f'PARSE val selection ({len(val_pids)} vols): sig={chosen["sig"]}, t3_aug={chosen["t3_aug"]} ({time.time() - t0:.0f}s)', flush=True)

    scales = {
        '1.0x': (PARSE_SRC_10, a.parse_sig_10 / 'gate', a.parse_t3 / 'gate'),
        '0.71x': (PARSE_SRC_071, a.parse_sig_rob / 'gate_071', a.parse_t3_071),
        '1.41x': (PARSE_SRC_141, a.parse_sig_rob / 'gate_141', a.parse_t3 / 'gate_141'),
    }

    by_scale = {}
    rows_all = {}
    for sname, (src_root, d_sig, d_t3) in scales.items():
        for arm_d in (d_sig, d_t3):
            assert sorted(p.stem for p in arm_d.glob('*.pkl')) == gate_pids, f'missing gate pkls in {arm_d}'
        configs = {'sig': (str(d_sig), chosen['sig']), 't3_aug': (str(d_t3), chosen['t3_aug'])}
        per = dict(pool.map(_parse_scale_eval_one, [(p, configs, str(src_root)) for p in gate_pids]))
        for p in gate_pids:
            for arm in ('sig', 't3_aug'):
                assert per[p][arm]['bidirectional_edges'], f'{sname} {arm} {p} not bidirectional_edges'
        rows = {arm: [per[p][arm] for p in gate_pids] for arm in ('sig', 't3_aug')}
        rows_all[sname] = rows
        pool_ = {arm: BC.parse_pooled(rows[arm]) for arm in ('sig', 't3_aug')}
        rbins = {arm: T2P.radius_bins(rows[arm]) for arm in ('sig', 't3_aug')}
        paired = {
            't3_aug-sig': _bootstrap_contrast(rows['t3_aug'], rows['sig'], BC.parse_pooled, BC.PARSE_KEYS, seed=261210, label_a='t3_aug', label_b='sig'),
        }
        by_scale[sname] = dict(pooled=pool_, radius_by_bin=rbins, paired=paired, per_volume=per)

    # Scale-drop robustness (0.71x - 1.0x and 1.41x - 1.0x within each arm)
    scale_drops = {}
    for arm in ('sig', 't3_aug'):
        scale_drops[arm] = {
            '0.71x-1.0x': _bootstrap_contrast(rows_all['0.71x'][arm], rows_all['1.0x'][arm], BC.parse_pooled, BC.PARSE_KEYS, seed=261210, label_a='0.71x', label_b='1.0x'),
            '1.41x-1.0x': _bootstrap_contrast(rows_all['1.41x'][arm], rows_all['1.0x'][arm], BC.parse_pooled, BC.PARSE_KEYS, seed=261210, label_a='1.41x', label_b='1.0x'),
        }

    return dict(
        val_patients=val_pids,
        gate_patients=gate_pids,
        chosen=chosen,
        val_tables=tables,
        scales=by_scale,
        scale_drops=scale_drops,
    )


def _tb_score_one(job):
    pid, configs, src_root_str = job
    M.CTX['source_root'] = Path(src_root_str)
    gt = M.gt_of(pid)[0]
    out = {}
    for arm, (d_str, (t, e)) in configs.items():
        d = Path(d_str)
        doc = pickle.loads((d / f'{pid}.pkl').read_bytes())
        g = M.graph_d1(d, pid, t, e, {}, traced_only=True)
        out[arm] = dict(
            threshold=[t, e],
            bidirectional_edges=bool(doc.get('bidirectional_edges', False)),
            score=S.score(g, gt),
        )
    return pid, out


def _tb_pooled(rows):
    p = S.pooled([x['score'] for x in rows])
    return {k: float(p[k]) for k in TB_KEYS}


def eval_ixi(pool, a):
    train16 = sorted(p.stem for p in (a.ixi_iso_sig / 'train16').glob('*.pkl'))
    val_pids = sorted(p.stem for p in (a.ixi_iso_sig / 'val').glob('*.pkl'))
    assert len(train16) == 16 and len(val_pids) == 26
    assert sorted(p.stem for p in (a.ixi_t3 / 'train16').glob('*.pkl')) == train16
    assert sorted(p.stem for p in (a.ixi_t3 / 'val').glob('*.pkl')) == val_pids
    assert not (set(train16) & set(val_pids))

    t0 = time.time()
    chosen, tables = BC.select_thresholds(
        pool,
        {'iso_sig': a.ixi_iso_sig / 'train16', 't3_aug': a.ixi_t3 / 'train16'},
        train16,
        T1E.ISO_SRC,
        T1E.NODE_GRID,
        T1E.EDGE_GRID,
    )
    print(f'IXI train16 selection ({len(train16)} vols): iso_sig={chosen["iso_sig"]}, t3_aug={chosen["t3_aug"]} ({time.time() - t0:.0f}s)', flush=True)

    configs = {'iso_sig': (str(a.ixi_iso_sig / 'val'), chosen['iso_sig']), 't3_aug': (str(a.ixi_t3 / 'val'), chosen['t3_aug'])}
    per_val = dict(pool.map(BC._ixi_eval_one, [(p, configs) for p in val_pids]))
    for p in val_pids:
        for arm in ('iso_sig', 't3_aug'):
            assert per_val[p][arm]['bidirectional_edges'], f'IXI val {arm} {p} not bidirectional_edges'

    rows_val = {arm: [per_val[p][arm] for p in val_pids] for arm in ('iso_sig', 't3_aug')}
    pool_val = {arm: BC.ixi_pooled(rows_val[arm]) for arm in ('iso_sig', 't3_aug')}
    rbins_val = {arm: T1E.radius_bins(rows_val[arm]) for arm in ('iso_sig', 't3_aug')}
    paired_val = {
        't3_aug-iso_sig': _bootstrap_contrast(rows_val['t3_aug'], rows_val['iso_sig'], BC.ixi_pooled, BC.IXI_KEYS, seed=261211, label_a='t3_aug', label_b='iso_sig'),
    }

    # TopBrain MRA zero-shot transfer across tb_native, tb_iso0332 (0.332 mm), tb_iso0469 (0.469 mm)
    tb_spacings = {
        'tb_native': T1E.TB_NAT,
        'tb_iso0332': TB_ISO0332,
        'tb_iso0469': T1E.TB_ISO,
    }
    tb_res = {}
    tb_rows_all = {}
    for sp_name, src_root in tb_spacings.items():
        d_iso = a.tb_iso_sig / sp_name
        d_t3 = a.tb_t3 / sp_name
        pids_tb = sorted(p.stem for p in d_t3.glob('*.pkl'))
        assert len(pids_tb) == 15 and sorted(p.stem for p in d_iso.glob('*.pkl')) == pids_tb, (sp_name, len(pids_tb))
        cfgs = {'iso_sig': (str(d_iso), chosen['iso_sig']), 't3_aug': (str(d_t3), chosen['t3_aug'])}
        per_tb = dict(pool.map(_tb_score_one, [(p, cfgs, str(src_root)) for p in pids_tb]))
        for p in pids_tb:
            for arm in ('iso_sig', 't3_aug'):
                assert per_tb[p][arm]['bidirectional_edges'], f'TopBrain {sp_name} {arm} {p} not bidirectional_edges'
        rows_tb = {arm: [per_tb[p][arm] for p in pids_tb] for arm in ('iso_sig', 't3_aug')}
        tb_rows_all[sp_name] = rows_tb
        tb_res[sp_name] = dict(
            volumes=pids_tb,
            pooled={arm: _tb_pooled(rows_tb[arm]) for arm in ('iso_sig', 't3_aug')},
            paired={'t3_aug-iso_sig': _bootstrap_contrast(rows_tb['t3_aug'], rows_tb['iso_sig'], _tb_pooled, TB_KEYS, seed=261211, label_a='t3_aug', label_b='iso_sig')},
            per_volume=per_tb,
        )

    tb_spacing_contrasts = {}
    for arm in ('iso_sig', 't3_aug'):
        tb_spacing_contrasts[arm] = {
            'tb_iso0332-tb_native': _bootstrap_contrast(tb_rows_all['tb_iso0332'][arm], tb_rows_all['tb_native'][arm], _tb_pooled, TB_KEYS, seed=261211, label_a='tb_iso0332', label_b='tb_native'),
            'tb_iso0469-tb_native': _bootstrap_contrast(tb_rows_all['tb_iso0469'][arm], tb_rows_all['tb_native'][arm], _tb_pooled, TB_KEYS, seed=261211, label_a='tb_iso0469', label_b='tb_native'),
            'tb_iso0332-tb_iso0469': _bootstrap_contrast(tb_rows_all['tb_iso0332'][arm], tb_rows_all['tb_iso0469'][arm], _tb_pooled, TB_KEYS, seed=261211, label_a='tb_iso0332', label_b='tb_iso0469'),
        }

    return dict(
        train16_patients=train16,
        val_patients=val_pids,
        chosen=chosen,
        train16_tables=tables,
        validation=dict(pooled=pool_val, radius_by_bin=rbins_val, paired=paired_val, per_volume=per_val),
        topbrain=dict(spacings=tb_res, spacing_contrasts=tb_spacing_contrasts),
    )


def print_parse(res):
    print('\n=== PARSE T3 scale augmentation (15 gate vols, bidir) ===', flush=True)
    print(f'chosen on 8 val vols: sig={res["chosen"]["sig"]}, t3_aug={res["chosen"]["t3_aug"]}', flush=True)
    metrics = ('edge_f1', 'node_f1', 'centreline_recall', 'thick_node_recall', 'drawn_ge5', 'radius_mae_mm')
    for sname in ('1.0x', '0.71x', '1.41x'):
        s = res['scales'][sname]
        print(f'  [{sname}]', flush=True)
        for arm in ('sig', 't3_aug'):
            p = s['pooled'][arm]
            print(f'    {arm:8s}: ' + ' | '.join(f'{m}={p[m]:.4f}' for m in metrics), flush=True)
        c = s['paired']['t3_aug-sig']
        print('    CONTRAST t3_aug - sig: ' + ' | '.join(
            f'{m} {c[m]["diff"]:+.4f} [{c[m]["ci95"][0]:+.4f}, {c[m]["ci95"][1]:+.4f}] ({c[m]["higher"]}/{c[m]["n"]})'
            for m in metrics
        ), flush=True)


def print_ixi(res):
    print('\n=== IXI T3 scale augmentation (26 val vols + 15 TopBrain MRA vols, bidir) ===', flush=True)
    print(f'chosen on 16 train vols: iso_sig={res["chosen"]["iso_sig"]}, t3_aug={res["chosen"]["t3_aug"]}', flush=True)
    v = res['validation']
    metrics = ('edge_f1', 'node_f1', 'centreline_recall', 'thick_node_recall', 'thin_node_recall', 'radius_mae_mm')
    print('  [IXI val 1.0x]', flush=True)
    for arm in ('iso_sig', 't3_aug'):
        p = v['pooled'][arm]
        print(f'    {arm:8s}: ' + ' | '.join(f'{m}={p[m]:.4f}' for m in metrics), flush=True)
    c = v['paired']['t3_aug-iso_sig']
    print('    CONTRAST t3_aug - iso_sig: ' + ' | '.join(
        f'{m} {c[m]["diff"]:+.4f} [{c[m]["ci95"][0]:+.4f}, {c[m]["ci95"][1]:+.4f}] ({c[m]["higher"]}/{c[m]["n"]})'
        for m in metrics
    ), flush=True)
    tb_m = ('edge_f1', 'node_f1', 'centreline_precision', 'centreline_recall')
    for sp in ('tb_native', 'tb_iso0332', 'tb_iso0469'):
        s = res['topbrain']['spacings'][sp]
        print(f'  [TopBrain MRA {sp}]', flush=True)
        for arm in ('iso_sig', 't3_aug'):
            p = s['pooled'][arm]
            print(f'    {arm:8s}: ' + ' | '.join(f'{m}={p[m]:.4f}' for m in tb_m), flush=True)
        c = s['paired']['t3_aug-iso_sig']
        print('    CONTRAST t3_aug - iso_sig: ' + ' | '.join(
            f'{m} {c[m]["diff"]:+.4f} [{c[m]["ci95"][0]:+.4f}, {c[m]["ci95"][1]:+.4f}] ({c[m]["higher"]}/{c[m]["n"]})'
            for m in tb_m
        ), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parse-sig-10', type=Path, default=SCRATCH / 'experiments/gnbm/bidir_eval_20261212/parse_sig')
    ap.add_argument('--parse-sig-rob', type=Path, default=SCRATCH / 'experiments/gnbm/t3_aug_20261212/parse_decode/sig')
    ap.add_argument('--parse-t3', type=Path, default=SCRATCH / 'experiments/gnbm/t3_aug_20261212/parse_decode/t3_aug')
    ap.add_argument('--parse-t3-071', type=Path, default=SCRATCH / 'experiments/gnbm/t3_aug_20261212/parse_decode/t3_aug/gate_071')
    ap.add_argument('--ixi-iso-sig', type=Path, default=SCRATCH / 'experiments/gnbm/bidir_eval_20261212/ixi_iso_sig')
    ap.add_argument('--ixi-t3', type=Path, default=SCRATCH / 'experiments/gnbm/t3_aug_20261212/ixi_decode/t3_aug')
    ap.add_argument('--tb-iso-sig', type=Path, default=SCRATCH / 'experiments/gnbm/t3_aug_20261212/ixi_decode/topbrain_iso_sig')
    ap.add_argument('--tb-t3', type=Path, default=SCRATCH / 'experiments/gnbm/t3_aug_20261212/ixi_decode/topbrain_t3_aug')
    ap.add_argument('--select', type=Path, default=T2P.SELECT)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '16')))
    a = ap.parse_args()

    out = dict(definition=__doc__, bootstrap=dict(resamples=2000, parse_seed=261210, ixi_seed=261211))
    with mp.get_context('fork').Pool(a.workers) as pool:
        parse_res = eval_parse(pool, a)
        out['parse'] = parse_res
        print_parse(parse_res)
        ixi_res = eval_ixi(pool, a)
        out['ixi'] = ixi_res
        print_ixi(ixi_res)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(f'\nWrote {a.out}', flush=True)


if __name__ == '__main__':
    main()
