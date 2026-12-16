#!/usr/bin/env python3
"""Paired comparison (12 Dec 2026, CPU): bidirectional (a->b, b->a) edge-logit and log-radius averaging
vs existing single-direction decodes (zero retraining).

Evaluates:
1. PARSE `sig` (PARSE-simp2 / traced_unet_wide_t2_sig_r1210):
   - Threshold selection on the 8 validation volumes (NODE_GRID x EDGE_GRID, highest pooled Edge F1, ties Node F1).
   - Paired evaluation on the 15 gate volumes (`experiments/thick_pilot_20261207/select.json`):
     * reselected operating points (`bidir @ chosen_bidir` - `single @ chosen_single`)
     * matched operating point (`bidir @ 0.20/0.50` - `single @ 0.20/0.50`)
   - Metrics: Edge F1 (P/R), Node F1 (P/R), Cl Recall (P), |Δβ₀|, |Δβ₁|, thick_node_recall, drawn_ge5, Radius MAE.
2. IXI `iso_sig` (IXI-t1-iso0469 / traced_unet_wide_t1_iso_sig_r1211):
   - Threshold selection on the 16 train16 volumes (IXI_NODE_GRID x EDGE_GRID).
   - Paired evaluation on the 26 validation volumes:
     * reselected operating points (`bidir @ chosen_bidir` - `single @ chosen_single`)
     * matched operating point (`bidir @ 0.30/0.75` - `single @ 0.30/0.75`)
   - Metrics: Edge F1 (P/R), Node F1 (P/R), Cl Recall (P), |Δβ₀|, |Δβ₁|, thick_node_recall, thin_node_recall,
     drawn_ge1p4, drawn_lt1p4, Radius MAE.

Paired bootstrap: 2000 resamples over subjects, reporting point difference (bidir - single), 95% CI, and subject wins.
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
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import radius_metric_20261216 as RM  # noqa: E402
import t1_ixi_eval_20261211 as T1E  # noqa: E402
import t2pilot_gate_20261210 as T2P  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
DEFAULT_PARSE_SINGLE = SCRATCH / 'experiments/gnbm/t2pilot_20261210/decode/sig'
DEFAULT_PARSE_BIDIR = SCRATCH / 'experiments/gnbm/bidir_eval_20261212/parse_sig'
DEFAULT_IXI_SINGLE = SCRATCH / 'experiments/gnbm/t1_ixi_20261211/decode/iso_sig'
DEFAULT_IXI_BIDIR = SCRATCH / 'experiments/gnbm/bidir_eval_20261212/ixi_iso_sig'

PARSE_KEYS = (
    'edge_f1', 'edge_precision', 'edge_recall',
    'node_f1', 'node_precision', 'node_recall',
    'centreline_recall', 'centreline_precision',
    'beta0_abs_error', 'beta1_abs_error',
    'thick_node_recall', 'thick_node_recall_ge8', 'thick_nodes_per_100mm',
    'drawn_ge5', 'drawn_ge8', 'map_ge5', 'map_ge8',
    'radius_mae_mm',
)
IXI_KEYS = (
    'edge_f1', 'edge_precision', 'edge_recall',
    'node_f1', 'node_precision', 'node_recall',
    'centreline_recall', 'centreline_precision',
    'beta0_abs_error', 'beta1_abs_error',
    'thick_node_recall', 'thin_node_recall',
    'thick_node_recall_g2', 'thin_node_recall_g2',
    'drawn_ge1p4', 'drawn_lt1p4',
    'radius_mae_mm',
)

def _select_one(job):
    arm, d_str, pid, source_root, node_grid, edge_grid = job
    M.CTX['source_root'] = source_root
    gt = M.gt_of(pid)[0]
    d = Path(d_str)
    cache, res = {}, {}
    for t in node_grid:
        for e in edge_grid:
            res[f'{t:g}/{e:g}'] = {
                k: int(v) for k, v in S.score(M.graph_d1(d, pid, t, e, cache, traced_only=True), gt).items()
            }
    return arm, pid, res


def select_thresholds(pool, arm_dirs, pids, source_root, node_grid, edge_grid):
    jobs = [(arm, str(d), p, source_root, node_grid, edge_grid) for arm, d in arm_dirs.items() for p in pids]
    sel = pool.map(_select_one, jobs)
    chosen, tables = {}, {}
    for arm in arm_dirs:
        per = {p: res for arm_, p, res in sel if arm_ == arm}
        table = {}
        for key in per[pids[0]]:
            pp = S.pooled([per[p][key] for p in pids])
            table[key] = dict(
                edge_f1=float(pp['edge_f1']),
                node_f1=float(pp['node_f1']),
                centreline_recall=float(pp['centreline_recall']),
            )
        best = max(table, key=lambda k: (round(table[k]['edge_f1'], 6), table[k]['node_f1']))
        chosen[arm] = [float(x) for x in best.split('/')]
        tables[arm] = table
    return chosen, tables


def _parse_eval_one(job):
    pid, configs = job
    M.CTX['source_root'] = T2P.SRC
    q, r, gn, aff = T2P.gt_raw(pid)
    gt2 = M.gt_of(pid)[0]
    qt = cKDTree(q)
    jg = qt.query(gn)[1]
    g_thick, g_thick8 = r[jg] >= T2P.THICK, r[jg] >= T2P.THICK8
    s5, s8 = r >= T2P.THICK, r >= T2P.THICK8
    inv = np.linalg.inv(aff)
    vox = np.rint((q + aff[:3, 3]) @ inv[:3, :3].T + inv[:3, 3]).astype(int)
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


def parse_pooled(rows):
    t = lambda k: sum(x[k] for x in rows)  # noqa: E731
    p = S.pooled([x['score'] for x in rows])
    return dict(
        edge_f1=float(p['edge_f1']),
        edge_precision=float(p['edge_precision']),
        edge_recall=float(p['edge_recall']),
        node_f1=float(p['node_f1']),
        node_precision=float(p['node_precision']),
        node_recall=float(p['node_recall']),
        centreline_recall=float(p['centreline_recall']),
        centreline_precision=float(p['centreline_precision']),
        beta0_abs_error=float(p['beta0_abs_error']),
        beta1_abs_error=float(p['beta1_abs_error']),
        thick_node_recall=t('thick_gt_nodes_hit') / max(1, t('thick_gt_nodes')),
        thick_node_recall_ge8=t('thick8_gt_nodes_hit') / max(1, t('thick8_gt_nodes')),
        thick_nodes_per_100mm=100 * t('thick_pred_nodes') / max(1e-9, t('thick_mm')),
        drawn_ge5=t('drawn5_mm') / max(1e-9, t('thick_mm')),
        drawn_ge8=t('drawn8_mm') / max(1e-9, t('thick8_mm')),
        map_ge5=t('map5_mm') / max(1e-9, t('thick_mm')),
        map_ge8=t('map8_mm') / max(1e-9, t('thick8_mm')),
        radius_mae_mm=t('radius_err_sum') / max(1, t('radius_n')),
        radius_coverage=t('radius_n') / max(1, t('radius_gt_n')),
    )


def _ixi_eval_one(job):
    pid, configs = job
    q_world, r, gn_world = T1E._gt_world_with_radius(pid)
    rbin = np.clip(np.digitize(r, T1E.RBINS) - 1, 0, len(T1E.RBINS) - 2)
    s_thick, s_thin = r >= T1E.THICK, r < T1E.THICK
    t_off = nib.load(str(T1E.ISO_SRC / 'seg' / f'{pid}.nii.gz')).affine[:3, 3]
    q = q_world - t_off
    gn = gn_world - t_off
    qt = cKDTree(q)
    jg = qt.query(gn)[1]
    g_thick, g_thin = r[jg] >= T1E.THICK, r[jg] < T1E.THICK

    M.CTX['source_root'] = T1E.ISO_SRC
    gt2 = M.gt_of(pid)[0]

    out = {}
    for cname, (d_str, (t, e)) in configs.items():
        d = Path(d_str)
        doc = pickle.loads((d / f'{pid}.pkl').read_bytes())
        res = doc['per_threshold'][t]
        nodes = np.asarray(res['nodes_mm'])
        hit = cKDTree(nodes).query(gn)[0] <= np.maximum(2.0, r[jg]) if len(nodes) else np.zeros(len(gn), bool)
        g_pred = M.graph_d1(d, pid, t, e, {}, traced_only=True)
        pts = np.concatenate([S.densify(np.asarray(pl, float), 0.25) for _, _, pl in g_pred[1]]) if g_pred[1] else np.zeros((1, 3)) + 1e9
        drawn = cKDTree(pts).query(q)[0] <= np.maximum(1.5, r)

        sc, tr, cur = np.asarray(res['scores']), np.asarray(res['traced']).astype(bool), np.asarray(res['curves_mm'])
        keep = (sc >= e) & tr
        rad_err = RM.radius_errors(res, e, q, r)  # 16 Dec 2026: shared audit-fixed metric (scripts/radius_metric_20261216.py)
        ok = np.isfinite(rad_err)
        out[cname] = dict(
            threshold=[t, e],
            bidirectional_edges=bool(doc.get('bidirectional_edges', False)),
            thick_gt_nodes=int(g_thick.sum()),
            thick_gt_nodes_hit=int((hit & g_thick).sum()),
            thin_gt_nodes=int(g_thin.sum()),
            thin_gt_nodes_hit=int((hit & g_thin).sum()),
            thick_mm=float(s_thick.sum() * 0.5),
            thin_mm=float(s_thin.sum() * 0.5),
            drawn_thick_mm=float((drawn & s_thick).sum() * 0.5),
            drawn_thin_mm=float((drawn & s_thin).sum() * 0.5),
            radius_err_sum=float(rad_err[ok].sum()),
            radius_n=int(ok.sum()),
            radius_gt_n=int(len(q)),
            radius_bins=[[float(rad_err[ok & (rbin == b)].sum()), int((ok & (rbin == b)).sum()), int((rbin == b).sum())] for b in range(len(T1E.RBINS) - 1)],
            has_radius='radius_mm' in res,
            score=S.score(g_pred, gt2),
            **T1E.g2_node_hits(gt2[0], q, r, nodes),  # 15 Dec 2026: recall on the 2 mm GT (see T1E.g2_node_hits)
        )
    return pid, out


def ixi_pooled(rows):
    t = lambda k: sum(x[k] for x in rows)  # noqa: E731
    p = S.pooled([x['score'] for x in rows])
    return dict(
        edge_f1=float(p['edge_f1']),
        edge_precision=float(p['edge_precision']),
        edge_recall=float(p['edge_recall']),
        node_f1=float(p['node_f1']),
        node_precision=float(p['node_precision']),
        node_recall=float(p['node_recall']),
        centreline_recall=float(p['centreline_recall']),
        centreline_precision=float(p['centreline_precision']),
        beta0_abs_error=float(p['beta0_abs_error']),
        beta1_abs_error=float(p['beta1_abs_error']),
        thick_node_recall=t('thick_gt_nodes_hit') / max(1, t('thick_gt_nodes')),
        thin_node_recall=t('thin_gt_nodes_hit') / max(1, t('thin_gt_nodes')),
        thick_node_recall_g2=t('thick_g2_nodes_hit') / max(1, t('thick_g2_nodes')),
        thin_node_recall_g2=t('thin_g2_nodes_hit') / max(1, t('thin_g2_nodes')),
        drawn_ge1p4=t('drawn_thick_mm') / max(1e-9, t('thick_mm')),
        drawn_lt1p4=t('drawn_thin_mm') / max(1e-9, t('thin_mm')),
        radius_mae_mm=t('radius_err_sum') / max(1, t('radius_n')),
        radius_coverage=t('radius_n') / max(1, t('radius_gt_n')),
    )


def bootstrap_contrast(rows_bidir, rows_single, pool_fn, keys, n_boot=2000, seed=261212):
    assert len(rows_bidir) == len(rows_single)
    n = len(rows_bidir)
    pb_pt = pool_fn(rows_bidir)
    ps_pt = pool_fn(rows_single)
    rng = np.random.default_rng(seed)
    idxs = [rng.integers(n, size=n) for _ in range(n_boot)]
    bb = [pool_fn([rows_bidir[i] for i in ix]) for ix in idxs]
    bs = [pool_fn([rows_single[i] for i in ix]) for ix in idxs]
    sb = [pool_fn([rows_bidir[i]]) for i in range(n)]
    ss = [pool_fn([rows_single[i]]) for i in range(n)]
    out = {}
    for k in keys:
        diff_pt = float(pb_pt[k] - ps_pt[k])
        diffs = [float(x[k] - y[k]) for x, y in zip(bb, bs)]
        higher = sum(x[k] > y[k] for x, y in zip(sb, ss))
        lower = sum(x[k] < y[k] for x, y in zip(sb, ss))
        out[k] = dict(
            bidir=float(pb_pt[k]),
            single=float(ps_pt[k]),
            diff=diff_pt,
            ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            higher=int(higher),
            lower=int(lower),
            n=n,
        )
    return out


def eval_parse(pool, single_root: Path, bidir_root: Path, select_path: Path):
    t0 = time.time()
    val_pids = sorted(T2P.VAL)
    gate_pids = sorted(json.loads(select_path.read_text())['gate_patients'])
    assert not (set(val_pids) & set(gate_pids))
    for arm_root in (single_root, bidir_root):
        assert sorted(p.stem for p in (arm_root / 'val').glob('*.pkl')) == val_pids, f'val mismatch in {arm_root}'
        assert sorted(p.stem for p in (arm_root / 'gate').glob('*.pkl')) == gate_pids, f'gate mismatch in {arm_root}'

    chosen, tables = select_thresholds(
        pool,
        {'single': single_root / 'val', 'bidir': bidir_root / 'val'},
        val_pids,
        T2P.SRC,
        T2P.NODE_GRID,
        T2P.EDGE_GRID,
    )
    print(f'PARSE sig val selection ({len(val_pids)} vols): single={chosen["single"]}, bidir={chosen["bidir"]} ({time.time() - t0:.0f}s)', flush=True)

    configs = {
        'single_reselected': (str(single_root / 'gate'), chosen['single']),
        'bidir_reselected': (str(bidir_root / 'gate'), chosen['bidir']),
        'single_matched': (str(single_root / 'gate'), [0.2, 0.5]),
        'bidir_matched': (str(bidir_root / 'gate'), [0.2, 0.5]),
    }
    per = dict(pool.map(_parse_eval_one, [(p, configs) for p in gate_pids]))
    for p in gate_pids:
        assert not per[p]['single_matched']['bidirectional_edges'], f'Expected single in {single_root}'
        assert per[p]['bidir_matched']['bidirectional_edges'], f'Expected bidirectional_edges=True in {bidir_root}'

    rows = {cname: [per[p][cname] for p in gate_pids] for cname in configs}
    pool_ = {cname: parse_pooled(rows[cname]) for cname in configs}
    r_bins = {cname: T2P.radius_bins(rows[cname]) for cname in configs}
    paired = {
        'reselected': bootstrap_contrast(rows['bidir_reselected'], rows['single_reselected'], parse_pooled, PARSE_KEYS, seed=261210),
        'matched_0p20_0p50': bootstrap_contrast(rows['bidir_matched'], rows['single_matched'], parse_pooled, PARSE_KEYS, seed=261210),
    }
    return dict(
        single_dir=str(single_root),
        bidir_dir=str(bidir_root),
        val_patients=val_pids,
        gate_patients=gate_pids,
        chosen=chosen,
        matched_thresholds=[0.2, 0.5],
        val_tables=tables,
        pooled=pool_,
        radius_by_bin=r_bins,
        paired=paired,
        per_volume=per,
    )


def eval_ixi(pool, single_root: Path, bidir_root: Path):
    t0 = time.time()
    train16 = sorted(p.stem for p in (single_root / 'train16').glob('*.pkl'))
    val_pids = sorted(p.stem for p in (single_root / 'val').glob('*.pkl'))
    assert len(train16) == 16 and len(val_pids) == 26
    assert sorted(p.stem for p in (bidir_root / 'train16').glob('*.pkl')) == train16, 'train16 mismatch'
    assert sorted(p.stem for p in (bidir_root / 'val').glob('*.pkl')) == val_pids, 'val mismatch'
    assert not (set(train16) & set(val_pids))

    chosen, tables = select_thresholds(
        pool,
        {'single': single_root / 'train16', 'bidir': bidir_root / 'train16'},
        train16,
        T1E.ISO_SRC,
        T1E.NODE_GRID,
        T1E.EDGE_GRID,
    )
    print(f'IXI iso_sig train16 selection ({len(train16)} vols): single={chosen["single"]}, bidir={chosen["bidir"]} ({time.time() - t0:.0f}s)', flush=True)

    configs = {
        'single_reselected': (str(single_root / 'val'), chosen['single']),
        'bidir_reselected': (str(bidir_root / 'val'), chosen['bidir']),
        'single_matched': (str(single_root / 'val'), [0.3, 0.75]),
        'bidir_matched': (str(bidir_root / 'val'), [0.3, 0.75]),
    }
    per = dict(pool.map(_ixi_eval_one, [(p, configs) for p in val_pids]))
    for p in val_pids:
        assert not per[p]['single_matched']['bidirectional_edges'], f'Expected single in {single_root}'
        assert per[p]['bidir_matched']['bidirectional_edges'], f'Expected bidirectional_edges=True in {bidir_root}'

    rows = {cname: [per[p][cname] for p in val_pids] for cname in configs}
    pool_ = {cname: ixi_pooled(rows[cname]) for cname in configs}
    r_bins = {cname: T1E.radius_bins(rows[cname]) for cname in configs}
    paired = {
        'reselected': bootstrap_contrast(rows['bidir_reselected'], rows['single_reselected'], ixi_pooled, IXI_KEYS, seed=261211),
        'matched_0p30_0p75': bootstrap_contrast(rows['bidir_matched'], rows['single_matched'], ixi_pooled, IXI_KEYS, seed=261211),
    }
    return dict(
        single_dir=str(single_root),
        bidir_dir=str(bidir_root),
        train16_patients=train16,
        val_patients=val_pids,
        chosen=chosen,
        matched_thresholds=[0.3, 0.75],
        train16_tables=tables,
        pooled=pool_,
        radius_by_bin=r_bins,
        paired=paired,
        per_volume=per,
    )


def print_summary(tag, res, metrics):
    print(f'\n=== {tag} ===', flush=True)
    print(f'chosen: single={res["chosen"]["single"]}, bidir={res["chosen"]["bidir"]}, matched={res["matched_thresholds"]}', flush=True)
    for cname, p in res['pooled'].items():
        print(f'  {cname:18s}: ' + ' | '.join(f'{m}={p[m]:.4f}' for m in metrics), flush=True)
    for cname, c in res['paired'].items():
        print(f'  CONTRAST {cname} (bidir - single):', flush=True)
        for m in metrics:
            r = c[m]
            print(f'    {m:22s}: {r["diff"]:+.4f} [{r["ci95"][0]:+.4f}, {r["ci95"][1]:+.4f}] (bidir={r["bidir"]:.4f}, single={r["single"]:.4f}, +{r["higher"]}/-{r["lower"]}/{r["n"]})', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parse-single', type=Path, default=DEFAULT_PARSE_SINGLE)
    ap.add_argument('--parse-bidir', type=Path, default=DEFAULT_PARSE_BIDIR)
    ap.add_argument('--ixi-single', type=Path, default=DEFAULT_IXI_SINGLE)
    ap.add_argument('--ixi-bidir', type=Path, default=DEFAULT_IXI_BIDIR)
    ap.add_argument('--select', type=Path, default=T2P.SELECT)
    ap.add_argument('--out', type=Path, default=ROOT / 'experiments/t1_ixi_20261211/bidir_compare_20261212.json')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    ap.add_argument('--skip-parse', action='store_true')
    ap.add_argument('--skip-ixi', action='store_true')
    a = ap.parse_args()

    out = dict(definition=__doc__, bootstrap=dict(resamples=2000, parse_seed=261210, ixi_seed=261211))
    with mp.get_context('fork').Pool(a.workers) as pool:
        if not a.skip_parse:
            parse_res = eval_parse(pool, a.parse_single, a.parse_bidir, a.select)
            out['parse_sig'] = parse_res
            print_summary(
                'PARSE sig (15 gate vols)',
                parse_res,
                ('edge_f1', 'node_f1', 'centreline_recall', 'beta0_abs_error', 'beta1_abs_error', 'thick_node_recall', 'drawn_ge5', 'radius_mae_mm'),
            )
        if not a.skip_ixi:
            ixi_res = eval_ixi(pool, a.ixi_single, a.ixi_bidir)
            out['ixi_iso_sig'] = ixi_res
            print_summary(
                'IXI iso_sig (26 val vols)',
                ixi_res,
                ('edge_f1', 'node_f1', 'centreline_recall', 'beta0_abs_error', 'beta1_abs_error', 'radius_mae_mm'),
            )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(f'\nWrote {a.out}', flush=True)


if __name__ == '__main__':
    main()
