#!/usr/bin/env python3
"""T1 isotropic-resampling experiment on IXI (11 Dec 2026): threshold selection, validation eval,
stratified thick/thin vessel analysis, paired bootstrap contrasts, and bonus TopBrain MRA zero-shot readout.

1. Threshold selection per arm on the fixed subset of 16 IXI training volumes (<dec>/<arm>/train16):
   every (node, edge) of NODE_GRID x EDGE_GRID, highest pooled Edge F1 (ties by Node F1).
2. Evaluation on all 26 IXI validation volumes (<dec>/<arm>/val) at each arm's chosen point:
   - Frozen scorer (graph_d1 traced-only, 2 mm cleaning, stitch_volume_20261112.score vs 2 mm GT):
     edge_f1, edge_precision, edge_recall, node_f1, node_precision, node_recall,
     centreline_precision, centreline_recall
   - Stratified at r = 1.4 mm (3 * 0.469 mm, where --sigma-radius-scale 0.5 activates):
     thick_node_recall (r >= 1.4 mm), thin_node_recall (r < 1.4 mm),
     drawn_ge1p4 (r >= 1.4 mm), drawn_lt1p4 (r < 1.4 mm)
   - Joint radius head: radius_mae_mm (length-weighted vs native mask EDT ridge), plus by radius bin.
3. Paired bootstrap contrasts (2000 draws, seed 261211) over the 26 IXI validation volumes:
   - iso_sig - native_sig (primary T1 test; PASS = Edge F1 CI lower bound > -0.01)
   - native_sig - r1209 (if r1209 present; directly measures --sigma-radius-scale 0.5 on IXI)
4. Bonus zero-shot readout of iso_sig on the 15 TopBrain MRA training volumes (native vs iso0469,
   plus iso0332 if present), scored at iso_sig's IXI-chosen operating point.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import nibabel as nib  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import radius_metric_20261216 as RM  # noqa: E402
import vessel_graph_tool as VT  # noqa: E402

IXI = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI')
NAT_SRC = IXI / 'vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_restored_20261209'
ISO_SRC = IXI / 'sources_iso0469_20261211'
TB_NAT = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/mr')
TB_ISO = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrainMRA_t4v2_iso0469_20261209')

NODE_GRID = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
EDGE_GRID = M.EDGE_GRID
THICK = 1.4  # 3 * 0.469 mm: threshold where --sigma-radius-scale 0.5 activates over base sigma=1.5 vox
RBINS = (0.0, 0.7, 1.0, 1.4, 2.0, np.inf)
KEYS = (
    'edge_f1', 'edge_precision', 'edge_recall',
    'node_f1', 'node_precision', 'node_recall',
    'centreline_precision', 'centreline_recall',
    'thick_node_recall', 'thin_node_recall',
    'thick_node_recall_g2', 'thin_node_recall_g2',
    'drawn_ge1p4', 'drawn_lt1p4',
    'radius_mae_mm',
)
ARM_SRC = {'native_sig': NAT_SRC, 'iso_sig': ISO_SRC, 'r1209': NAT_SRC}
CTX = {}


def _select_one(job):
    arm, pid = job
    M.CTX['source_root'] = ARM_SRC[arm]
    gt = M.gt_of(pid)[0]
    d = CTX['dec'] / arm / 'train16'
    cache, res = {}, {}
    for t in NODE_GRID:
        for e in EDGE_GRID:
            res[f'{t:g}/{e:g}'] = {k: int(v) for k, v in S.score(M.graph_d1(d, pid, t, e, cache, traced_only=True), gt).items()}
    return arm, pid, res


def _gt_world_with_radius(pid):
    """Raw IXI GT samples (world mm), radii from native mask EDT ridge (mm), GT nodes (degree != 2, world mm)."""
    seg_path = NAT_SRC / 'seg' / f'{pid}.nii.gz'
    img = nib.load(str(seg_path))
    vol = np.asarray(img.dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)
    ridge = maximum_filter(edt, size=3)
    aff = img.affine
    inv = np.linalg.inv(aff)
    shape = np.array(vol.shape)
    g = VT.VesselGraph.from_doc(VT.import_source(NAT_SRC / 'graphs' / 'adaptive' / pid, image=seg_path))
    q = [g.curve(i, 0.5) for i in range(len(g.edges))]
    q_world = np.concatenate(q) if q else np.zeros((0, 3))
    vox = np.clip(np.round(q_world @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, shape - 1)
    r = ridge[vox[:, 0], vox[:, 1], vox[:, 2]].astype(np.float64)
    gn_world = np.asarray(g.nodes)[np.asarray(g.degree()) != 2]
    return q_world, r, gn_world


def g2_node_hits(gt2_nodes, q, r, nodes, thick=THICK):
    """15 Dec 2026 (node_recall_step0_20261215.md): thick / thin node recall on the adopted 2 mm GT (G2), the GT that
    node / edge F1 use. The older thick_ / thin_node_recall keys score the RAW graph's nodes (degree != 2), 40% of
    whose thin misses on IXI val are sub-2 mm hairs / split junctions that G2 removes. Same hit rule as the old keys:
    a decoded node within max(2 mm, r) of the GT node; r = radius of the nearest raw GT sample."""
    gn = np.asarray(gt2_nodes, float).reshape(-1, 3)
    r2 = r[cKDTree(q).query(gn)[1]] if len(gn) else np.zeros(0)
    hit = (cKDTree(nodes).query(gn)[0] <= np.maximum(2.0, r2)) if len(nodes) and len(gn) else np.zeros(len(gn), bool)
    g_thick, g_thin = r2 >= thick, r2 < thick
    return dict(thick_g2_nodes=int(g_thick.sum()), thick_g2_nodes_hit=int((hit & g_thick).sum()),
                thin_g2_nodes=int(g_thin.sum()), thin_g2_nodes_hit=int((hit & g_thin).sum()))


def _eval_one(job):
    pid, chosen = job
    t0 = time.time()
    q_world, r, gn_world = _gt_world_with_radius(pid)
    rbin = np.clip(np.digitize(r, RBINS) - 1, 0, len(RBINS) - 2)
    s_thick = r >= THICK
    s_thin = r < THICK
    out = {}
    for arm in CTX['arms']:
        src = ARM_SRC[arm]
        t_off = nib.load(str(src / 'seg' / f'{pid}.nii.gz')).affine[:3, 3]
        q = q_world - t_off
        gn = gn_world - t_off
        qt = cKDTree(q)
        jg = qt.query(gn)[1]
        g_thick = r[jg] >= THICK
        g_thin = r[jg] < THICK

        M.CTX['source_root'] = src
        gt2 = M.gt_of(pid)[0]
        t, e = chosen[arm]
        d = CTX['dec'] / arm / 'val'
        doc = pickle.loads((d / f'{pid}.pkl').read_bytes())
        res = doc['per_threshold'][t]
        nodes = np.asarray(res['nodes_mm'])
        hit = cKDTree(nodes).query(gn)[0] <= np.maximum(2.0, r[jg]) if len(nodes) else np.zeros(len(gn), bool)
        g_pred = M.graph_d1(d, pid, t, e, {}, traced_only=True)
        pts = np.concatenate([S.densify(np.asarray(pl, float), 0.25) for _, _, pl in g_pred[1]]) if g_pred[1] else np.zeros((1, 3)) + 1e9
        drawn = cKDTree(pts).query(q)[0] <= np.maximum(1.5, r)

        # Joint radius head at kept traced edges
        sc, tr, cur = np.asarray(res['scores']), np.asarray(res['traced']).astype(bool), np.asarray(res['curves_mm'])
        keep = (sc >= e) & tr
        rad_err = RM.radius_errors(res, e, q, r)  # 16 Dec 2026: shared audit-fixed metric (scripts/radius_metric_20261216.py)
        ok = np.isfinite(rad_err)
        out[arm] = dict(
            chosen=[t, e],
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
            radius_bins=[[float(rad_err[ok & (rbin == b)].sum()), int((ok & (rbin == b)).sum()), int((rbin == b).sum())] for b in range(len(RBINS) - 1)],
            has_radius='radius_mm' in res,
            score=S.score(g_pred, gt2),
            **g2_node_hits(gt2[0], q, r, nodes),
        )
    print(f'VAL {pid}: ' + ' | '.join(
        f'{a} eF1={S.pooled([out[a]["score"]])["edge_f1"]:.3f} rMAE={out[a]["radius_err_sum"]/max(1,out[a]["radius_n"]):.3f}'
        for a in out
    ) + f' ({time.time() - t0:.0f}s)', flush=True)
    return pid, out


def pooled(rows):
    t = lambda k: sum(x[k] for x in rows)  # noqa: E731
    p = S.pooled([x['score'] for x in rows])
    return dict(
        edge_f1=float(p['edge_f1']),
        edge_precision=float(p['edge_precision']),
        edge_recall=float(p['edge_recall']),
        node_f1=float(p['node_f1']),
        node_precision=float(p['node_precision']),
        node_recall=float(p['node_recall']),
        centreline_precision=float(p['centreline_precision']),
        centreline_recall=float(p['centreline_recall']),
        thick_node_recall=t('thick_gt_nodes_hit') / max(1, t('thick_gt_nodes')),
        thin_node_recall=t('thin_gt_nodes_hit') / max(1, t('thin_gt_nodes')),
        thick_node_recall_g2=t('thick_g2_nodes_hit') / max(1, t('thick_g2_nodes')),
        thin_node_recall_g2=t('thin_g2_nodes_hit') / max(1, t('thin_g2_nodes')),
        drawn_ge1p4=t('drawn_thick_mm') / max(1e-9, t('thick_mm')),
        drawn_lt1p4=t('drawn_thin_mm') / max(1e-9, t('thin_mm')),
        radius_mae_mm=t('radius_err_sum') / max(1, t('radius_n')),
        radius_coverage=t('radius_n') / max(1, t('radius_gt_n')),
    )


def radius_bins(rows):
    """16 Dec 2026 (audit fix): as option_a_eval_20261213.radius_bins: mae_mm, covered_mm (scored GT length),
    gt_mm (all GT length in the bin; before 16 Dec gt_mm held the scored length) and coverage = covered / all."""
    out = {}
    for b in range(len(RBINS) - 1):
        s = sum(x['radius_bins'][b][0] for x in rows)
        n = sum(x['radius_bins'][b][1] for x in rows)
        gt_n = sum(x['radius_bins'][b][2] for x in rows if len(x['radius_bins'][b]) > 2)
        out[f'{RBINS[b]:g}-{RBINS[b + 1]:g}'] = dict(mae_mm=s / n if n else None, covered_mm=n * 0.5, gt_mm=gt_n * 0.5,
                                                    coverage=n / gt_n if gt_n else None)
    return out


def eval_topbrain(tb_dec: Path, node_t: float, edge_t: float):
    """Bonus zero-shot readout of iso_sig on TopBrain MRA training volumes."""
    tb_arms = []
    for name, src in (('tb_native', TB_NAT), ('tb_iso0469', TB_ISO)):
        d = tb_dec / name
        if d.is_dir() and list(d.glob('*.pkl')):
            tb_arms.append((name, d, src))
    if not tb_arms:
        return None
    tb_keys = ('edge_f1', 'edge_precision', 'edge_recall', 'node_f1', 'node_precision', 'node_recall', 'centreline_precision', 'centreline_recall')
    per = {}
    for name, d, src in tb_arms:
        M.CTX['source_root'] = src
        pids = sorted(p.stem for p in d.glob('*.pkl'))
        per[name] = {}
        for pid in pids:
            gt = M.gt_of(pid)[0]
            per[name][pid] = S.score(M.graph_d1(d, pid, node_t, edge_t, {}, traced_only=True), gt)
        print(f'TOPBRAIN {name}: {len(pids)} volumes', flush=True)
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    pool_ = {n: {k: float(S.pooled([per[n][p] for p in common])[k]) for k in tb_keys} for n in per}
    paired = {}
    rng = np.random.default_rng(261211)
    names = [n for n, _, _ in tb_arms]
    if 'tb_iso0469' in pool_ and 'tb_native' in pool_:
        row = {}
        for k in ('edge_f1', 'node_f1', 'centreline_recall', 'centreline_precision'):
            d_pt = pool_['tb_iso0469'][k] - pool_['tb_native'][k]
            boot = []
            for _ in range(2000):
                ix = rng.integers(len(common), size=len(common))
                ps = [common[j] for j in ix]
                boot.append(float(S.pooled([per['tb_iso0469'][p] for p in ps])[k]) - float(S.pooled([per['tb_native'][p] for p in ps])[k]))
            higher = sum(float(S.pooled([per['tb_iso0469'][p]])[k]) > float(S.pooled([per['tb_native'][p]])[k]) for p in common)
            row[k] = dict(diff=d_pt, ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], higher=int(higher), n=len(common))
        paired['tb_iso0469-tb_native'] = row
    for n in names:
        print(f'TOPBRAIN {n:12s} @ {node_t:g}/{edge_t:g}: ' + ' '.join(f'{k}={pool_[n][k]:.4f}' for k in ('edge_f1', 'node_f1', 'centreline_precision', 'centreline_recall')), flush=True)
    for cname, v in paired.items():
        print('TOPBRAIN', cname, ' | '.join(f'{m} {r["diff"]:+.4f} [{r["ci95"][0]:+.4f}, {r["ci95"][1]:+.4f}] ({r["higher"]}/{r["n"]})' for m, r in v.items()), flush=True)
    return dict(thresholds=[node_t, edge_t], volumes=common, pooled=pool_, paired=paired)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dec', type=Path, required=True, help='decode root containing <arm>/train16 and <arm>/val')
    ap.add_argument('--arms', nargs='+', default=['native_sig', 'iso_sig', 'r1209'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--topbrain-dec', type=Path, default=None, help='optional TopBrain MRA decode root for iso_sig')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = ap.parse_args()

    arms = [arm for arm in a.arms if (a.dec / arm / 'val').is_dir()]
    assert 'native_sig' in arms and 'iso_sig' in arms, f'Missing required arms in {a.dec}: found {arms}'

    # Discover exact train16 and val patients from native_sig decodes (verified identical across arms)
    train16 = sorted(p.stem for p in (a.dec / 'native_sig' / 'train16').glob('*.pkl'))
    val_pids = sorted(p.stem for p in (a.dec / 'native_sig' / 'val').glob('*.pkl'))
    for arm in arms:
        assert sorted(p.stem for p in (a.dec / arm / 'train16').glob('*.pkl')) == train16, f'{arm} train16 mismatch'
        assert sorted(p.stem for p in (a.dec / arm / 'val').glob('*.pkl')) == val_pids, f'{arm} val mismatch'
    assert not (set(train16) & set(val_pids)), 'train/val overlap!'
    print(f'T1 eval: arms={arms}, train16={len(train16)}, val={len(val_pids)}', flush=True)

    CTX.update(dec=a.dec, arms=arms)
    t0 = time.time()
    with mp.get_context('fork').Pool(min(a.workers, len(arms) * len(train16))) as pool:
        sel = pool.map(_select_one, [(arm, p) for arm in arms for p in train16])
    chosen, tables = {}, {}
    for arm in arms:
        per_s = {p: res for arm_, p, res in sel if arm_ == arm}
        table = {}
        for key in per_s[train16[0]]:
            pp = S.pooled([per_s[p][key] for p in train16])
            table[key] = dict(edge_f1=pp['edge_f1'], node_f1=pp['node_f1'], centreline_recall=pp['centreline_recall'])
        best = max(table, key=lambda k: (round(table[k]['edge_f1'], 6), table[k]['node_f1']))
        chosen[arm] = tuple(float(x) for x in best.split('/'))
        tables[arm] = table
        print(f'CHOSEN {arm:10s} on {len(train16)} train vols: node {chosen[arm][0]:g} / edge {chosen[arm][1]:g} -> '
              f'train16 edge_f1={table[best]["edge_f1"]:.4f} node_f1={table[best]["node_f1"]:.4f}', flush=True)
    print(f'selection done in {time.time() - t0:.0f} s', flush=True)

    with mp.get_context('fork').Pool(min(a.workers, len(val_pids))) as pool:
        per = dict(pool.map(_eval_one, [(p, chosen) for p in val_pids]))

    rows = {arm: [per[p][arm] for p in val_pids] for arm in arms}
    pool_ = {arm: pooled(rows[arm]) for arm in arms}

    rng = np.random.default_rng(261211)
    idxs = [rng.integers(len(val_pids), size=len(val_pids)) for _ in range(2000)]
    boot = [{arm: pooled([rows[arm][i] for i in ix]) for arm in arms} for ix in idxs]
    single = [{arm: pooled([rows[arm][i]]) for arm in arms} for i in range(len(val_pids))]

    contrasts = {'iso_sig-native_sig': (('iso_sig', 1), ('native_sig', -1))}
    if 'r1209' in arms:
        contrasts['native_sig-r1209'] = (('native_sig', 1), ('r1209', -1))
        contrasts['iso_sig-r1209'] = (('iso_sig', 1), ('r1209', -1))

    paired = {}
    for name, terms in contrasts.items():
        c = {}
        for k in KEYS:
            point = sum(w * pool_[arm][k] for arm, w in terms)
            b = [sum(w * x[arm][k] for arm, w in terms) for x in boot]
            higher = sum(sum(w * s[arm][k] for arm, w in terms) > 0 for s in single)
            c[k] = dict(point=point, ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], higher=int(higher))
        if name == 'iso_sig-native_sig':
            c['t1_pass'] = bool(c['edge_f1']['ci95'][0] > -0.01)
        paired[name] = c

    tb_res = None
    if a.topbrain_dec and a.topbrain_dec.is_dir():
        tb_res = eval_topbrain(a.topbrain_dec, chosen['iso_sig'][0], chosen['iso_sig'][1])

    out = dict(
        definition=__doc__,
        arms=arms,
        train16_patients=train16,
        val_patients=val_pids,
        chosen={k: list(v) for k, v in chosen.items()},
        train16_tables=tables,
        pooled=pool_,
        radius_by_bin={arm: radius_bins(rows[arm]) for arm in arms},
        paired=paired,
        topbrain_zero_shot=tb_res,
        per_volume=per,
        bootstrap=dict(resamples=2000, seed=261211),
        decode_root=str(a.dec),
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')

    for arm in arms:
        x = pool_[arm]
        print(f'{arm:10s} @ {chosen[arm][0]:g}/{chosen[arm][1]:g}: '
              f'edge_f1={x["edge_f1"]:.4f} node_f1={x["node_f1"]:.4f} '
              f'cl_P={x["centreline_precision"]:.3f} cl_R={x["centreline_recall"]:.3f} '
              f'rMAE={x["radius_mae_mm"]:.3f}mm | '
              f'r>=1.4 nodeR={x["thick_node_recall"]:.3f} drawn={x["drawn_ge1p4"]:.3f} | '
              f'r<1.4 nodeR={x["thin_node_recall"]:.3f} drawn={x["drawn_lt1p4"]:.3f}', flush=True)
    for name, v in paired.items():
        tag = f' T1={"PASS" if v["t1_pass"] else "FAIL"}' if 't1_pass' in v else ''
        print(f'CONTRAST {name}{tag}: ' + ' | '.join(
            f'{m} {v[m]["point"]:+.4f} [{v[m]["ci95"][0]:+.4f}, {v[m]["ci95"][1]:+.4f}] ({v[m]["higher"]}/{len(val_pids)})'
            for m in ('edge_f1', 'node_f1', 'centreline_recall', 'thick_node_recall', 'thin_node_recall', 'radius_mae_mm')
        ), flush=True)


if __name__ == '__main__':
    main()
