#!/usr/bin/env python3
"""T2 + thick-vessel 2 x 2 pilot readout (10 Dec 2026, CPU; pre-registered in docs/research/scale_normalisation_20261209.md,
"T2 + thick-vessel follow-up: 2 x 2 pilot"). Modelled on scripts/thick_pilot_gate_20261207.py.

Arms ctl / sig / ctx / ctxsig: fuse-and-decode outputs (direction1_volume_decode_20261202.py --save-radius, node thresholds
0.10-0.30) of the 8 PARSE VALIDATION volumes (<dec>/<arm>/val) and of the 15 gate volumes (held-out PARSE TRAINING patients
of experiments/thick_pilot_20261207/select.json, excluded from every arm's training data; <dec>/<arm>/gate).
1. Operating point per arm, on the 8 validation volumes only: every (node, edge) of NODE_GRID x EDGE_GRID (the grid of
   stitch_select_20261202.py), the frozen scorer (graph_d1 traced-only, 2 mm cleaning, stitch_volume_20261112.score vs the
   2 mm volume GT); highest pooled edge F1, ties by node F1. The gate volumes are not read for this choice.
2. Gate volumes, each arm at its own operating point. Per volume, pooled over volumes (GT = the raw Trexplorer tree,
   per-point radius r, samples every 0.5 mm; decoder frame = world - affine translation):
   thick_node_recall     GT nodes (degree != 2) on vessels of r >= 5 mm (radius of the nearest GT sample) with a decoded
                         node (all nodes at the node threshold) within max(2 mm, r)                         [PRIMARY]
   thick_node_recall_ge8 the same for r >= 8 mm
   thick_nodes_per_100mm decoded nodes inside >= 5 mm vessels (within max(1.5, r) of their nearest GT sample) per 100 mm
   drawn_ge5 / drawn_ge8 share of the >= 5 / >= 8 mm GT length with a scored-graph edge within max(1.5 mm, r)
   map_ge5 / map_ge8     share of the >= 5 / >= 8 mm GT samples where the averaged centreline map >= 0.5 (the tracing
                         domain, TAU; parse_thick_vessels_20261207.py)
   edge_f1 (SAFETY), node_f1, centreline_recall, edge precision / recall: the frozen scorer, as step 1
   radius_mae_mm         joint radius head: every GT sample with a kept edge (P(edge) >= edge threshold, traced) within
                         max(1.5 mm, r): |predicted radius at the nearest kept curve sample - r|, pooled over samples
                         (length-weighted); also by GT radius bin
3. Contrasts paired over the 15 gate volumes (bootstrap 2000, seed 261210, pooled metrics recomputed per resample):
   sig - ctl, ctx - ctl, ctxsig - sig, ctxsig - ctl, interaction = (ctxsig - ctx) - (sig - ctl). Pass rule (fixed before
   training): thick_node_recall CI lower bound > 0 AND edge_f1 CI lower bound > -0.01.
usage: t2pilot_gate_20261210.py --dec DIR --out JSON [--arms ctl sig ctx ctxsig] [--select JSON] [--workers N]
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
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import radius_metric_20261216 as RM  # noqa: E402
import vessel_graph_tool as VT  # noqa: E402
import nibabel as nib  # noqa: E402

SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
SELECT = ROOT / 'experiments/thick_pilot_20261207/select.json'
VAL = ['000239', '000242', '000245', '000247', '000255', '000261', '000263', '000273']
NODE_GRID, EDGE_GRID = M.NODE_GRID, M.EDGE_GRID
THICK, THICK8 = 5.0, 8.0
RBINS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf)
CONTRASTS = {'sig-ctl': (('sig', 1), ('ctl', -1)), 'ctx-ctl': (('ctx', 1), ('ctl', -1)), 'ctxsig-sig': (('ctxsig', 1), ('sig', -1)),
             'ctxsig-ctl': (('ctxsig', 1), ('ctl', -1)), 'interaction': (('ctxsig', 1), ('ctx', -1), ('sig', -1), ('ctl', 1))}
KEYS = ('thick_node_recall', 'thick_node_recall_ge8', 'thick_nodes_per_100mm', 'drawn_ge5', 'drawn_ge8', 'map_ge5', 'map_ge8',
        'edge_f1', 'node_f1', 'centreline_recall', 'edge_precision', 'edge_recall', 'radius_mae_mm')
CTX = {}


def gt_raw(pid):
    """Raw GT samples (decoder frame) with finite radius, their radii, GT nodes (degree != 2), and the seg affine."""
    seg = SRC / 'seg' / f'{pid}.nii.gz'
    aff = nib.load(str(seg)).affine
    t = aff[:3, 3]
    g = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / pid, image=seg))
    q, r = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        rr = g.curve_radii(i, 0.5)
        q.append(c)
        r.append(np.full(len(c), np.nan) if rr is None else rr)
    q, r = np.concatenate(q) - t, np.concatenate(r)
    ok = np.isfinite(r)
    gn = (np.asarray(g.nodes) - t)[np.asarray(g.degree()) != 2]
    return q[ok], r[ok], gn, aff


def select_one(job):
    arm, pid = job
    gt = M.gt_of(pid)[0]
    d = CTX['dec'] / arm / 'val'
    cache, res = {}, {}
    for t in NODE_GRID:
        for e in EDGE_GRID:
            res[f'{t:g}/{e:g}'] = {k: int(v) for k, v in S.score(M.graph_d1(d, pid, t, e, cache, traced_only=True), gt).items()}
    return arm, pid, res


def gate_one(job):
    pid, chosen = job
    t0 = time.time()
    q, r, gn, aff = gt_raw(pid)
    gt2 = M.gt_of(pid)[0]
    qt = cKDTree(q)
    jg = qt.query(gn)[1]
    g_thick, g_thick8 = r[jg] >= THICK, r[jg] >= THICK8
    s5, s8 = r >= THICK, r >= THICK8
    inv = np.linalg.inv(aff)
    vox = np.rint((q + aff[:3, 3]) @ inv[:3, :3].T + inv[:3, 3]).astype(int)
    rbin = np.clip(np.digitize(r, RBINS) - 1, 0, len(RBINS) - 2)
    out = {}
    for arm in CTX['arms']:
        t, e = chosen[arm]
        d = CTX['dec'] / arm / 'gate'
        doc = pickle.loads((d / f'{pid}.pkl').read_bytes())
        res = doc['per_threshold'][t]
        nodes = np.asarray(res['nodes_mm'])
        hit = cKDTree(nodes).query(gn)[0] <= np.maximum(2.0, r[jg]) if len(nodes) else np.zeros(len(gn), bool)
        dn, jn = qt.query(nodes) if len(nodes) else (np.zeros(0), np.zeros(0, int))
        inside = (dn <= np.maximum(1.5, r[jn])) & (r[jn] >= THICK) if len(nodes) else np.zeros(0, bool)
        g = M.graph_d1(d, pid, t, e, {}, traced_only=True)
        pts = np.concatenate([S.densify(np.asarray(pl, float), 0.25) for _, _, pl in g[1]]) if g[1] else np.zeros((1, 3)) + 1e9
        drawn = cKDTree(pts).query(q)[0] <= np.maximum(1.5, r)
        with np.load(d / f'{pid}-centreline.npz') as z:
            cl = z['prob_u8']
        assert tuple(cl.shape) == tuple(nib.load(str(SRC / 'seg' / f'{pid}.nii.gz')).shape), (pid, cl.shape)
        v = np.clip(vox, 0, np.asarray(cl.shape) - 1)
        mapon = cl[tuple(v.T)] >= 128  # p >= 0.5 (stored as p * 255)
        del cl
        # joint radius head at the kept edges
        sc, tr, cur = np.asarray(res['scores']), np.asarray(res['traced']).astype(bool), np.asarray(res['curves_mm'])
        keep = (sc >= e) & tr
        rad_err = RM.radius_errors(res, e, q, r)  # 16 Dec 2026: shared audit-fixed metric (scripts/radius_metric_20261216.py)
        ok = np.isfinite(rad_err)
        out[arm] = dict(chosen=[t, e], thick_gt_nodes=int(g_thick.sum()), thick_gt_nodes_hit=int((hit & g_thick).sum()),
                        thick8_gt_nodes=int(g_thick8.sum()), thick8_gt_nodes_hit=int((hit & g_thick8).sum()),
                        thick_pred_nodes=int(inside.sum()), thick_mm=float(s5.sum() * 0.5), thick8_mm=float(s8.sum() * 0.5),
                        drawn5_mm=float((drawn & s5).sum() * 0.5), drawn8_mm=float((drawn & s8).sum() * 0.5),
                        map5_mm=float((mapon & s5).sum() * 0.5), map8_mm=float((mapon & s8).sum() * 0.5),
                        radius_err_sum=float(rad_err[ok].sum()), radius_n=int(ok.sum()),
                        radius_gt_n=int(len(q)),
            radius_bins=[[float(rad_err[ok & (rbin == b)].sum()), int((ok & (rbin == b)).sum()), int((rbin == b).sum())] for b in range(len(RBINS) - 1)],
                        has_radius='radius_mm' in res, score=S.score(g, gt2))
    print(f'GATE {pid}: ' + ' | '.join(f'{a} thick {out[a]["thick_gt_nodes_hit"]}/{out[a]["thick_gt_nodes"]}' for a in out)
          + f'; {time.time() - t0:.0f} s', flush=True)
    return pid, out


def pooled(rows):
    t = lambda k: sum(x[k] for x in rows)  # noqa: E731
    p = S.pooled([x['score'] for x in rows])
    return dict(thick_node_recall=t('thick_gt_nodes_hit') / max(1, t('thick_gt_nodes')),
                thick_node_recall_ge8=t('thick8_gt_nodes_hit') / max(1, t('thick8_gt_nodes')),
                thick_nodes_per_100mm=100 * t('thick_pred_nodes') / max(1e-9, t('thick_mm')),
                drawn_ge5=t('drawn5_mm') / max(1e-9, t('thick_mm')), drawn_ge8=t('drawn8_mm') / max(1e-9, t('thick8_mm')),
                map_ge5=t('map5_mm') / max(1e-9, t('thick_mm')), map_ge8=t('map8_mm') / max(1e-9, t('thick8_mm')),
                edge_f1=float(p['edge_f1']), node_f1=float(p['node_f1']), centreline_recall=float(p['centreline_recall']),
                edge_precision=float(p['edge_precision']), edge_recall=float(p['edge_recall']),
                radius_mae_mm=t('radius_err_sum') / max(1, t('radius_n')),
        radius_coverage=t('radius_n') / max(1, t('radius_gt_n')))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dec', type=Path, required=True, help='decode root with <arm>/val and <arm>/gate')
    ap.add_argument('--arms', nargs='+', default=['ctl', 'sig', 'ctx', 'ctxsig'])
    ap.add_argument('--select', type=Path, default=SELECT)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    ap.add_argument('--val-subjects', type=int, default=0, help='smoke: first N validation volumes')
    ap.add_argument('--gate-subjects', type=int, default=0, help='smoke: first N gate volumes')
    a = ap.parse_args()
    gate = sorted(json.loads(a.select.read_text())['gate_patients'])
    assert not set(gate) & set(VAL)
    val = VAL[:a.val_subjects] if a.val_subjects else VAL
    gate = gate[:a.gate_subjects] if a.gate_subjects else gate
    M.CTX['source_root'] = SRC
    CTX.update(dec=a.dec, arms=a.arms)
    t0 = time.time()
    with mp.get_context('fork').Pool(min(a.workers, len(a.arms) * len(val))) as pool:
        sel = pool.map(select_one, [(arm, p) for arm in a.arms for p in val])
    chosen, tables = {}, {}
    for arm in a.arms:
        per = {p: res for arm_, p, res in sel if arm_ == arm}
        table = {}
        for key in per[val[0]]:
            pp = S.pooled([per[p][key] for p in val])
            table[key] = dict(edge_f1=pp['edge_f1'], node_f1=pp['node_f1'], centreline_recall=pp['centreline_recall'])
        best = max(table, key=lambda k: (round(table[k]['edge_f1'], 6), table[k]['node_f1']))
        chosen[arm] = tuple(float(x) for x in best.split('/'))
        tables[arm] = table
        edge_of = lambda x: 'top' if x == max(EDGE_GRID) else ('bottom' if x == min(EDGE_GRID) else 'inside')  # noqa: E731
        print(f'CHOSEN {arm} on the {len(val)} validation volumes: node {chosen[arm][0]:g} / edge {chosen[arm][1]:g} (edge grid {edge_of(chosen[arm][1])}, '
              f'node grid {"top" if chosen[arm][0] == max(NODE_GRID) else ("bottom" if chosen[arm][0] == min(NODE_GRID) else "inside")}): '
              f'validation pooled edge F1 {table[best]["edge_f1"]:.4f}, node F1 {table[best]["node_f1"]:.4f}', flush=True)
    print(f'selection {time.time() - t0:.0f} s', flush=True)
    with mp.get_context('fork').Pool(min(a.workers, len(gate))) as pool:
        per = dict(pool.map(gate_one, [(p, chosen) for p in gate]))
    rows = {arm: [per[p][arm] for p in gate] for arm in a.arms}
    pool_ = {arm: pooled(rows[arm]) for arm in a.arms}
    rng = np.random.default_rng(261210)
    idxs = [rng.integers(len(gate), size=len(gate)) for _ in range(2000)]
    boot = [{arm: pooled([rows[arm][i] for i in ix]) for arm in a.arms} for ix in idxs]
    single = [{arm: pooled([rows[arm][i]]) for arm in a.arms} for i in range(len(gate))]
    paired = {}
    for name, terms in CONTRASTS.items():
        if not all(arm in a.arms for arm, _ in terms):
            continue
        c = {}
        for k in KEYS:
            point = sum(w * pool_[arm][k] for arm, w in terms)
            b = [sum(w * x[arm][k] for arm, w in terms) for x in boot]
            higher = sum(sum(w * s[arm][k] for arm, w in terms) > 0 for s in single)
            c[k] = dict(point=point, ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], higher=int(higher))
        c['gate_pass'] = bool(c['thick_node_recall']['ci95'][0] > 0 and c['edge_f1']['ci95'][0] > -0.01)
        paired[name] = c
    out = dict(definition=__doc__, arms=a.arms, val_patients=val, gate_patients=gate, chosen={k: list(v) for k, v in chosen.items()},
               val_tables=tables, pooled=pool_, radius_by_bin={arm: radius_bins(rows[arm]) for arm in a.arms}, paired=paired,
               per_volume=per, bootstrap=dict(resamples=2000, seed=261210), decode_root=str(a.dec))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    for arm in a.arms:
        x = pool_[arm]
        print(f'{arm:7s} @ {chosen[arm][0]:g}/{chosen[arm][1]:g}: thick node recall {x["thick_node_recall"]:.3f} (>=8 mm {x["thick_node_recall_ge8"]:.3f}) | '
              f'thick nodes/100 mm {x["thick_nodes_per_100mm"]:.2f} | drawn >=5 {x["drawn_ge5"]:.3f} >=8 {x["drawn_ge8"]:.3f} | map >=5 {x["map_ge5"]:.3f} '
              f'>=8 {x["map_ge8"]:.3f} | edge F1 {x["edge_f1"]:.4f} node F1 {x["node_f1"]:.4f} cl R {x["centreline_recall"]:.3f} | '
              f'radius MAE {x["radius_mae_mm"]:.3f} mm', flush=True)
    for name, v in paired.items():
        print(name, 'GATE', 'PASS' if v['gate_pass'] else 'FAIL', ' | '.join(
            f'{m} {v[m]["point"]:+.4f} [{v[m]["ci95"][0]:+.4f}, {v[m]["ci95"][1]:+.4f}] ({v[m]["higher"]}/{len(gate)})' for m in KEYS), flush=True)


if __name__ == '__main__':
    main()
