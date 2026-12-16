#!/usr/bin/env python3
"""Option A multi-dataset CPU evaluation (13 Dec 2026):
TopBrainCTA-iso0484, TopBrainMRA-iso0332, BRAVA-simp2-radius, SyntheticMRI-simp2-radius.

1. Threshold selection per dataset on decoded training volumes (<dec>/<entry>/train_sel):
   - TopBrainCTA-iso0484: all 15 train volumes
   - TopBrainMRA-iso0332: all 15 train volumes
   - BRAVA-simp2-radius: deterministic 16 of 39 train volumes
   - SyntheticMRI-simp2-radius: deterministic 16 of 64 train volumes
   Sweeps NODE_GRID (0.10..0.50) x EDGE_GRID (0.50..0.90) by default (widened to 0.10..0.75 x 0.20..0.90 for
   SyntheticMRI-simp2-radius), traced_only=True, 2 mm cleaning; selects (node_t, edge_t) = argmax pooled Edge F1
   (ties by Node F1).
2. Evaluation on validation volumes (<dec>/<entry>/val, val split ONLY) at selected (node_t, edge_t):
   - Whole-volume graph & centreline metrics (stitch_volume_20261112.score vs 2 mm GT):
     Edge F1 (P/R), Node F1 (P/R), Cl Recall/Precision (1.5 mm, 0.5 mm samples), |Δβ₀|, |Δβ₁|.
   - Whole-volume Curve F1 (1.0 mm tolerance, 0.25 mm arc-length sampling on degree-2 contracted
     branches, exact point-to-segment distance, matching metrics/common_vessel_metrics.py).
   - Whole-volume Radius MAE (mm, length-weighted at kept traced edges vs native physical GT radii:
     native mask EDT ridge for TopBrainCTA/MRA & SyntheticMRI; native SWC physical radii for BRAVA).
   - Subject-paired 95% bootstrap CIs (2000 draws, seed 261213) per dataset, plus Stage-2 patch
     reference metrics from final-v2-nms5-flipavg-edges.json.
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
from scipy.ndimage import distance_transform_edt, maximum_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import bidir_compare_20261212 as BC  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import radius_metric_20261216 as RM  # noqa: E402
import vessel_graph_tool as VT  # noqa: E402
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
TB_BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209')
TB_ORIG = TB_BASE / 'vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original'
BRAVA_SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava_restored_20261212/sources')
SYN_SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/sources_tv_20261213')

SOURCES = {
    'TopBrainCTA-iso0484': TB_BASE / 'iso0484_ct_20261212/sources',
    'TopBrainMRA-iso0332': TB_BASE / 'iso0332_mr_20261212/sources',
    'BRAVA-simp2-radius': BRAVA_SRC,
    'SyntheticMRI-simp2-radius': SYN_SRC,
}

NODE_GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
EDGE_GRID = M.EDGE_GRID
SYN_NODE_GRID = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75)
SYN_EDGE_GRID = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
DATASET_GRIDS = {
    'SyntheticMRI-simp2-radius': (SYN_NODE_GRID, SYN_EDGE_GRID),
}
RBINS = (0.0, 0.7, 1.0, 1.4, 2.0, np.inf)
CURVE_TOL_MM = 1.0
CURVE_STEP_MM = 0.25
METRICS = (
    'edge_f1', 'edge_precision', 'edge_recall',
    'node_f1', 'node_precision', 'node_recall',
    'curve_f1', 'curve_precision', 'curve_recall',
    'centreline_recall', 'centreline_precision',
    'beta0_abs_error', 'beta1_abs_error',
    'radius_mae_mm', 'radius_coverage',
)

_BRAVA_SWC = None


def _brava_swc_map():
    global _BRAVA_SWC
    if _BRAVA_SWC is None:
        man = json.loads((BRAVA_SRC / 'source_manifest.json').read_text())['subjects']
        _BRAVA_SWC = {m['patient_id']: Path(m['primary_swc']) for m in man}
    return _BRAVA_SWC


def _exact_curve_support(src_curves, tgt_curves, tol=CURVE_TOL_MM, step=CURVE_STEP_MM):
    """Exact point-to-polyline support count matching metrics/common_vessel_metrics.py
    (0.25 mm arc-length samples, 1.0 mm Euclidean distance to continuous segments),
    accelerated via cKDTree on <=0.5 mm sub-segment midpoints."""
    q_pts = [sample_polyline_by_arclength(np.asarray(c, float), step) for c in src_curves if len(c) >= 1]
    if not q_pts:
        return 0, 0
    queries = np.concatenate(q_pts)

    seg_a, seg_b = [], []
    for c in tgt_curves:
        pts = np.asarray(c, dtype=np.float64)
        if len(pts) == 1:
            seg_a.append(pts[0:1])
            seg_b.append(pts[0:1])
            continue
        p0, p1 = pts[:-1], pts[1:]
        seglen = np.linalg.norm(p1 - p0, axis=1)
        valid = seglen > 0
        if not valid.any():
            seg_a.append(pts[0:1])
            seg_b.append(pts[0:1])
            continue
        for u, v, ln in zip(p0[valid], p1[valid], seglen[valid]):
            if ln <= 0.5:
                seg_a.append(u[None, :])
                seg_b.append(v[None, :])
            else:
                n_sub = int(np.ceil(ln / 0.5))
                ts = np.linspace(0.0, 1.0, n_sub + 1)[:, None]
                sub = u[None, :] + ts * (v - u)[None, :]
                seg_a.append(sub[:-1])
                seg_b.append(sub[1:])
    if not seg_a:
        return 0, int(len(queries))

    a = np.vstack(seg_a)
    b = np.vstack(seg_b)
    ab = b - a
    len2 = np.einsum('ij,ij->i', ab, ab)
    mid = 0.5 * (a + b)
    max_half = 0.5 * float(np.sqrt(len2).max()) if len(len2) else 0.0
    search_r = tol + max_half + 1e-6

    tree = cKDTree(mid)
    hits = np.zeros(len(queries), dtype=bool)

    # First-pass fast filter: queries within tol of a segment endpoint/midpoint definitely pass
    end_tree = cKDTree(np.vstack([a, b]))
    d_end, _ = end_tree.query(queries, workers=1)
    hits |= (d_end <= tol)

    need = np.flatnonzero((~hits) & (d_end <= tol + 2.0 * max_half + 1e-6))
    if len(need):
        cand_lists = tree.query_ball_point(queries[need], r=search_r, workers=1)
        for q_idx, seg_ids in zip(need, cand_lists):
            if not seg_ids:
                continue
            si = np.asarray(seg_ids, dtype=int)
            sa = a[si]
            sab = ab[si]
            sl2 = len2[si]
            rel = queries[q_idx][None, :] - sa
            t = np.where(sl2 > 0, np.einsum('sd,sd->s', rel, sab) / np.maximum(sl2, 1e-18), 0.0)
            t = np.clip(t, 0.0, 1.0)
            res = rel - t[:, None] * sab
            d2 = np.einsum('sd,sd->s', res, res)
            if float(d2.min()) <= tol * tol:
                hits[q_idx] = True
    return int(hits.sum()), int(len(queries))


def _contract_branches(n_nodes, edges):
    """Contract degree-2 chains on a multigraph (preserving self-loops and parallel edges)."""
    adj = [[] for _ in range(n_nodes)]
    for ei, (u, v, _) in enumerate(edges):
        u, v = int(u), int(v)
        adj[u].append((v, ei))
        adj[v].append((u, ei))

    def step_poly(cur, ei):
        u, v, pl = edges[ei]
        c = np.asarray(pl, dtype=np.float64)
        return c[::-1] if (u != v and cur == v) else c

    anchors = {i for i, nbrs in enumerate(adj) if len(nbrs) != 2}
    visited = set()
    branches = []

    for start in sorted(anchors):
        for nbr, ei in sorted(adj[start]):
            if ei in visited:
                continue
            visited.add(ei)
            pieces = [step_poly(start, ei)]
            cur = nbr
            while cur not in anchors and cur != start:
                nbr2, ej = next((nb, idx) for nb, idx in adj[cur] if idx not in visited)
                visited.add(ej)
                pieces.append(step_poly(cur, ej)[1:])
                cur = nbr2
            branches.append(pieces[0] if len(pieces) == 1 else np.concatenate(pieces))

    for ei, (u, v, _) in enumerate(edges):
        if ei in visited:
            continue
        visited.add(ei)
        start = int(u)
        pieces = [step_poly(start, ei)]
        cur = int(v)
        while cur != start:
            nbr2, ej = next((nb, idx) for nb, idx in adj[cur] if idx not in visited)
            visited.add(ej)
            pieces.append(step_poly(cur, ej)[1:])
            cur = nbr2
        branches.append(pieces[0] if len(pieces) == 1 else np.concatenate(pieces))

    return branches


def _curve_counts(g_pred, gt2):
    pn, pe = np.asarray(g_pred[0], float).reshape(-1, 3), g_pred[1]
    gn, ge = np.asarray(gt2[0], float).reshape(-1, 3), gt2[1]
    p_branches = _contract_branches(len(pn), pe)
    g_branches = _contract_branches(len(gn), ge)

    p_ok, p_tot = _exact_curve_support(p_branches, g_branches)
    g_ok, g_tot = _exact_curve_support(g_branches, p_branches)
    return dict(curve_pred_ok=p_ok, curve_pred_tot=p_tot, curve_gt_ok=g_ok, curve_gt_tot=g_tot)


def _gt_with_radius(entry, pid):
    """Return (q_mm, r_mm) in the decoder's `nodes @ A.T` frame (`world - decoder_affine[:3, 3]`)."""
    dec_src = SOURCES[entry]
    dec_aff = nib.load(str(dec_src / 'seg' / f'{pid}.nii.gz')).affine

    if entry == 'BRAVA-simp2-radius':
        swc_p = _brava_swc_map()[pid]
        seg_p = dec_src / 'seg' / f'{pid}.nii.gz'
        g = VT.VesselGraph.from_doc(VT.import_swc(swc_p, frame='brava', image=seg_p))
        q_list, r_list = [], []
        for i in range(len(g.edges)):
            c = g.curve(i, 0.5)
            rr = g.curve_radii(i, 0.5)
            if rr is not None and len(c):
                ok = np.isfinite(rr) & (rr > 0)
                if ok.any():
                    q_list.append(c[ok])
                    r_list.append(rr[ok])
        q_world = np.concatenate(q_list)
        r_mm = np.concatenate(r_list).astype(np.float64)
        return q_world - dec_aff[:3, 3], r_mm

    if entry == 'TopBrainCTA-iso0484':
        nat_src = TB_ORIG / 'ct'
        graph_link = nat_src / 'graphs' / 'adaptive' / pid
    elif entry == 'TopBrainMRA-iso0332':
        nat_src = TB_ORIG / 'mr'
        graph_link = nat_src / 'graphs' / 'adaptive' / pid
    elif entry == 'SyntheticMRI-simp2-radius':
        nat_src = SYN_SRC
        graph_link = nat_src / 'graphs' / pid
    else:
        raise ValueError(entry)

    seg_path = nat_src / 'seg' / f'{pid}.nii.gz'
    img = nib.load(str(seg_path))
    vol = np.asarray(img.dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)
    ridge = maximum_filter(edt, size=3)
    inv = np.linalg.inv(img.affine)
    shape = np.array(vol.shape)
    g = VT.VesselGraph.from_doc(VT.import_source(graph_link, image=seg_path))
    q_list = [g.curve(i, 0.5) for i in range(len(g.edges))]
    q_world = np.concatenate(q_list) if q_list else np.zeros((0, 3))
    vox = np.clip(np.rint(q_world @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, shape - 1)
    r_mm = ridge[vox[:, 0], vox[:, 1], vox[:, 2]].astype(np.float64)
    return q_world - dec_aff[:3, 3], r_mm


def _eval_one(job):
    entry, pid, d_str, t, e = job
    t0 = time.time()
    d = Path(d_str)
    M.CTX['source_root'] = SOURCES[entry]
    gt2 = M.gt_of(pid)[0]
    g_pred = M.graph_d1(d, pid, t, e, {}, traced_only=True)
    sc_vol = S.score(g_pred, gt2)
    cv = _curve_counts(g_pred, gt2)

    doc = pickle.loads((d / f'{pid}.pkl').read_bytes())
    assert doc.get('bidirectional_edges', False), f'{entry} {pid} not bidirectional_edges'
    res = doc['per_threshold'][t]
    q, r = _gt_with_radius(entry, pid)
    rbin = np.clip(np.digitize(r, RBINS) - 1, 0, len(RBINS) - 2)
    sc, tr, cur = np.asarray(res['scores']), np.asarray(res['traced']).astype(bool), np.asarray(res['curves_mm'])
    keep = (sc >= e) & tr
    rad_err = RM.radius_errors(res, e, q, r)  # 16 Dec 2026: shared audit-fixed metric (scripts/radius_metric_20261216.py)
    ok = np.isfinite(rad_err)
    row = dict(
        patient=pid,
        score=sc_vol,
        **cv,
        radius_err_sum=float(rad_err[ok].sum()),
        radius_n=int(ok.sum()),
        radius_gt_n=int(len(q)),
        radius_bins=[[float(rad_err[ok & (rbin == b)].sum()), int((ok & (rbin == b)).sum()), int((rbin == b).sum())] for b in range(len(RBINS) - 1)],
        has_radius='radius_mm' in res,
    )
    cp_ = cv['curve_pred_ok'] / max(1, cv['curve_pred_tot'])
    cr_ = cv['curve_gt_ok'] / max(1, cv['curve_gt_tot'])
    cf1 = 2 * cp_ * cr_ / max(1e-12, cp_ + cr_) if (cp_ + cr_ > 0) else 0.0
    ef1 = S.pooled([sc_vol])['edge_f1']
    rmae = row['radius_err_sum'] / max(1, row['radius_n'])
    print(f'VAL {entry} {pid}: eF1={ef1:.3f} cF1={cf1:.3f} rMAE={rmae:.3f}mm ({time.time() - t0:.1f}s)', flush=True)
    return pid, row


def pooled_metrics(rows):
    p = S.pooled([r['score'] for r in rows])
    cp = sum(r['curve_pred_ok'] for r in rows) / max(1, sum(r['curve_pred_tot'] for r in rows))
    cr = sum(r['curve_gt_ok'] for r in rows) / max(1, sum(r['curve_gt_tot'] for r in rows))
    cf1 = 2 * cp * cr / (cp + cr) if (cp + cr) > 0 else 0.0
    r_sum = sum(r['radius_err_sum'] for r in rows)
    r_n = sum(r['radius_n'] for r in rows)
    r_gt = sum(r['radius_gt_n'] for r in rows)
    return dict(
        edge_f1=float(p['edge_f1']),
        edge_precision=float(p['edge_precision']),
        edge_recall=float(p['edge_recall']),
        node_f1=float(p['node_f1']),
        node_precision=float(p['node_precision']),
        node_recall=float(p['node_recall']),
        curve_f1=float(cf1),
        curve_precision=float(cp),
        curve_recall=float(cr),
        centreline_recall=float(p['centreline_recall']),
        centreline_precision=float(p['centreline_precision']),
        beta0_abs_error=float(p['beta0_abs_error']),
        beta1_abs_error=float(p['beta1_abs_error']),
        radius_mae_mm=float(r_sum / r_n) if r_n else float('nan'),
        radius_coverage=float(r_n / r_gt) if r_gt else 0.0,
    )


def radius_bins(rows):
    out = {}
    for b in range(len(RBINS) - 1):
        s = sum(r['radius_bins'][b][0] for r in rows)
        n = sum(r['radius_bins'][b][1] for r in rows)
        gt_n = sum(r['radius_bins'][b][2] for r in rows)
        out[f'{RBINS[b]:g}-{RBINS[b + 1]:g}'] = dict(
            mae_mm=(s / n if n else None),
            covered_mm=n * 0.5,
            gt_mm=gt_n * 0.5,
            coverage=(n / gt_n if gt_n else None),
        )
    return out


def bootstrap_ci(rows, n_boot=2000, seed=261213):
    rng = np.random.default_rng(seed)
    n = len(rows)
    boots = [pooled_metrics([rows[i] for i in rng.integers(n, size=n)]) for _ in range(n_boot)]
    point = pooled_metrics(rows)
    out = {}
    for k in METRICS:
        vals = [b[k] for b in boots if np.isfinite(b[k])]
        out[k] = dict(
            point=float(point[k]),
            ci95=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [None, None],
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dec', type=Path, required=True, help='decode root containing <entry>/{train_sel,val}')
    ap.add_argument('--runs-root', type=Path, default=SCRATCH / 'experiments/gnbm/dense_graph_20261030')
    ap.add_argument('--run-name', default='traced_unet_wide_optA_r1213')
    ap.add_argument('--entries', nargs='+', default=list(SOURCES))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '16')))
    a = ap.parse_args()

    plan_all = json.loads((ROOT / 'experiments/multidataset_continuous/plan.json').read_text())['datasets']
    results = {}

    with mp.get_context('fork').Pool(a.workers) as pool:
        for entry in a.entries:
            t0 = time.time()
            d_tr = a.dec / entry / 'train_sel'
            d_va = a.dec / entry / 'val'
            tr_pids = sorted(p.stem for p in d_tr.glob('*.pkl'))
            va_pids = sorted(p.stem for p in d_va.glob('*.pkl'))
            plan_va = sorted({s.split('_')[1] for s in plan_all[entry]['val_ids']})
            plan_tr = sorted({s.split('_')[1] for s in plan_all[entry]['train_ids']})
            assert va_pids == plan_va, (entry, 'val mismatch', va_pids, plan_va)
            assert set(tr_pids).issubset(set(plan_tr)) and not (set(tr_pids) & set(va_pids)), (entry, 'train/val contamination')

            node_grid, edge_grid = DATASET_GRIDS.get(entry, (NODE_GRID, EDGE_GRID))
            # Assert bidirectional_edges and expected decoded node_grid on train_sel
            for p in tr_pids:
                doc = pickle.loads((d_tr / f'{p}.pkl').read_bytes())
                assert doc.get('bidirectional_edges', False), f'{entry} train_sel {p} not bidirectional_edges'
                missing_t = [t for t in node_grid if t not in doc['per_threshold']]
                assert not missing_t, f'{entry} train_sel {p} missing node thresholds {missing_t}'

            chosen, tables = BC.select_thresholds(
                pool, {'optA': d_tr}, tr_pids, SOURCES[entry], node_grid, edge_grid
            )
            t_star, e_star = chosen['optA']
            sel_table = tables['optA']
            best_key = f'{t_star:g}/{e_star:g}'
            print(f'\n[{entry}] train_sel ({len(tr_pids)} vols): chosen {t_star:g}/{e_star:g} '
                  f'-> train Edge F1={sel_table[best_key]["edge_f1"]:.4f} Node F1={sel_table[best_key]["node_f1"]:.4f}', flush=True)

            per = dict(pool.map(_eval_one, [(entry, p, str(d_va), t_star, e_star) for p in va_pids]))
            rows = [per[p] for p in va_pids]
            pool_val = pooled_metrics(rows)
            ci_val = bootstrap_ci(rows)
            rbins = radius_bins(rows)

            patch_ref = None
            f_path = a.runs_root / entry / a.run_name / 'final-v2-nms5-flipavg-edges.json'
            if f_path.is_file():
                fj = json.loads(f_path.read_text())
                patch_ref = dict(
                    thresholds=fj.get('thresholds'),
                    validation=fj.get('validation'),
                )

            results[entry] = dict(
                train_sel_patients=tr_pids,
                val_patients=va_pids,
                node_grid=list(node_grid),
                edge_grid=list(edge_grid),
                chosen_thresholds=[t_star, e_star],
                train_sel_at_chosen=sel_table[best_key],
                train_sel_table=sel_table,
                val_pooled=pool_val,
                val_bootstrap_ci95=ci_val,
                val_radius_by_bin=rbins,
                val_per_volume=per,
                stage2_patch_ref=patch_ref,
                eval_seconds=time.time() - t0,
            )

    out = dict(
        definition=__doc__,
        decode_root=str(a.dec),
        run_name=a.run_name,
        node_grid=list(NODE_GRID),
        edge_grid=list(EDGE_GRID),
        dataset_grids={
            e: dict(
                node_grid=list(DATASET_GRIDS.get(e, (NODE_GRID, EDGE_GRID))[0]),
                edge_grid=list(DATASET_GRIDS.get(e, (NODE_GRID, EDGE_GRID))[1]),
            )
            for e in a.entries
        },
        curve_tol_mm=CURVE_TOL_MM,
        curve_step_mm=CURVE_STEP_MM,
        bootstrap=dict(resamples=2000, seed=261213),
        datasets=results,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(f'\nWrote {a.out}', flush=True)

    print('\n=== SUMMARY (Validation Whole-Volume, bidir + joint radius, 1.0x) ===', flush=True)
    print('| Dataset | TrainSel | Val | Thr (n/e) | Edge F1 | Node F1 | Curve F1 | Cl P / R | |Δβ₀| | |Δβ₁| | Radius MAE (mm) | Patch Curve F1 |', flush=True)
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|', flush=True)
    for entry, r in results.items():
        v = r['val_pooled']
        t_s, e_s = r['chosen_thresholds']
        pcf1 = r['stage2_patch_ref']['validation']['common_curve_f1'] if r['stage2_patch_ref'] else float('nan')
        print(
            f'| {entry} | {len(r["train_sel_patients"])} | {len(r["val_patients"])} | '
            f'{t_s:.2f} / {e_s:.2f} | {v["edge_f1"]:.4f} | {v["node_f1"]:.4f} | {v["curve_f1"]:.4f} | '
            f'{v["centreline_precision"]:.3f} / {v["centreline_recall"]:.3f} | '
            f'{v["beta0_abs_error"]:.2f} | {v["beta1_abs_error"]:.2f} | '
            f'{v["radius_mae_mm"]:.3f} | {pcf1:.4f} |',
            flush=True,
        )


if __name__ == '__main__':
    main()
