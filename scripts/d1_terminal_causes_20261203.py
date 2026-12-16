#!/usr/bin/env python3
"""Why fuse-and-decode's vessel ends stop short of the annotated tips (3 Dec 2026, CPU; validation, diagnostic, uses GT).

Questions from the user (3 Dec): (1) what the sub-voxel offsets are worth; (2) why predicted terminals sit ~3 mm short
of the GT tips (radius padding? other verified causes); (3) why a branch counts as lost when only its end is short.
On the 8 validation volumes, fuse-and-decode (Direction 1 traced-only) at its training-chosen thresholds 0.20 / 0.70:
  offsets        every node snapped to its voxel centre (the averaged offset removed), rescored;
  node thr.      terminal recall and shortfall at the other saved node thresholds (edge 0.70);
  short ends     the 1,261-type cases of d1_terminal_headroom_20261203 (unmatched predicted terminal on a GT terminal
                 edge whose tip is unmatched). Per case, along the GT edge from the predicted end to the tip:
                 shortfall (mm); averaged centreline probability of the frozen model (max over the 3^3 voxels around
                 each GT sample): at the predicted end, minimum along the tail, at the tip; vessel radius from the GT
                 artery mask (Euclidean distance transform, max over 3^3) at the predicted end and at the tip; how far
                 the mask continues beyond the tip along the end tangent; nearest node of the per-window patch graphs
                 (node 0.20 / edge 0.75 rows) to the tip, among windows that hold the tip >= 8 voxels from every face;
  terminal edges every GT terminal edge: share of its length drawn by the prediction (<= 1.5 mm), found or missed.
usage: d1_terminal_causes_20261203.py --d1 DIR --maps DIR --rows DIR --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import patch_fusion_oracle_20261202 as PF  # noqa: E402
from d1_terminal_headroom_20261203 import degrees, terminal_moves  # noqa: E402

VAL = '000239 000242 000245 000247 000255 000261 000263 000273'.split()
CTX = {}
NB = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


def vox(mm, Ainv):
    return np.asarray(mm, float) @ Ainv.T


def sample_max(vol, v):
    """max of vol over the 3^3 voxels around each (rounded) voxel position v (n, 3); outside = 0."""
    idx = np.rint(v).astype(int)[:, None, :] + NB[None]
    ok = np.all((idx >= 0) & (idx < np.asarray(vol.shape)), axis=-1)
    out = np.zeros(idx.shape[:2], float)
    out[ok] = vol[idx[ok][:, 0], idx[ok][:, 1], idx[ok][:, 2]]
    return out.max(1)


def edt_at(seg, points_v, spacing, margin_mm=15.0):
    """Euclidean distance (mm) to the mask background, max over 3^3, at voxel points, from one crop."""
    m = np.ceil(margin_mm / spacing).astype(int)
    lo = np.maximum(np.floor(points_v.min(0)).astype(int) - m, 0)
    hi = np.minimum(np.ceil(points_v.max(0)).astype(int) + m + 1, seg.shape)
    crop = seg[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    d = ndimage.distance_transform_edt(crop, sampling=spacing)
    return sample_max(d, points_v - lo)


def beyond_tip(seg, tail_mm, Ainv, step=0.25, limit=15.0):
    """mm the mask continues beyond the tip along the end tangent (0 when the tip voxel is already outside)."""
    tip = tail_mm[-1]
    back = tail_mm[max(0, len(tail_mm) - 5)] if len(tail_mm) > 1 else tip
    t = tip - back
    if np.linalg.norm(t) < 1e-6:
        return float('nan')
    t = t / np.linalg.norm(t)
    s = 0.0
    while s < limit:
        v = np.rint(vox(tip + (s + step) * t, Ainv)).astype(int)
        if np.any(v < 0) or np.any(v >= seg.shape) or not seg[tuple(v)]:
            break
        s += step
    return s


def one(patient):
    a = CTX['a']
    gt, _, _ = M.gt_of(patient)
    gn, ge = gt
    gn = np.asarray(gn, float).reshape(-1, 3)
    doc = pickle.loads((a.d1 / f'{patient}.pkl').read_bytes())
    A = np.asarray(doc['A'], float)
    Ainv = np.linalg.inv(A)
    spacing = np.linalg.norm(A, axis=0)
    out = dict(thresholds={})
    cache = {}
    gdeg = degrees(len(gn), ge)
    n_term = int((gdeg == 1).sum())
    for t in sorted(doc['per_threshold']):
        pn, pe = M.graph_d1(a.d1, patient, t, CTX['t'][1], cache, traced_only=True)
        pn = np.asarray(pn, float).reshape(-1, 3)
        m = S.node_matching(pn, gn)
        found_t = sum(1 for g in m.values() if gdeg[g] == 1)
        mv = terminal_moves(pn, pe, gn, ge, m)
        out['thresholds'][str(t)] = dict(score={k: int(v) for k, v in S.score((pn, pe), gt).items()}, terminal_found=found_t, gt_terminals=n_term,
                                         short_ends=len(mv), shortfall_median=float(np.median([x[0] for x in mv])) if mv else None)
    # the adopted point
    pn, pe = M.graph_d1(a.d1, patient, CTX['t'][0], CTX['t'][1], cache, traced_only=True)
    pn = np.asarray(pn, float).reshape(-1, 3)
    m = S.node_matching(pn, gn)
    snapped = np.rint(vox(pn, Ainv)) @ A.T
    out['offsets'] = dict(with_offsets={k: int(v) for k, v in S.score((pn, pe), gt).items()},
                          snapped_to_voxel={k: int(v) for k, v in S.score((snapped, pe), gt).items()},
                          snap_shift_mm_median=float(np.median(np.linalg.norm(snapped - pn, axis=1))))
    # terminal edges: drawn share
    ptree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in pe]))
    inv = {g: p for p, g in m.items()}
    pool = Counter(tuple(sorted((m[x], m[y]))) for x, y, _ in pe if x in m and y in m and x != y)
    te = Counter()
    for x, y, pl in ge:
        if min(gdeg[x], gdeg[y]) != 1:
            continue
        d = S.densify(np.asarray(pl, float), 0.5)
        cov = float((ptree.query(d)[0] <= 1.5).mean())
        key = tuple(sorted((x, y)))
        if pool[key] > 0:
            pool[key] -= 1
            status = 'found'
        else:
            status = 'missed'
        b = 'drawn >= 80%' if cov >= 0.8 else 'drawn 20-80%' if cov >= 0.2 else 'drawn < 20%'
        te[f'{status} {b}'] += 1
        tip_found = any(t in inv for t in (x, y) if gdeg[t] == 1)
        te[f'{status} tip node {"found" if tip_found else "missed"}'] += 1
    out['terminal_edges'] = dict(te)
    # short ends
    moves = terminal_moves(pn, pe, gn, ge, m)
    src = Path(CTX['source_root'])
    seg = np.asanyarray(nib.load(str(src / 'seg' / f'{patient}.nii.gz')).dataobj) > 0
    with np.load(a.maps / f'{patient}-centreline.npz') as z:
        prob = z['prob_u8']
    assert prob.shape == seg.shape, (prob.shape, seg.shape)
    rows = pickle.loads((a.rows / 'overlap' / f'{patient}-node{a.rows_t:g}.pkl').read_bytes())  # nodes >= max(rows_t, PF.NODE_T)
    meta = json.loads((a.rows / 'overlap' / 'meta' / f'{patient}.json').read_text())
    PF.CTX['a'] = None
    nodes, npatch, _, _, _, _ = PF.patch_graphs(rows, np.asarray(meta['A'], float), meta['starts'])
    starts = np.asarray([r['start'] for r in rows], float)
    ntree = cKDTree(nodes)
    recs = []
    for short, p, tg, tail in moves:
        tail = np.asarray(tail, float)
        tv = vox(tail, Ainv)
        pr = sample_max(prob, tv) / 255.0
        r = edt_at(seg, tv[[0, -1]], spacing)
        tipv = tv[-1]
        cand = ntree.query_ball_point(gn[tg], 8.0)
        best = np.inf
        for j in cand:
            loc = tipv - starts[npatch[j]]
            if np.all(loc >= 8) and np.all(loc <= PF.SIZE - 1 - 8):
                best = min(best, float(np.linalg.norm(nodes[j] - gn[tg])))
        recs.append(dict(shortfall=float(short), prob_at_end=float(pr[0]), prob_min_tail=float(pr.min()), prob_at_tip=float(pr[-1]),
                         radius_at_end=float(r[0]), radius_at_tip=float(r[1]), mask_beyond_tip=beyond_tip(seg, tail, Ainv),
                         prob_pred_node=float(sample_max(prob, vox(pn[p][None], Ainv))[0] / 255.0),
                         patch_node_to_tip=best if np.isfinite(best) else None))
    out['short_ends'] = recs
    print(patient, f'{len(recs)} short ends; offsets: edge TP {out["offsets"]["with_offsets"]["edge_tp"]} -> {out["offsets"]["snapped_to_voxel"]["edge_tp"]}', flush=True)
    return patient, out


def q(x, ps=(25, 50, 75)):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return [round(float(v), 3) for v in np.percentile(x, ps)] if len(x) else None


def main():
    global VAL
    ap = argparse.ArgumentParser()
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--rows-t', type=float, default=0.2, help='node threshold of the per-window rows file (IXI: only 0.35 exists)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--patients', nargs='+', default=VAL, help='validation volumes (default: the 8 PARSE ones)')
    ap.add_argument('--node-t', type=float, default=0.2, help="fuse-and-decode node threshold (default PARSE's chosen 0.20)")
    ap.add_argument('--edge-t', type=float, default=0.7, help="fuse-and-decode edge threshold (default PARSE's chosen 0.70)")
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    src = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    M.CTX.update(source_root=src)
    CTX.update(a=a, source_root=str(src), t=(round(a.node_t, 4), round(a.edge_t, 4)))
    VAL = sorted(a.patients)
    with mp.get_context('fork').Pool(min(len(VAL), int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))) as pool:
        per = dict(pool.map(one, VAL, chunksize=1))
    S_ = {}
    for t in per[VAL[0]]['thresholds']:
        rows = [per[p]['thresholds'][t] for p in VAL]
        pl = S.pooled([r['score'] for r in rows])
        S_[t] = dict(edge_f1=pl['edge_f1'], node_precision=pl['node_precision'], node_recall=pl['node_recall'],
                     terminal_recall=sum(r['terminal_found'] for r in rows) / sum(r['gt_terminals'] for r in rows),
                     short_ends=sum(r['short_ends'] for r in rows), shortfall_median_of_volumes=float(np.median([r['shortfall_median'] for r in rows if r['shortfall_median'] is not None])))
    off = {k: S.pooled([per[p]['offsets'][k] for p in VAL]) for k in ('with_offsets', 'snapped_to_voxel')}
    off = {k: dict(node_f1=v['node_f1'], edge_f1=v['edge_f1'], node_precision=v['node_precision'], node_recall=v['node_recall']) for k, v in off.items()}
    off['snap_shift_mm_median_of_volumes'] = float(np.median([per[p]['offsets']['snap_shift_mm_median'] for p in VAL]))
    te = Counter()
    for p in VAL:
        te.update(per[p]['terminal_edges'])
    recs = [r for p in VAL for r in per[p]['short_ends']]
    sh = np.asarray([r['shortfall'] for r in recs])
    ra = np.asarray([r['radius_at_end'] for r in recs])
    pt = [r['patch_node_to_tip'] for r in recs]
    has = [x for x in pt if x is not None]
    summary = dict(
        n_short_ends=len(recs),
        shortfall_mm=q(sh), radius_at_end_mm=q(ra), radius_at_tip_mm=q([r['radius_at_tip'] for r in recs]),
        shortfall_over_radius=q(sh / np.maximum(ra, 1e-3)),
        spearman_shortfall_radius=float(np.corrcoef(np.argsort(np.argsort(sh)), np.argsort(np.argsort(ra)))[0, 1]) if len(recs) > 2 else None,
        tip_outside_mask_share=float(np.mean([r['radius_at_tip'] <= 0 for r in recs])),
        mask_beyond_tip_mm=q([r['mask_beyond_tip'] for r in recs]),
        prob_at_pred_node=q([r['prob_pred_node'] for r in recs]), prob_at_end_on_gt=q([r['prob_at_end'] for r in recs]),
        prob_min_tail=q([r['prob_min_tail'] for r in recs]), prob_at_tip=q([r['prob_at_tip'] for r in recs]),
        share_tail_prob_min_ge_0_5=float(np.mean([r['prob_min_tail'] >= 0.5 for r in recs])),
        share_tip_prob_ge_0_5=float(np.mean([r['prob_at_tip'] >= 0.5 for r in recs])),
        patch_interior_windows_available=len(has),
        patch_node_within_2mm_of_tip_share=float(np.mean([x <= 2.0 for x in has])) if has else None,
        patch_node_to_tip_mm=q(has))
    res = dict(definition=__doc__, thresholds=list(CTX['t']), entry=a.entry, patients=VAL, summary=summary, node_thresholds=S_, offsets=off, terminal_edges=dict(sorted(te.items())), per_volume=per)
    a.out.write_text(json.dumps(res, indent=1, default=float) + '\n')
    print(json.dumps(dict(summary=summary, node_thresholds=S_, offsets=off, terminal_edges=dict(sorted(te.items()))), indent=1), flush=True)


if __name__ == '__main__':
    main()
