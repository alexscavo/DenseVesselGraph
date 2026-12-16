#!/usr/bin/env python3
"""Node recall step 0, D1 + D2 (15 Dec 2026; docs/research/node_recall_step0_20261215.md). CPU, descriptive.

D1: every GT node (G2 = the adopted 2 mm GT, and G0 = the raw GT of today's thin_node_recall) gets its class
(terminal / border end / junction), radius, lenient hit (a peak >= t within max(2 mm, r)), strict detection hit
(one-to-one 2 mm matching of the peaks >= t, the node F1 rule), strict graph hit (the same against the nodes of the
scored graph, i.e. the official volume node recall: the 2 mm cleaning drops nodes without a kept edge), and for
misses one cause: C1 sub-threshold peak (score bins), C2 heat without a peak, C3 no heat, C0 peak shared with another
GT node, C4 detected but not in the scored graph; crossed with the averaged centreline map (>= 0.5 within 1 mm).
Threshold-free: node precision / recall and thin recall along the peak scores.
D2: what the threshold competes against: band peaks [0.10, t) and strict false peaks >= t classed F1 duplicate,
F2 on the GT centreline, F3 past a GT end, F4 unannotated vessel (map on + Frangi >= q10 of the true peaks), F5 map on
not tube-like, F6 map off.
Inputs: <heat dir>/<split>/<pid>-heat.npz + -centreline.npz (node_recall_heat_gpu.slurm) and the reference decode
(<ref dir>/<split>/<pid>.pkl) for the scored graph. Checks (printed and stored): G0 lenient thin recall and the graph
node F1 must reproduce the documented reference numbers.
usage: node_recall_step0_20261215.py <ixi|parse> --split <val|train16|gate> [--workers 8] [--limit N]
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
HEAT = SCRATCH / 'experiments/gnbm/node_recall_step0_20261215/heat'
OUT = ROOT / 'experiments/node_recall_step0_20261215'
SCORE_BINS = (0.02, 0.05, 0.10, 0.15)  # C1 bins: [0.02,0.05), [0.05,0.10), [0.10,0.15), [0.15,t)
GRID = np.round(np.arange(0.02, 0.61, 0.01), 2)
PREC_TARGETS = (0.70, 0.75, 0.80)
BAND_LO = 0.10
TOL_NODE, TOL_CL, F3_MM, BORDER_VOX, MAP_MM = 2.0, 1.5, 10.0, 3.0, 1.0
FRANGI_HALF = 12
CTX = {}


def config(ds, split):
    if ds == 'ixi':
        import t1_ixi_eval_20261211 as T1E
        ref = {'val': 'val', 'train16': 'train16'}[split]
        return dict(ds=ds, split=split, t=0.25, e=0.85, thin=T1E.THICK, src=T1E.ISO_SRC, norm='legacy_mad_clip_v1',
                    ref=SCRATCH / f'experiments/gnbm/stage1_ablations_20261214/decode/control/{ref}',
                    heat=HEAT / 'ixi' / split, checks=dict(val=dict(thin_node_recall_g0=0.6424, node_f1=0.6479)).get(split, {}))
    import t2pilot_gate_20261210 as T2P
    return dict(ds=ds, split=split, t=0.20, e=0.50, thin=1.5, src=T2P.SRC, norm='window_-1000_700_v1',
                ref=SCRATCH / f'experiments/gnbm/bidir_eval_20261212/parse_sig/{split}', heat=HEAT / 'parse' / split,
                checks=dict(val=dict(node_f1=0.5543)).get(split, {}))


def gt_raw(c, pid):
    """Raw GT samples q (decoder frame mm), radii r, raw GT nodes gn (degree != 2): exactly as the reference metrics."""
    if c['ds'] == 'ixi':
        import t1_ixi_eval_20261211 as T1E
        q_world, r, gn_world = T1E._gt_world_with_radius(pid)
        t_off = nib.load(str(T1E.ISO_SRC / 'seg' / f'{pid}.nii.gz')).affine[:3, 3]
        return q_world - t_off, r, gn_world - t_off
    import t2pilot_gate_20261210 as T2P
    q, r, gn, _ = T2P.gt_raw(pid)
    return q, r, gn


def ball_max(vol, A_inv, centres_mm, radii_mm):
    """Max of vol (uint8) inside a ball of radius radii_mm (mm) around each centre (mm, decoder frame)."""
    out = np.zeros(len(centres_mm), np.int32)
    shape = np.asarray(vol.shape)
    step = np.linalg.norm(np.linalg.inv(A_inv), axis=0)  # mm per voxel along each axis
    for k, (p, rad) in enumerate(zip(centres_mm, radii_mm)):
        v = p @ A_inv.T
        h = np.ceil(rad / step).astype(int)
        lo, hi = np.maximum(np.floor(v).astype(int) - h, 0), np.minimum(np.ceil(v).astype(int) + h + 1, shape)
        if np.any(hi <= lo):
            continue
        sub = vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        g = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
        d = np.linalg.norm((g - v) @ np.linalg.inv(A_inv).T, axis=1)
        m = d <= rad
        if m.any():
            out[k] = int(sub.reshape(-1)[m].max())
    return out


def frangi_at(img, A_inv, pts_mm):
    from skimage.filters import frangi
    out = np.full(len(pts_mm), np.nan)
    shape = np.asarray(img.shape)
    for k, p in enumerate(pts_mm):
        v = np.rint(p @ A_inv.T).astype(int)
        lo, hi = np.maximum(v - FRANGI_HALF, 0), np.minimum(v + FRANGI_HALF + 1, shape)
        crop = img[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].astype(np.float64)
        if min(crop.shape) < 7:
            continue
        f = frangi(crop, sigmas=(1, 2, 3), black_ridges=False)
        c = v - lo
        out[k] = float(f[max(c[0] - 1, 0):c[0] + 2, max(c[1] - 1, 0):c[1] + 2, max(c[2] - 1, 0):c[2] + 2].max())
    return out


def g2_classes(nodes, edges, A_inv, shape):
    deg = np.zeros(len(nodes), int)
    for a, b, _ in edges:
        deg[a] += 1
        deg[b] += 1
    vox = nodes @ A_inv.T
    near_box = np.any((vox < BORDER_VOX - 0.5) | (vox > np.asarray(shape) - 1 - BORDER_VOX + 0.5), axis=1)
    cls = np.where(deg >= 3, 'junction', np.where(deg == 1, np.where(near_box, 'border', 'terminal'), 'other'))
    return cls, deg


def incident_radii(nodes, edges, qt, r):
    """Per node: median radius of each incident branch, 1-4 mm along it (all of it if shorter)."""
    out = [[] for _ in nodes]
    for a, b, pl in edges:
        pl = np.asarray(pl, float)
        for end, path in ((a, pl), (b, pl[::-1])):
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            sel = (arc >= 1.0) & (arc <= 4.0)
            pts = path[sel] if sel.sum() >= 2 else path[1:] if len(path) > 1 else path
            out[end].append(float(np.median(r[qt.query(pts)[1]])))
    return out


def analyse(pid):
    c = CTX['c']
    t, e = c['t'], c['e']
    M.CTX['source_root'] = c['src']
    gt2 = M.gt_of(pid)[0]
    gnodes, gedges = np.asarray(gt2[0], float), gt2[1]
    q, r, g0 = gt_raw(c, pid)
    qt = cKDTree(q)
    with np.load(c['heat'] / f'{pid}-heat.npz') as z:
        heat, peaks, ps, A, shape = z['heat_u8'], z['peaks_mm'].astype(float), z['peak_scores'].astype(float), z['A'], tuple(z['shape'])
    with np.load(c['heat'] / f'{pid}-centreline.npz') as z:
        cmap = z['prob_u8']
    A_inv = np.linalg.inv(A)
    doc = pickle.loads((c['ref'] / f'{pid}.pkl').read_bytes())
    ref_nodes = np.asarray(doc['per_threshold'][t]['nodes_mm'], float)
    on = ps >= t
    same = len(ref_nodes) == on.sum() and (not len(ref_nodes) or cKDTree(peaks[on]).query(ref_nodes)[0].max() < 1e-3)

    # ---- D1 on G2
    r2 = r[qt.query(gnodes)[1]]
    thin2 = r2 < c['thin']
    cls, deg = g2_classes(gnodes, gedges, A_inv, shape)
    inc = incident_radii(gnodes, gedges, qt, r)
    tol = np.maximum(TOL_NODE, r2)
    ptree = cKDTree(peaks) if len(peaks) else None
    best = np.zeros(len(gnodes))
    if ptree is not None:
        for k, js in enumerate(ptree.query_ball_point(gnodes, tol)):
            best[k] = ps[js].max() if js else 0.0
    lenient = best >= t
    m_det = S.node_matching(peaks[on], gnodes)  # pred index -> gt index
    det = np.zeros(len(gnodes), bool)
    det[list(m_det.values())] = True
    graph = M.graph_d1(c['ref'], pid, t, e, {}, traced_only=True)
    m_gr = S.node_matching(np.asarray(graph[0], float).reshape(-1, 3), gnodes)
    grh = np.zeros(len(gnodes), bool)
    grh[list(m_gr.values())] = True
    hmax = ball_max(heat, A_inv, gnodes, tol)
    mapon = ball_max(cmap, A_inv, gnodes, np.full(len(gnodes), MAP_MM)) >= 128
    cause = np.full(len(gnodes), '', dtype=object)
    for k in range(len(gnodes)):
        if not lenient[k]:
            if best[k] >= SCORE_BINS[0]:
                b = int(np.searchsorted(SCORE_BINS, best[k], side='right'))  # 1..4
                cause[k] = ('C1a', 'C1b', 'C1c', 'C1d')[b - 1]
            else:
                cause[k] = 'C2' if hmax[k] >= round(0.02 * 255) else 'C3'
        elif not det[k]:
            cause[k] = 'C0'
        elif not grh[k]:
            cause[k] = 'C4'
    nodes_rows = dict(cls=cls.tolist(), r=r2.tolist(), thin=thin2.tolist(), best=best.tolist(), lenient=lenient.tolist(), det=det.tolist(),
                      graph=grh.tolist(), cause=cause.tolist(), mapon=mapon.tolist(), deg=deg.tolist(),
                      inc_min=[min(x) if x else None for x in inc], inc_max=[max(x) if x else None for x in inc])

    # ---- G0 (today's thin_node_recall) and its relation to G2
    rg0 = r[qt.query(g0)[1]]
    hit0 = (cKDTree(peaks[on]).query(g0)[0] <= np.maximum(TOL_NODE, rg0)) if on.any() else np.zeros(len(g0), bool)
    in_g2 = cKDTree(gnodes).query(g0)[0] <= TOL_NODE if len(gnodes) else np.zeros(len(g0), bool)
    g0_rows = dict(thin=(rg0 < c['thin']).tolist(), hit=hit0.tolist(), in_g2=in_g2.tolist())

    # ---- threshold-free curves (strict on G2, lenient thin)
    curve = []
    for th in GRID:
        k = ps >= th
        m = S.node_matching(peaks[k], gnodes)
        hit = np.zeros(len(gnodes), bool)
        hit[list(m.values())] = True
        curve.append(dict(t=float(th), tp=len(m), pred=int(k.sum()), gt=len(gnodes), thin_gt=int(thin2.sum()),
                          thin_strict=int((hit & thin2).sum()), thin_lenient=int(((best >= th) & thin2).sum())))

    # ---- D2: band peaks and strict false peaks >= t
    lo = ps >= BAND_LO
    m_lo = S.node_matching(peaks[lo], gnodes)
    idx_lo = np.flatnonzero(lo)
    true_lo = np.zeros(len(peaks), bool)
    true_lo[idx_lo[list(m_lo.keys())]] = True
    matched_gt_lo = set(m_lo.values())
    idx_on = np.flatnonzero(on)
    true_on = np.zeros(len(peaks), bool)
    true_on[idx_on[list(m_det.keys())]] = True
    band = np.flatnonzero(lo & ~on)
    fp_on = np.flatnonzero(on & ~true_on)
    gs = np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in gedges]) if gedges else np.zeros((1, 3)) + 1e9
    gst = cKDTree(gs)
    rs = r[qt.query(gs)[1]]
    term = gnodes[cls == 'terminal']
    tt = cKDTree(term) if len(term) else None
    gtree = cKDTree(gnodes)
    cand = np.unique(np.r_[band, fp_on, idx_on[true_on[idx_on]]])
    img = None
    norm = c['norm']
    raw = nib.load(str(c['src'] / 'raw' / f'{pid}.nii.gz'))
    import predict_volume_grid_20261112 as P
    img = P.normalise(raw, norm)
    fr = dict(zip(cand.tolist(), frangi_at(img, A_inv, peaks[cand]).tolist()))
    del img
    pmap = ball_max(cmap, A_inv, peaks[cand], np.full(len(cand), 0.75)) >= 128  # ~3x3x3 neighbourhood
    pmap = dict(zip(cand.tolist(), pmap.tolist()))

    def fclass(j, matched_gt):
        p = peaks[j]
        js = gtree.query_ball_point(p, max(TOL_NODE, float(r[qt.query(p)[1]])))
        if any(g in matched_gt for g in js):
            return 'F1'
        d, i = gst.query(p)
        if d <= max(TOL_CL, rs[i]):
            return 'F2'
        if not pmap[j]:
            return 'F6'
        if tt is not None and tt.query(p)[0] <= F3_MM:
            return 'F3'
        return 'F4?'  # F4 / F5 decided after pooling the Frangi reference over the dataset

    band_rows = [dict(score=float(ps[j]), true=bool(true_lo[j]), cls=None if true_lo[j] else fclass(j, matched_gt_lo), frangi=fr[j]) for j in band]
    fp_rows = [dict(score=float(ps[j]), cls=fclass(j, set(m_det.values())), frangi=fr[j]) for j in fp_on]
    tp_frangi = [fr[j] for j in idx_on[true_on[idx_on]]]
    return pid, dict(nodes=nodes_rows, g0=g0_rows, curve=curve, band=band_rows, fp=fp_rows, tp_frangi=tp_frangi,
                     peaks_match_ref=bool(same), graph_score=S.score(graph, gt2), n_peaks_on=int(on.sum()))


def frac(a, b):
    return float(a) / b if b else None


def summarise(c, per):
    rows = list(per.values())
    cat = lambda key, f: np.concatenate([np.asarray(x[key][f], dtype=object if f in ('cls', 'cause') else None) for x in rows])  # noqa: E731
    cls, thin, cause, mapon = cat('nodes', 'cls'), cat('nodes', 'thin').astype(bool), cat('nodes', 'cause'), cat('nodes', 'mapon').astype(bool)
    lenient, det, graph, best = (cat('nodes', k).astype(float) for k in ('lenient', 'det', 'graph', 'best'))
    lenient, det, graph = lenient.astype(bool), det.astype(bool), graph.astype(bool)
    r = cat('nodes', 'r').astype(float)
    out = dict(config={k: str(v) for k, v in c.items() if k != 'checks'}, volumes=len(rows), all_peaks_match_reference=all(x['peaks_match_ref'] for x in rows))
    pooled = S.pooled([x['graph_score'] for x in rows])
    out['graph_scores'] = {k: pooled[k] for k in ('node_f1', 'node_precision', 'node_recall', 'edge_f1')}
    g0thin = np.concatenate([np.asarray(x['g0']['thin'], bool) for x in rows])
    g0hit = np.concatenate([np.asarray(x['g0']['hit'], bool) for x in rows])
    g0in = np.concatenate([np.asarray(x['g0']['in_g2'], bool) for x in rows])
    out['g0'] = dict(thin_nodes=int(g0thin.sum()), thin_lenient_recall=frac((g0hit & g0thin).sum(), g0thin.sum()),
                     thin_misses=int((~g0hit & g0thin).sum()), thin_misses_without_g2_node_within_2mm=int((~g0hit & g0thin & ~g0in).sum()),
                     share_of_thin_misses_not_in_g2=frac((~g0hit & g0thin & ~g0in).sum(), (~g0hit & g0thin).sum()),
                     thin_recall_on_nodes_in_g2=frac((g0hit & g0thin & g0in).sum(), (g0thin & g0in).sum()))
    checks = {}
    if 'thin_node_recall_g0' in c['checks']:
        checks['thin_node_recall_g0'] = dict(expected=c['checks']['thin_node_recall_g0'], got=out['g0']['thin_lenient_recall'])
    if 'node_f1' in c['checks']:
        checks['node_f1'] = dict(expected=c['checks']['node_f1'], got=pooled['node_f1'])
    out['checks'] = checks
    # D1 tables on G2
    tab = {}
    for group, gm in (('thin', thin), ('thick', ~thin), ('all', np.ones_like(thin))):
        for k in ('terminal', 'border', 'junction', 'other', 'any'):
            m = gm & ((cls == k) if k != 'any' else np.ones_like(thin))
            n = int(m.sum())
            if not n:
                continue
            tab[f'{group}/{k}'] = dict(n=n, lenient=frac((lenient & m).sum(), n), strict_detection=frac((det & m).sum(), n),
                                       strict_graph=frac((graph & m).sum(), n), map_on=frac((mapon & m).sum(), n))
    out['d1_recall'] = tab
    causes = ('C1a', 'C1b', 'C1c', 'C1d', 'C2', 'C3', 'C0', 'C4')
    miss_graph = thin & ~graph
    ctab = {}
    for k in ('terminal', 'border', 'junction', 'other', 'any'):
        m = miss_graph & ((cls == k) if k != 'any' else np.ones_like(thin))
        ctab[k] = dict(n=int(m.sum()), **{cc: int((m & (cause == cc)).sum()) for cc in causes},
                       **{f'{cc}_map_on': int((m & (cause == cc) & mapon).sum()) for cc in causes})
    out['d1_thin_graph_miss_causes'] = ctab
    nm = int(miss_graph.sum())
    nlen = int((thin & ~lenient).sum())
    term_miss = miss_graph & (cls == 'terminal')
    out['d1_rules'] = dict(
        thin_graph_misses=nm,
        A_terminal_share_of_thin_strict_misses=frac(term_miss.sum(), nm),
        A_map_on_share_of_those=frac((term_miss & mapon).sum(), term_miss.sum()),
        B_C1_ge_0p05_share_of_thin_lenient_misses=frac((thin & ~lenient & np.isin(cause, ['C1b', 'C1c', 'C1d'])).sum(), nlen),
        C_C3_map_off_share_of_thin_lenient_misses=frac((thin & ~lenient & (cause == 'C3') & ~mapon).sum(), nlen),
        C4_share_of_thin_graph_misses=frac((miss_graph & (cause == 'C4')).sum(), nm),
        C0_share_of_thin_graph_misses=frac((miss_graph & (cause == 'C0')).sum(), nm))
    # junctions by thinnest incident branch
    jm = cls == 'junction'
    imin = cat('nodes', 'inc_min')
    imax = cat('nodes', 'inc_max')
    jt = {}
    for lo_, hi_ in ((0, c['thin'] / 2), (c['thin'] / 2, c['thin']), (c['thin'], 2 * c['thin']), (2 * c['thin'], np.inf)):
        m = jm & np.array([x is not None and lo_ <= x < hi_ for x in imin])
        if m.sum():
            ratio = np.array([b / a for a, b in zip(imin[m], imax[m])], float)
            jt[f'{lo_:.2f}-{hi_:.2f}'] = dict(n=int(m.sum()), strict_graph=frac((graph & m).sum(), m.sum()), lenient=frac((lenient & m).sum(), m.sum()),
                                              median_thick_thin_ratio=float(np.median(ratio)))
    out['d1_junction_by_thinnest_branch_mm'] = jt
    # threshold-free
    cur = {}
    for i, th in enumerate(GRID):
        s = {k: sum(x['curve'][i][k] for x in rows) for k in ('tp', 'pred', 'gt', 'thin_gt', 'thin_strict', 'thin_lenient')}
        cur[f'{th:.2f}'] = dict(precision=frac(s['tp'], s['pred']), recall=frac(s['tp'], s['gt']), thin_strict=frac(s['thin_strict'], s['thin_gt']),
                                thin_lenient=frac(s['thin_lenient'], s['thin_gt']))
    out['curve'] = cur
    atp = {}
    for p in PREC_TARGETS:
        ok = [(v['recall'], v['thin_strict'], v['thin_lenient'], k) for k, v in cur.items() if v['precision'] is not None and v['precision'] >= p]
        atp[f'{p:.2f}'] = dict(zip(('recall', 'thin_strict', 'thin_lenient', 'threshold'), max(ok))) if ok else None
    out['at_precision'] = atp
    # D2
    tpf = np.array([v for x in rows for v in x['tp_frangi'] if v is not None and np.isfinite(v)])
    q10 = float(np.percentile(tpf, 10)) if len(tpf) else None
    out['d2_frangi_q10_true_peaks'] = q10

    def fin(rr):
        cl = rr['cls']
        if cl == 'F4?':
            return 'F4' if (q10 is not None and rr['frangi'] is not None and np.isfinite(rr['frangi']) and rr['frangi'] >= q10) else 'F5'
        return cl
    band = [b for x in rows for b in x['band']]
    fp = [b for x in rows for b in x['fp']]
    nb_false = [fin(b) for b in band if not b['true']]
    fp_cls = [fin(b) for b in fp]
    keys = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6')
    out['d2_band'] = dict(range=[BAND_LO, c['t']], peaks=len(band), true=sum(b['true'] for b in band), precision=frac(sum(b['true'] for b in band), len(band)),
                          false=len(nb_false), **{k: nb_false.count(k) for k in keys},
                          F3_plus_F4_share=frac(nb_false.count('F3') + nb_false.count('F4'), len(nb_false)),
                          F2_or_F6_max_share=frac(max(nb_false.count('F2'), nb_false.count('F6')), len(nb_false)))
    out['d2_false_at_t'] = dict(false=len(fp_cls), per_volume=len(fp_cls) / len(rows), **{k: fp_cls.count(k) for k in keys},
                                F3_plus_F4_share=frac(fp_cls.count('F3') + fp_cls.count('F4'), len(fp_cls)))
    # radius bins of thin recall at t for reference
    bins = (0, 0.5 * c['thin'], c['thin'], 2 * c['thin'], np.inf)
    out['recall_by_radius'] = {f'{a:.2f}-{b:.2f}': dict(n=int(((r >= a) & (r < b)).sum()), strict_graph=frac((graph & (r >= a) & (r < b)).sum(), ((r >= a) & (r < b)).sum()),
                                                          lenient=frac((lenient & (r >= a) & (r < b)).sum(), ((r >= a) & (r < b)).sum()))
                               for a, b in zip(bins[:-1], bins[1:])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ds', choices=('ixi', 'parse'))
    ap.add_argument('--split', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--heat-dir', type=Path, help='override the heat folder (smoke tests)')
    a = ap.parse_args()
    c = config(a.ds, a.split)
    if a.heat_dir:
        c['heat'] = a.heat_dir
    CTX['c'] = c
    pids = sorted(p.name[:-len('-heat.npz')] for p in c['heat'].glob('*-heat.npz'))
    if a.limit:
        pids = pids[:a.limit]
    print(f'{a.ds} {a.split}: {len(pids)} volumes, t {c["t"]} e {c["e"]}, thin < {c["thin"]} mm', flush=True)
    t0 = time.time()
    per = {}
    with Pool(a.workers) as pool:
        for pid, res in pool.imap_unordered(analyse, pids):
            per[pid] = res
            print(f'{pid} done ({time.time() - t0:.0f} s), peaks match reference: {res["peaks_match_ref"]}', flush=True)
    out = summarise(c, per)
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = f'_limit{a.limit}' if a.limit else ''
    (OUT / f'd1d2_{a.ds}_{a.split}{suffix}.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    (OUT / f'd1d2_{a.ds}_{a.split}{suffix}_rows.pkl').write_bytes(pickle.dumps(per)) if not a.limit else None
    print(json.dumps({k: out[k] for k in ('checks', 'all_peaks_match_reference', 'graph_scores', 'g0', 'd1_rules', 'at_precision', 'd2_band', 'd2_false_at_t')}, indent=1, default=float))


if __name__ == '__main__':
    main()
