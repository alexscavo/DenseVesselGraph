#!/usr/bin/env python3
"""Why do vessel ends get no peak above the node threshold? (15 Dec 2026; docs/research/node_recall_step0_20261215.md,
"End mechanism"). CPU, descriptive, uses the step-0 heat dumps and D1 rows.

For every non-border terminal of the 2 mm GT (found and missed) the branch is followed from its tip inward up to
INWARD_MM and extrapolated outward along the end tangent up to OUTWARD_MM (0.5 mm samples). s = arc position from the
tip, positive inward, negative beyond the annotated tip. Per terminal:
- peaks (score >= 0.02) within max(1.5 mm, r) of the samples: the best one's s and score, and the nearest peak >= t
  (where the model puts its end node, if anywhere on this branch);
- heat (flip-averaged node heat) and centreline map along s;
- image contrast along s, independent of model and labels: intensity at the sample minus the median intensity on a
  shell at r + 1.5 mm around it; normalised by the median contrast of the same branch at s in [3, 8] mm
  ("visibility" = 1 where the tip looks like the vessel 3-8 mm inward, ~0 where it has faded into background).
Mechanisms (each missed terminal WITHOUT a peak >= t within max(2 mm, r), i.e. D1 causes C1-C3, first that applies;
terminals with such a peak that were shared (C0) or pruned (C4) are counted apart):
  early_stop     a peak >= t on the branch 2-8 mm inward of the tip (the model ends the vessel earlier)
  beyond         a peak >= t 2-5 mm past the annotated tip (the model ends the vessel later)
  low_at_tip     best peak within max(2 mm, r) of the tip scores in [t/2, t)
  weak_at_tip    best peak there scores in [0.02, t/2)
  smeared        no peak >= 0.02 within 2 mm, heat >= 0.02 along the last 2 mm
  nothing        none of the above
Ranking: score distribution of strict-true terminal peaks vs strict-true junction peaks vs false peaks (AUCs).
usage: end_mechanism_20261215.py <ixi|parse> --split <val|train16|gate> [--workers 8] [--limit N]
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_recall_step0_20261215 as N  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

OUT = ROOT / 'experiments/node_recall_step0_20261215'
STEP, INWARD_MM, OUTWARD_MM = 0.5, 8.0, 5.0
SHELL = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)], float)
SHELL /= np.linalg.norm(SHELL, axis=1, keepdims=True)
CTX = {}


def resample(pl, step):
    seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
    cum = np.r_[0., np.cumsum(seg)]
    s = np.arange(0., cum[-1] + 1e-9, step)
    return np.stack([np.interp(s, cum, pl[:, k]) for k in range(3)], 1), s


def at(vol, A_inv, pts):
    v = np.rint(pts @ A_inv.T).astype(int)
    ok = np.all((v >= 0) & (v < np.asarray(vol.shape)), axis=1)
    out = np.full(len(pts), np.nan)
    out[ok] = vol[v[ok, 0], v[ok, 1], v[ok, 2]]
    return out


def one(pid):
    c, rows = CTX['c'], CTX['rows'][pid]
    t = c['t']
    M.CTX['source_root'] = c['src']
    gnodes, gedges = M.gt_of(pid)[0]
    gnodes = np.asarray(gnodes, float).reshape(-1, 3)
    q, r, _ = N.gt_raw(c, pid)
    qt = cKDTree(q)
    cls, cause, lenient = np.asarray(rows['nodes']['cls']), np.asarray(rows['nodes']['cause'], dtype=object), np.asarray(rows['nodes']['lenient'], bool)
    with np.load(c['heat'] / f'{pid}-heat.npz') as z:
        heat, peaks, ps, A = z['heat_u8'], z['peaks_mm'].astype(float), z['peak_scores'].astype(float), z['A']
    with np.load(c['heat'] / f'{pid}-centreline.npz') as z:
        cmap = z['prob_u8']
    A_inv = np.linalg.inv(A)
    import predict_volume_grid_20261112 as P
    img = P.normalise(nib.load(str(c['src'] / 'raw' / f'{pid}.nii.gz')), c['norm']).astype(np.float32)
    ptree = cKDTree(peaks) if len(peaks) else None
    inc = [[] for _ in gnodes]
    for k, (a, b, pl) in enumerate(gedges):
        inc[a].append((k, 0))
        inc[b].append((k, 1))
    # strict detection matching at t, for the ranking readout
    on = ps >= t
    det = S.node_matching(peaks[on], gnodes)
    idx_on = np.flatnonzero(on)
    true_cls = {int(idx_on[p]): str(cls[g]) for p, g in det.items()}
    rank = dict(terminal=[], junction=[], false=[])
    for j in idx_on:
        k = true_cls.get(int(j))
        if k in ('terminal', 'junction'):
            rank[k].append(float(ps[j]))
        elif k is None:
            rank['false'].append(float(ps[j]))
    out = []
    for g in np.flatnonzero(cls == 'terminal'):
        if len(inc[g]) != 1:
            continue
        k, end = inc[g][0]
        pl = np.asarray(gedges[k][2], float)
        if end == 1:
            pl = pl[::-1]
        pts, s = resample(pl, STEP)  # from the tip inward
        keep = s <= INWARD_MM
        pts, s = pts[keep], s[keep]
        if len(pts) < 3:
            continue
        tan = pts[0] - pts[min(len(pts) - 1, int(1.5 / STEP))]
        tan /= max(np.linalg.norm(tan), 1e-9)
        ext_s = np.arange(STEP, OUTWARD_MM + 1e-9, STEP)
        ext = pts[0] + ext_s[:, None] * tan
        allp = np.concatenate([ext[::-1], pts])
        alls = np.r_[-ext_s[::-1], s]
        rr = r[qt.query(allp)[1]]
        rr[alls < 0] = rr[alls >= 0][0]
        # image contrast: intensity minus median of a shell at r + 1.5 mm
        I = at(img, A_inv, allp)
        bg = np.median(np.stack([at(img, A_inv, allp + (rr[:, None] + 1.5) * d) for d in SHELL], 1), axis=1)
        con = I - bg
        ref = np.nanmedian(con[(alls >= 3.0) & (alls <= 8.0)]) if np.any((alls >= 3.0) & (alls <= 8.0)) else np.nan
        vis = con / ref if np.isfinite(ref) and ref > 0 else np.full(len(con), np.nan)
        hv = at(heat, A_inv, allp) / 255.
        mv = at(cmap, A_inv, allp) / 255.
        # peaks on the branch (+ extension)
        best_s = best_sc = near_t_s = None
        if ptree is not None:
            js = sorted(set(j for lst in ptree.query_ball_point(allp, np.maximum(1.5, rr)) for j in lst))
            if js:
                js = np.asarray(js)
                d, i = cKDTree(allp).query(peaks[js])
                sj = alls[i]
                tipwin = np.abs(sj) <= max(2.0, rr[np.argmin(np.abs(alls))])
                if tipwin.any():
                    jb = js[tipwin][np.argmax(ps[js[tipwin]])]
                    best_s, best_sc = float(alls[cKDTree(allp).query(peaks[jb])[1]]), float(ps[jb])
                hi = ps[js] >= t
                if hi.any():
                    jj = np.argmin(np.abs(sj[hi]))
                    near_t_s = float(sj[hi][jj])
        tip = np.abs(alls) <= 1.0
        out.append(dict(
            found=bool(cause[g] == ''), lenient=bool(lenient[g]), cause=str(cause[g]), r_tip=float(rr[np.argmin(np.abs(alls))]),
            best_s=best_s, best_score=best_sc, near_t_s=near_t_s,
            vis_tip=float(np.nanmean(vis[tip])) if np.isfinite(vis[tip]).any() else None,
            vis_beyond=float(np.nanmean(vis[(alls <= -1.0) & (alls >= -3.0)])) if np.isfinite(vis[(alls <= -1.0) & (alls >= -3.0)]).any() else None,
            heat_tip=float(np.nanmax(hv[tip])), map_tip=float(np.nanmax(mv[tip])),
            prof_s=alls.tolist(), prof_vis=np.round(vis, 3).tolist(), prof_heat=np.round(hv, 3).tolist(), prof_map=np.round(mv, 3).tolist()))
    return pid, dict(terms=out, rank=rank)


def mechanism(x, t):
    if x['found']:
        return 'found'
    if x['lenient']:  # a peak >= t is there: shared with another GT node (C0) or no kept edge (C4); not this question
        return 'peak_ok_but_' + ('shared' if x['cause'] == 'C0' else 'pruned')
    if x['near_t_s'] is not None and 2.0 <= x['near_t_s'] <= 8.0:
        return 'early_stop'
    if x['near_t_s'] is not None and -5.0 <= x['near_t_s'] <= -2.0:
        return 'beyond'
    if x['best_score'] is not None and x['best_score'] >= t / 2:
        return 'low_at_tip'
    if x['best_score'] is not None:
        return 'weak_at_tip'
    if x['heat_tip'] >= 0.02:
        return 'smeared'
    return 'nothing'


def auc(pos, neg):
    if not pos or not neg:
        return None
    a, b = np.asarray(pos), np.asarray(neg)
    allv = np.r_[a, b]
    ranks = allv.argsort().argsort() + 1.0
    return float((ranks[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def summarise(per, t):
    T = [x for v in per.values() for x in v['terms']]
    for x in T:
        x['mech'] = mechanism(x, t)
    out = dict(terminals=len(T), found=sum(x['found'] for x in T))
    mech = Counter(x['mech'] for x in T if not x['found'])
    nm = sum(mech.values())
    out['missed_mechanism'] = {k: dict(n=v, share=v / nm) for k, v in mech.most_common()}
    q = lambda vals: [float(v) for v in np.nanpercentile(vals, [25, 50, 75])] if len(vals) else None  # noqa: E731
    grp = {}
    for name in ['found'] + list(mech):
        xs = [x for x in T if x['mech'] == name]
        grp[name] = dict(n=len(xs), vis_tip=q([x['vis_tip'] for x in xs if x['vis_tip'] is not None]),
                         vis_beyond=q([x['vis_beyond'] for x in xs if x['vis_beyond'] is not None]),
                         map_tip=q([x['map_tip'] for x in xs]), heat_tip=q([x['heat_tip'] for x in xs]), r_tip=q([x['r_tip'] for x in xs]),
                         best_score=q([x['best_score'] for x in xs if x['best_score'] is not None]),
                         near_t_s=q([x['near_t_s'] for x in xs if x['near_t_s'] is not None]))
    out['by_mechanism'] = grp
    # visibility classes (model- and label-independent): is the annotated tip still visible?
    vc = {}
    for lo, hi, name in ((-np.inf, 0.25, 'faded (<0.25)'), (0.25, 0.5, 'faint (0.25-0.5)'), (0.5, np.inf, 'visible (>=0.5)')):
        xs = [x for x in T if x['vis_tip'] is not None and lo <= x['vis_tip'] < hi]
        vc[name] = dict(n=len(xs), found=float(np.mean([x['found'] for x in xs])) if xs else None,
                        mechanisms=dict(Counter(x['mech'] for x in xs if not x['found'])))
    out['by_tip_visibility'] = vc
    # mean profiles, found vs missed
    prof = {}
    for name, sel in (('found', lambda x: x['found']), ('missed', lambda x: not x['found'])):
        xs = [x for x in T if sel(x)]
        grid = np.round(np.arange(-OUTWARD_MM, INWARD_MM + 1e-9, STEP), 2)
        acc = {k: [[] for _ in grid] for k in ('vis', 'heat', 'map')}
        for x in xs:
            for s, v, h, m in zip(x['prof_s'], x['prof_vis'], x['prof_heat'], x['prof_map']):
                i = int(round((s + OUTWARD_MM) / STEP))
                if 0 <= i < len(grid):
                    for k, val in (('vis', v), ('heat', h), ('map', m)):
                        if val is not None and np.isfinite(val):
                            acc[k][i].append(val)
        prof[name] = dict(s=grid.tolist(), **{k: [float(np.median(a)) if a else None for a in acc[k]] for k in acc})
    out['profiles'] = prof
    R = {k: [v for p in per.values() for v in p['rank'][k]] for k in ('terminal', 'junction', 'false')}
    out['ranking'] = dict(n={k: len(v) for k, v in R.items()}, score_quartiles={k: q(v) for k, v in R.items()},
                          auc_terminal_vs_false=auc(R['terminal'], R['false']), auc_junction_vs_false=auc(R['junction'], R['false']),
                          note='peaks >= t only (strict-true terminal / junction vs strict-false)')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ds', choices=('ixi', 'parse'))
    ap.add_argument('--split', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    c = N.config(a.ds, a.split)
    CTX['c'] = c
    CTX['rows'] = {p: v['nodes'] and v for p, v in pickle.loads((OUT / f'd1d2_{a.ds}_{a.split}_rows.pkl').read_bytes()).items()}
    pids = sorted(CTX['rows'])[:a.limit or None]
    per = {}
    with Pool(a.workers) as pool:
        for pid, res in pool.imap_unordered(one, pids):
            per[pid] = res
            print(pid, len(res['terms']), 'terminals', flush=True)
    s = summarise(per, c['t'])
    s['config'] = dict(ds=a.ds, split=a.split, t=c['t'])
    name = f'end_mechanism_{a.ds}_{a.split}{"_limit" if a.limit else ""}'
    (OUT / f'{name}.json').write_text(json.dumps(s, indent=1, default=float) + '\n')
    print(json.dumps({k: v for k, v in s.items() if k != 'profiles'}, indent=1, default=float))


if __name__ == '__main__':
    main()
