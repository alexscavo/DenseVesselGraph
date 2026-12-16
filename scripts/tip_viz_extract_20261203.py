#!/usr/bin/env python3
"""Small arrays for the vessel-end figures (3 Dec 2026, CPU; validation volumes only, diagnostic, uses GT).

Inputs: fuse-and-decode graphs (Direction 1 traced-only) at the training-chosen thresholds, the fused maps and the
single-window records of scripts/tip_maps_20261203.py, and the run's validation patch rows. Output: one npz per
dataset (experiments/tip_viz_20261203/tip_viz_<name>_20261203.npz), read by scripts/tip_viz_plots_20261203.py.

Definitions (GT = the 2 mm simplified volume GT the scorer uses; degrees from its edges):
  tip            GT node of degree 1. 'border' when its voxel lies < 3 voxels from a volume face (a vessel leaving
                 the scan, not a real end): kept in the arrays, excluded from the figures.
  junction       GT node of degree >= 3.
  groups (tips)  a  found: matched one-to-one within 2 mm by a predicted node (S.node_matching, the scorer's rule);
                 b  drawn, end short: not found, and an unmatched predicted degree-1 node lies <= 1.5 mm from the tip's
                    GT edge (d1_terminal_headroom_20261203.terminal_moves, the 'short end'), > 2 mm from the tip;
                 c  undrawn but seen: not found, not b, < 20% of the GT edge's 0.5 mm samples within 1.5 mm of a
                    predicted curve, and fused centreline probability (max over 3^3 voxels) >= 0.5 at >= 80% of them;
                 o  every other tip (not found, partly drawn without a short end, or undrawn and not seen).
  profiles       along the tip's GT edge, oriented to end at the tip, at arc distance s to the tip, s = -15 ... 0 mm,
                 then s = 0 ... +5 mm straight beyond the tip along the end tangent (tip minus the edge point 1.5 mm
                 before it); 0.25 mm steps. Samples within 3 mm of the edge's other end are NaN (no junction peak).
                 Values: max over the 3^3 voxels around the rounded sample of the fused heat (flip-averaged sigmoid),
                 the fused centreline probability, and the model-input image divided by the volume's vessel level
                 (median over all GT edge samples, same 3^3 max), so 1 = a typical vessel of that volume.
  heat at nodes  max fused heat within 1 mm of the GT node (ellipsoid in voxels).
  error geometry for every non-border tip not found: the nearest predicted node (any degree), projected on the tip's
                 GT edge extended 20 mm beyond the tip along the end tangent: along = signed arc coordinate (negative =
                 inside the vessel, 0 = tip), lateral = distance to that projection. For group b also the short end.
  gallery        per group a / b / c, 12 tips drawn with numpy default_rng(seed) among the dataset's non-border tips
                 of that group (sorted by patient, node id). Crop 24 x 24 mm around the tip, maximum over a slab of
                 +-3 mm along the voxel axis least aligned with the end tangent, resampled (nearest) to 0.25 mm; GT and
                 predicted curves inside the slab, the GT tip, and the predicted end (a: matched node, b: short end,
                 c: nearest predicted node).
  patch rows     the run's validation patches (adopted patch decoding, flip-averaged, at the run's own node
                 threshold): every GT node of each patch cache (inserted anchors excluded) with its class (exit = the
                 cache 'boundary' flag, tip = degree 1 not exit, junction = degree >= 3), its distance to the nearest
                 patch face (voxels, faces at -0.5 / 63.5), whether it is matched one-to-one within 2 mm, and whether it
                 lies < 3 voxels from a volume face (patch origin from patch_index.csv).
  windows        the single-window records of tip_maps_20261203 (overlap grid, flip-averaged window heat): all tips
                 and junctions, exits subsampled to <= 60,000 (seeded).
usage: tip_viz_extract_20261203.py --entry E --run R --name N --d1 DIR --maps DIR --patients ... --node-t T --edge-t E
       --out NPZ
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from d1_terminal_headroom_20261203 import degrees, terminal_moves  # noqa: E402
from diagnose_branch_relations import match_nodes  # noqa: E402

SEED = 20261203
GROUPS = ('a', 'b', 'c', 'o')
S_IN, S_OUT, STEP = 15.0, 5.0, 0.25
SGRID = np.round(np.arange(-S_IN, S_OUT + STEP / 2, STEP), 4)
PARENT_MASK_MM, TANGENT_MM, BORDER_VOX = 3.0, 1.5, 3.0
HALF_MM, SLAB_MM, PIX_MM = 12.0, 3.0, 0.25
NPIX = int(round(2 * HALF_MM / PIX_MM)) + 1
NB = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
CTX = {}


def max3(vol, v):
    """max of vol over the 3^3 voxels around each rounded voxel position v (n, 3); NaN where the centre is outside."""
    v = np.asarray(v, float).reshape(-1, 3)
    sh = np.asarray(vol.shape)
    c = np.rint(v).astype(int)
    inside = np.all((c >= 0) & (c < sh), 1)
    idx = c[:, None, :] + NB[None]
    ok = np.all((idx >= 0) & (idx < sh), -1)
    out = np.full(idx.shape[:2], -1.0)
    out[ok] = vol[idx[ok][:, 0], idx[ok][:, 1], idx[ok][:, 2]]
    r = out.max(1)
    r[~inside] = np.nan
    return r


def ball_max(vol, v, offs):
    v = np.asarray(v, float).reshape(-1, 3)
    idx = np.rint(v).astype(int)[:, None, :] + offs[None]
    ok = np.all((idx >= 0) & (idx < np.asarray(vol.shape)), -1)
    out = np.full(idx.shape[:2], -1.0)
    out[ok] = vol[idx[ok][:, 0], idx[ok][:, 1], idx[ok][:, 2]]
    return out.max(1)


def ball(spacing, r_mm):
    r = np.ceil(r_mm / spacing).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in r], indexing='ij'), -1).reshape(-1, 3)
    return g[np.linalg.norm(g * spacing, axis=1) <= r_mm + 1e-6]


def at_arc(q, arc, x):
    """points of polyline q (cumulative arc `arc`) at arc positions x (clipped)."""
    x = np.clip(x, 0, arc[-1])
    return np.stack([np.interp(x, arc, q[:, k]) for k in range(3)], 1)


def oriented_edges(gn, ge, gdeg):
    """{tip: (polyline mm ending at the tip, cumulative arc)} for every degree-1 GT node."""
    out = {}
    for a, b, pl in ge:
        for t in (a, b):
            if gdeg[t] != 1:
                continue
            d = S.densify(np.asarray(pl, float), 0.1)
            q = d if np.linalg.norm(d[-1] - gn[t]) <= np.linalg.norm(d[0] - gn[t]) else d[::-1]
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            out[t] = (q, arc)
    return out


def tangent(q, arc):
    L = arc[-1]
    back = at_arc(q, arc, np.array([max(0.0, L - TANGENT_MM)]))[0]
    t = q[-1] - back
    n = np.linalg.norm(t)
    return t / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])


def decompose(x, q, arc, t):
    """(along, lateral) of point x w.r.t. polyline q ending at the tip, extended 20 mm along t."""
    ext_s = np.arange(0.1, 20.0001, 0.1)
    pts = np.concatenate([q, q[-1] + ext_s[:, None] * t[None]])
    coord = np.concatenate([arc - arc[-1], ext_s])
    d = np.linalg.norm(pts - x[None], axis=1)
    i = int(np.argmin(d))
    return float(coord[i]), float(d[i])


def load(patient):
    gt, _, _ = M.gt_of(patient)
    gn, ge = gt
    gn = np.asarray(gn, float).reshape(-1, 3)
    pn, pe = M.graph_d1(CTX['d1'], patient, CTX['nt'], CTX['et'], {}, traced_only=True)
    pn = np.asarray(pn, float).reshape(-1, 3)
    with np.load(CTX['maps'] / f'{patient}-maps.npz') as z:
        maps = dict(heat=z['heat_u8'], prob=z['prob_u8'], image=z['image_u8'], A=np.asarray(z['A'], float))
    return gn, ge, pn, pe, maps


def pass1(patient):
    gn, ge, pn, pe, mp_ = load(patient)
    A = mp_['A']
    Ainv = np.linalg.inv(A)
    spacing = np.linalg.norm(A, axis=0)
    shape = np.asarray(mp_['heat'].shape)
    vox = lambda x: np.asarray(x, float) @ Ainv.T  # noqa: E731
    gdeg, pdeg = degrees(len(gn), ge), degrees(len(pn), pe)
    m = S.node_matching(pn, gn)
    inv = {g: p for p, g in m.items()}
    allgt = np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in ge])
    av = vox(allgt)
    okb = np.all((av >= 2) & (av <= shape - 3), 1)
    vessel_ref = float(np.nanmedian(max3(mp_['image'], av[okb]))) / 255.0
    ptree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in pe])) if pe else None
    short = {t: (s, p) for s, p, t, _ in terminal_moves(pn, pe, gn, ge, m)}
    ntree = cKDTree(pn)
    b1 = ball(spacing, 1.0)
    vol_face = lambda v: float(np.min(np.minimum(v + 0.5, shape - 0.5 - v)))  # noqa: E731
    edges = oriented_edges(gn, ge, gdeg)
    rec = []
    for t in sorted(edges):
        q, arc = edges[t]
        L = float(arc[-1])
        tv = vox(gn[t][None])[0]
        tg = tangent(q, arc)
        border = vol_face(tv) < BORDER_VOX
        d05 = at_arc(q, arc, np.arange(0.0, L + 1e-9, 0.5)) if L > 0 else q[:1]
        cov_curve = float((ptree.query(d05)[0] <= 1.5).mean()) if ptree is not None else 0.0
        cov_prob = float((max3(mp_['prob'], vox(d05)) / 255.0 >= 0.5).mean())
        sh = short.get(t)
        if t in inv:
            g, pend = 'a', inv[t]
        elif sh is not None and np.linalg.norm(pn[sh[1]] - gn[t]) > 2.0:
            g, pend = 'b', sh[1]
        elif cov_curve < 0.2 and cov_prob >= 0.8:
            g, pend = 'c', None
        else:
            g, pend = 'o', None
        sin = SGRID[SGRID <= 0]
        sout = SGRID[SGRID > 0]
        pin = at_arc(q, arc, L + sin)
        valid_in = (L + sin >= PARENT_MASK_MM) | (sin == 0)
        valid_in &= (L + sin) >= 0
        pts = np.concatenate([pin, q[-1] + sout[:, None] * tg[None]])
        valid = np.concatenate([valid_in, np.ones(len(sout), bool)])
        v = vox(pts)
        prof = np.stack([max3(mp_['heat'], v) / 255.0, max3(mp_['prob'], v) / 255.0, max3(mp_['image'], v) / 255.0 / vessel_ref])
        prof[:, ~valid] = np.nan
        dn, pnear = ntree.query(gn[t]) if len(pn) else (np.inf, -1)
        al, la = decompose(pn[pnear], q, arc, tg) if len(pn) else (np.nan, np.nan)
        if g == 'b':
            sal, sla = decompose(pn[sh[1]], q, arc, tg)
        else:
            sal, sla = np.nan, np.nan
        rec.append(dict(patient=patient, node=int(t), group=g, border=bool(border), length=L, cov_curve=cov_curve, cov_prob=cov_prob,
                        heat_tip=float(ball_max(mp_['heat'], tv[None], b1)[0]) / 255.0, prob_tip=float(max3(mp_['prob'], tv[None])[0]) / 255.0,
                        image_tip=float(max3(mp_['image'], tv[None])[0]) / 255.0 / vessel_ref, shortfall=float(sh[0]) if sh else np.nan,
                        short_end_dist=float(np.linalg.norm(pn[sh[1]] - gn[t])) if sh else np.nan, near_dist=float(dn), near_deg=int(pdeg[pnear]) if len(pn) else -1,
                        near_along=al, near_lateral=la, short_along=sal, short_lateral=sla, pend=-1 if pend is None else int(pend), profile=prof.astype(np.float32),
                        tip_mm=gn[t], tangent=tg))
    junc = []
    for j in np.nonzero(gdeg >= 3)[0]:
        jv = vox(gn[j][None])[0]
        junc.append(dict(patient=patient, node=int(j), border=vol_face(jv) < BORDER_VOX, found=bool(j in inv),
                         heat=float(ball_max(mp_['heat'], jv[None], b1)[0]) / 255.0, prob=float(max3(mp_['prob'], jv[None])[0]) / 255.0))
    print(f'{patient}: {len(rec)} tips ({sum(r["border"] for r in rec)} border), groups '
          f'{ {g: sum(r["group"] == g and not r["border"] for r in rec) for g in GROUPS} }, {len(junc)} junctions, vessel level {vessel_ref:.3f}', flush=True)
    return patient, rec, junc, vessel_ref


def lines_in_crop(polys, c, axes, spacing, Ainv):
    """In-plane (u, v) mm of polyline points inside the slab and crop around voxel centre c, NaN-separated."""
    i, j, k = axes
    out = []
    for pl in polys:
        d = S.densify(np.asarray(pl, float), 0.2)
        v = d @ Ainv.T - c
        u = v[:, j] * spacing[j]
        w = v[:, k] * spacing[k]
        o = v[:, i] * spacing[i]
        keep = (np.abs(o) <= SLAB_MM) & (np.abs(u) <= HALF_MM + 1) & (np.abs(w) <= HALF_MM + 1)
        if not keep.any():
            continue
        seg = np.where(keep[:, None], np.stack([u, w], 1), np.nan)
        out.append(seg)
        out.append(np.full((1, 2), np.nan))
    return np.concatenate(out) if out else np.zeros((0, 2))


def pass2(args):
    patient, picks = args
    gn, ge, pn, pe, mp_ = load(patient)
    A = mp_['A']
    Ainv = np.linalg.inv(A)
    spacing = np.linalg.norm(A, axis=0)
    shape = np.asarray(mp_['heat'].shape)
    axdir = A / np.linalg.norm(A, axis=0)
    gpolys = [pl for _, _, pl in ge]
    ppolys = [pl for _, _, pl in pe]
    out = []
    for r in picks:
        tip, tg = np.asarray(r['tip_mm']), np.asarray(r['tangent'])
        i = int(np.argmin(np.abs(axdir.T @ tg)))
        j, k = [x for x in range(3) if x != i]
        tv = tip @ Ainv.T
        c = np.rint(tv).astype(int)
        hs = np.ceil(np.array([SLAB_MM, HALF_MM, HALF_MM]) / spacing[[i, j, k]]).astype(int) + 1
        lo = c.copy()
        hi = c.copy()
        for ax, h in zip((i, j, k), hs):
            lo[ax], hi[ax] = c[ax] - h, c[ax] + h + 1
        clo, chi = np.maximum(lo, 0), np.minimum(hi, shape)
        crops = []
        uu = (np.arange(NPIX) * PIX_MM - HALF_MM)
        # grid -> voxel index along j and k (nearest), relative to lo
        gj = np.rint(uu / spacing[j]).astype(int) + c[j] - lo[j]
        gk = np.rint(uu / spacing[k]).astype(int) + c[k] - lo[k]
        for name in ('image', 'heat', 'prob'):
            full = np.zeros(tuple(hi - lo), np.uint8)
            src = tuple(slice(a, b) for a, b in zip(clo, chi))
            dst = tuple(slice(a - l, b - l) for a, b, l in zip(clo, chi, lo))
            full[dst] = mp_[name][src]
            mip = full.max(axis=i)  # remaining axes in order (j, k)
            crops.append(mip[np.ix_(gj, gk)])
        crops = np.stack(crops).astype(np.float32) / 255.0
        crops[0] /= CTX['vessel_ref'][patient]
        rel = tv - c
        tip_uv = np.array([rel[j] * spacing[j], rel[k] * spacing[k]])
        if r['group'] == 'c':
            pend = int(cKDTree(pn).query(tip)[1]) if len(pn) else -1
        else:
            pend = r['pend']
        if pend >= 0:
            pv = pn[pend] @ Ainv.T - c
            pred_uv = np.array([pv[j] * spacing[j], pv[k] * spacing[k]])
            pred_oop = float(abs(pv[i]) * spacing[i])
        else:
            pred_uv, pred_oop = np.array([np.nan, np.nan]), np.nan
        out.append(dict(key=(patient, r['node']), crops=crops, tip_uv=tip_uv, pred_uv=pred_uv, pred_oop=pred_oop, axis=i,
                        gt_lines=lines_in_crop(gpolys, c, (i, j, k), spacing, Ainv), pred_lines=lines_in_crop(ppolys, c, (i, j, k), spacing, Ainv)))
    print(f'{patient}: {len(out)} gallery crops', flush=True)
    return out


def patch_rows(r):
    with np.load(r['cache']) as z:
        nodes, edges, bnd = z['nodes'], z['edges'].reshape(-1, 2).astype(int), z['boundary'].astype(bool)
        ins = z['inserted'].astype(bool) if 'inserted' in z.files else np.zeros(len(nodes), bool)
        metric = z['metric']
    deg = np.bincount(edges.reshape(-1), minlength=len(nodes))
    cls = np.where(bnd, 2, np.where(deg >= 3, 1, np.where(deg == 1, 0, 3)))  # 0 tip, 1 junction, 2 exit, 3 other
    keep = r['node_scores'] >= CTX['patch_t']
    pn = r['nodes'][keep]
    p_mm, g_mm = pn @ metric.T, nodes @ metric.T
    found = np.zeros(len(nodes), bool)
    if len(pn) and len(nodes):
        for g in match_nodes(p_mm, g_mm, 2.0).values():
            found[g] = True
    v = nodes * 64
    face = np.minimum(v + 0.5, 63.5 - v).min(1) if len(nodes) else np.zeros(0)
    sel = ~ins
    pid = r['sample_id'].split('_')[1]
    vv = v + np.asarray(CTX['starts'][r['sample_id']], float)  # volume voxel coordinates
    shape = np.asarray(CTX['shapes'][pid], float)
    vborder = np.minimum(vv + 0.5, shape - 0.5 - vv).min(1) < BORDER_VOX if len(nodes) else np.zeros(0, bool)
    return cls[sel], face[sel], found[sel], np.full(int(sel.sum()), pid), vborder[sel]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--entry', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--patients', nargs='+', required=True)
    ap.add_argument('--node-t', type=float, required=True)
    ap.add_argument('--edge-t', type=float, required=True)
    ap.add_argument('--per-group', type=int, default=12)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    CTX.update(d1=a.d1, maps=a.maps, nt=round(a.node_t, 4), et=round(a.edge_t, 4))
    patients = sorted(a.patients)
    run_dir = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030' / a.entry / a.run
    tag = 'final-v2-nms5-flipavg-edges'
    patch_t = float(json.loads((run_dir / f'{tag}.json').read_text())['thresholds']['node'])
    CTX['patch_t'] = patch_t
    ctx = mp.get_context('fork')
    with ctx.Pool(min(a.workers, len(patients))) as pool:
        done = pool.map(pass1, patients, chunksize=1)
    recs = [r for _, rr, _, _ in done for r in rr]
    juncs = [j for _, _, jj, _ in done for j in jj]
    CTX['vessel_ref'] = {p: v for p, _, _, v in done}
    # gallery: seeded draw per group among non-border tips (sorted by patient, node)
    rng = np.random.default_rng(SEED)
    picks = []
    for g in ('a', 'b', 'c'):
        pool_g = sorted([r for r in recs if r['group'] == g and not r['border']], key=lambda r: (r['patient'], r['node']))
        n = min(a.per_group, len(pool_g))
        idx = sorted(rng.choice(len(pool_g), n, replace=False).tolist()) if n else []
        picks += [pool_g[i] for i in idx]
    by_pat = {}
    for r in picks:
        by_pat.setdefault(r['patient'], []).append(r)
    with ctx.Pool(min(a.workers, max(1, len(by_pat)))) as pool:
        gal = [x for out in pool.map(pass2, sorted(by_pat.items()), chunksize=1) for x in out]
    gal_by_key = {x['key']: x for x in gal}
    # patch rows
    rows = pickle.loads((run_dir / f'{tag}-validation-rows.pkl').read_bytes())
    with (original / 'patch_index.csv').open() as f:
        CTX['starts'] = {r['sample_id']: (int(r['start_d']), int(r['start_h']), int(r['start_w'])) for r in csv.DictReader(f)}
    CTX['shapes'] = {}
    for p in patients:
        with np.load(a.maps / f'{p}-maps.npz') as z:
            CTX['shapes'][p] = tuple(int(x) for x in z['shape'])
    assert {r['sample_id'].split('_')[1] for r in rows} <= set(patients), 'patch rows hold patients outside --patients'
    with ctx.Pool(a.workers) as pool:
        pr = pool.map(patch_rows, rows, chunksize=16)
    del rows
    pcls = np.concatenate([x[0] for x in pr]).astype(np.int8)
    pface = np.concatenate([x[1] for x in pr]).astype(np.float32)
    pfound = np.concatenate([x[2] for x in pr])
    ppat = np.concatenate([x[3] for x in pr])
    pvb = np.concatenate([x[4] for x in pr])
    # single-window records
    gkey = {(r['patient'], r['node']): (GROUPS.index(r['group']), r['border']) for r in recs}
    W = {k: [] for k in ('patient', 'kind', 'node', 'face_vox', 'face_mm', 'heat', 'prob', 'detected', 'group', 'border', 'window')}
    wrng = np.random.default_rng(SEED + 1)
    for pi, p in enumerate(patients):
        with np.load(a.maps / f'{p}-windows.npz') as z:
            w = {k: z[k] for k in ('kind', 'node', 'face_vox', 'face_mm', 'heat', 'prob', 'detected', 'window')}
            gvf = z['gt_volume_face_vox']
        keep = w['kind'] != 2
        ex = np.nonzero(w['kind'] == 2)[0]
        cap = 60000 // len(patients)
        if len(ex) > cap:
            ex = wrng.choice(ex, cap, replace=False)
        keep[ex] = True
        for k in w:
            W[k].append(w[k][keep])
        nodes = w['node'][keep]
        W['patient'].append(np.full(int(keep.sum()), pi, np.int16))
        W['group'].append(np.array([gkey.get((p, int(n)), (-1, False))[0] for n in nodes], np.int8))
        W['border'].append(np.array([gvf[n] < BORDER_VOX if n >= 0 else False for n in nodes], bool))
    W = {k: np.concatenate(v) for k, v in W.items()}
    # pack
    T_ = {k: np.asarray([r[k] for r in recs]) for k in ('node', 'border', 'length', 'cov_curve', 'cov_prob', 'heat_tip', 'prob_tip', 'image_tip',
                                                        'shortfall', 'short_end_dist', 'near_dist', 'near_deg', 'near_along', 'near_lateral',
                                                        'short_along', 'short_lateral')}
    out = dict(sgrid=SGRID, patients=np.asarray(patients), node_t=a.node_t, edge_t=a.edge_t, patch_t=patch_t,
               vessel_ref=np.asarray([CTX['vessel_ref'][p] for p in patients]),
               tip_patient=np.asarray([patients.index(r['patient']) for r in recs], np.int16),
               tip_group=np.asarray([GROUPS.index(r['group']) for r in recs], np.int8),
               tip_profile=np.stack([r['profile'] for r in recs]).astype(np.float16),
               junc_patient=np.asarray([patients.index(j['patient']) for j in juncs], np.int16),
               junc_border=np.asarray([j['border'] for j in juncs]), junc_found=np.asarray([j['found'] for j in juncs]),
               junc_heat=np.asarray([j['heat'] for j in juncs], np.float32), junc_prob=np.asarray([j['prob'] for j in juncs], np.float32),
               patch_class=pcls, patch_face=pface, patch_found=pfound, patch_patient=ppat, patch_volume_border=pvb)
    out.update({f'tip_{k}': v for k, v in T_.items()})
    out.update({f'win_{k}': v for k, v in W.items()})
    gl_keys = [(r['patient'], r['node']) for r in picks]
    out.update(gal_patient=np.asarray([k[0] for k in gl_keys]), gal_node=np.asarray([k[1] for k in gl_keys]),
               gal_group=np.asarray([GROUPS.index(r['group']) for r in picks], np.int8),
               gal_shortfall=np.asarray([r['shortfall'] for r in picks]), gal_crops=np.stack([gal_by_key[k]['crops'] for k in gl_keys]).astype(np.float16),
               gal_tip_uv=np.stack([gal_by_key[k]['tip_uv'] for k in gl_keys]), gal_pred_uv=np.stack([gal_by_key[k]['pred_uv'] for k in gl_keys]),
               gal_pred_oop=np.asarray([gal_by_key[k]['pred_oop'] for k in gl_keys]), gal_axis=np.asarray([gal_by_key[k]['axis'] for k in gl_keys]))
    for nm in ('gt_lines', 'pred_lines'):
        segs = [gal_by_key[k][nm] for k in gl_keys]
        out[f'gal_{nm}'] = np.concatenate(segs).astype(np.float32) if segs else np.zeros((0, 2), np.float32)
        out[f'gal_{nm}_offsets'] = np.r_[0, np.cumsum([len(s) for s in segs])]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    nb = ~out['tip_border']
    summary = dict(name=a.name, patients=len(patients), tips=int(len(recs)), border_tips=int(out['tip_border'].sum()),
                   groups={g: int(((out['tip_group'] == i) & nb).sum()) for i, g in enumerate(GROUPS)},
                   junctions=int((~out['junc_border']).sum()), patch_nodes={c: int((pcls == i).sum()) for i, c in enumerate(('tip', 'junction', 'exit', 'other'))},
                   window_records={c: int((W['kind'] == i).sum()) for i, c in enumerate(('tip', 'junction', 'exit'))}, gallery=len(picks))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
