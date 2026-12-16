#!/usr/bin/env python3
"""Diagnostic only (3 Dec 2026, CPU): mechanical extension of degree-1 predicted ends along the averaged centreline
map (Q4), plus centreline-map coverage of undrawn (<20%) GT terminal branches (Q2).

1. Mechanical extension (analysis baseline, not a proposed method):
   On fuse-and-decode (Direction 1 traced-only) at its training-chosen node/edge thresholds:
   Each degree-1 predicted node p is marched outward from its incident edge's end tangent in 0.5 mm steps along the
   averaged centreline probability map (prob >= tau), moving at each step to the probability-weighted centroid of a
   perpendicular disk (radius 1.25 mm, turn < 60 deg), stopping when no disk point reaches tau, when the step comes
   within 1.0 mm of an already-drawn edge interior or 1.5 mm of another predicted node, or at arc cap L_max mm.
   Grid (tau x L_max) is evaluated on the 24 training volumes; the best (tau, L_max) by pooled training edge F1 is
   scored once on validation (paired bootstrap 95% CIs vs unchanged fuse-and-decode), alongside the full diagnostic
   curve on validation showing both gains (short ends newly matched <= 2 mm) and overshoot losses (previously matched
   terminals pushed > 2 mm past the GT tip).

2. Undrawn (<20%) GT terminal branches vs averaged centreline map (validation, diagnostic):
   For every GT terminal edge, measures both predicted-curve coverage (<= 1.5 mm) and averaged-map coverage
   (3x3 max of prob >= 0.5 and >= 0.3 along 0.5 mm samples), split by whether the parent GT node is already matched.
   Separates 'tendril in prob, only tip peak missing' from 'vessel unseen by Stage-1 centreline map'.

Includes --self-check on a synthetic volume + graph before running on real data.
usage: d1_mech_extend_20261203.py --entry PARSE-simp2 --train DIR --val DIR --train-patients ... --val-patients ...
       --node-t 0.20 --edge-t 0.70 --out JSON [--self-check]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from d1_terminal_headroom_20261203 import degrees  # noqa: E402

TAUS = (0.3, 0.4, 0.5, 0.6)
CAPS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, 16.0)
STEP_MM = 0.5
DISK_R_MM = 1.25
DISK_N = 5
COS_MAX_TURN = 0.5  # < 60 deg per 0.5 mm step
NB3 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
CTX = {}


def vox(mm, Ainv):
    return np.asarray(mm, float) @ Ainv.T


def sample_trilinear(vol, pts_v):
    """Trilinear interpolation of uint8/float 3D array `vol` at continuous voxel coords `pts_v` (..., 3); outside = 0."""
    sh = np.asarray(vol.shape, int)
    p = np.asarray(pts_v, float)
    flat = p.reshape(-1, 3)
    ok = np.all((flat >= 0) & (flat <= sh - 1), axis=1)
    out = np.zeros(len(flat), float)
    if not ok.any():
        return out.reshape(p.shape[:-1])
    q = flat[ok]
    b0 = np.minimum(np.floor(q).astype(int), sh - 1)
    b1 = np.minimum(b0 + 1, sh - 1)
    f = q - b0
    val = np.zeros(len(q), float)
    for dx in (0, 1):
        wx = f[:, 0] if dx else (1.0 - f[:, 0])
        ix = b1[:, 0] if dx else b0[:, 0]
        for dy in (0, 1):
            wy = wx * (f[:, 1] if dy else (1.0 - f[:, 1]))
            iy = b1[:, 1] if dy else b0[:, 1]
            for dz in (0, 1):
                wz = wy * (f[:, 2] if dz else (1.0 - f[:, 2]))
                iz = b1[:, 2] if dz else b0[:, 2]
                val += wz * vol[ix, iy, iz]
    out[ok] = val
    return out.reshape(p.shape[:-1])


def sample_max3(vol_u8, pts_v):
    idx = np.rint(pts_v).astype(int)[:, None, :] + NB3[None]
    ok = np.all((idx >= 0) & (idx < np.asarray(vol_u8.shape)), axis=-1)
    out = np.zeros(idx.shape[:2], float)
    out[ok] = vol_u8[idx[ok][:, 0], idx[ok][:, 1], idx[ok][:, 2]]
    return out.max(1) / 255.0


def ortho_frame(t):
    """Given unit tangents t (N, 3), return orthonormal u, w (N, 3)."""
    helper = np.zeros_like(t)
    helper[np.arange(len(t)), np.argmin(np.abs(t), axis=1)] = 1.0
    u = np.cross(t, helper)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
    w = np.cross(t, u)
    return u, w


def trace_extensions(pn, pe, prob_u8, Ainv, tau, max_mm=16.0):
    """For each degree-1 node p, trace outward along prob >= tau up to max_mm.
    Returns dict: node_idx -> (pts_mm (K,3) starting at pn[p], cum_arc_mm (K,))."""
    pdeg = degrees(len(pn), pe)
    terms = np.nonzero(pdeg == 1)[0]
    if not len(terms) or not len(pe):
        return {}
    # Build incident edge map and guard trees (other nodes + drawn curve interiors)
    inc = {}
    guard_chunks = []
    for ei, (a, b, pl) in enumerate(pe):
        d = S.densify(np.asarray(pl, float), 0.5)
        if pdeg[a] == 1 and a not in inc:
            inc[a] = (ei, d[::-1])  # oriented ending at pn[a]
        if pdeg[b] == 1 and b not in inc:
            inc[b] = (ei, d)        # oriented ending at pn[b]
        guard_chunks.append((ei, d))

    # All sampled curve points with their edge index, to forbid walking back onto any drawn curve
    all_pts = np.concatenate([d for _, d in guard_chunks], axis=0)
    all_ei = np.concatenate([np.full(len(d), ei, int) for ei, d in guard_chunks])
    # Also mark the last 2.0 mm of each terminal's own edge so it isn't blocked at step 1, while earlier points ARE blocked
    own_tail_ok = np.zeros(len(all_pts), int) - 1
    offset = 0
    for ei, d in guard_chunks:
        n = len(d)
        if n >= 2:
            arc_end = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(d[::-1], axis=0), axis=1))][::-1]
            arc_beg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]
            a, b, _ = pe[ei]
            if pdeg[b] == 1:
                own_tail_ok[offset:offset + n][arc_end <= 2.0] = b
            if pdeg[a] == 1:
                own_tail_ok[offset:offset + n][arc_beg <= 2.0] = a
        offset += n
    curve_tree = cKDTree(all_pts)
    node_tree = cKDTree(pn)

    # Disk offsets in (u, w)
    g = np.linspace(-DISK_R_MM, DISK_R_MM, DISK_N)
    uu, ww = np.meshgrid(g, g, indexing='ij')
    keep_disk = (uu ** 2 + ww ** 2) <= DISK_R_MM ** 2 + 1e-6
    du, dw = uu[keep_disk], ww[keep_disk]  # (M,)

    valid_terms = [p for p in terms if p in inc]
    N = len(valid_terms)
    pos = np.array([pn[p] for p in valid_terms], float)
    tang = np.zeros((N, 3), float)
    for k, p in enumerate(valid_terms):
        _, d = inc[p]
        back = d[max(0, len(d) - 5)] if len(d) > 1 else d[0]
        v = d[-1] - back
        nrm = np.linalg.norm(v)
        tang[k] = v / nrm if nrm > 1e-6 else np.array([1.0, 0.0, 0.0])

    trajs = [[pos[k].copy()] for k in range(N)]
    arcs = [[0.0] for _ in range(N)]
    alive = np.ones(N, bool)
    n_steps = int(np.ceil(max_mm / STEP_MM)) + 4

    for _ in range(n_steps):
        idx = np.nonzero(alive)[0]
        if not len(idx):
            break
        cur = pos[idx]
        t = tang[idx]
        u, w = ortho_frame(t)
        centres = cur + STEP_MM * t  # (A, 3)
        disk_mm = centres[:, None, :] + du[None, :, None] * u[:, None, :] + dw[None, :, None] * w[:, None, :]  # (A, M, 3)
        pr = sample_trilinear(prob_u8, vox(disk_mm, Ainv)) / 255.0  # (A, M)
        hit = pr >= tau
        has = hit.any(axis=1)
        wsum = np.where(hit, pr, 0.0).sum(axis=1, keepdims=True)
        nxt = np.where(wsum > 0, (np.where(hit, pr, 0.0)[:, :, None] * disk_mm).sum(axis=1) / np.maximum(wsum, 1e-8), centres)

        for loc, k in enumerate(idx):
            if not has[loc]:
                alive[k] = False
                continue
            cand = nxt[loc]
            step_vec = cand - pos[k]
            step_len = float(np.linalg.norm(step_vec))
            if step_len < 1e-4 or float(np.dot(step_vec / step_len, tang[k])) < COS_MAX_TURN:
                alive[k] = False
                continue
            p_node = valid_terms[k]
            # Stop if colliding with another predicted node (<= 1.5 mm)
            near_nodes = node_tree.query_ball_point(cand, 1.5)
            if any(j != p_node for j in near_nodes):
                alive[k] = False
                continue
            # Stop if colliding with any drawn curve (<= 1.0 mm), except the last 2 mm of p_node's own tail
            near_c = curve_tree.query_ball_point(cand, 1.0)
            if any(own_tail_ok[c_idx] != p_node for c_idx in near_c):
                alive[k] = False
                continue
            new_arc = arcs[k][-1] + step_len
            trajs[k].append(cand)
            arcs[k].append(new_arc)
            pos[k] = cand
            new_t = 0.5 * tang[k] + 0.5 * (step_vec / step_len)
            tang[k] = new_t / max(np.linalg.norm(new_t), 1e-8)
            if new_arc >= max_mm:
                alive[k] = False

    return {valid_terms[k]: (np.asarray(trajs[k], float), np.asarray(arcs[k], float)) for k in range(N)}


def apply_cap(pn, pe, ext, cap_mm):
    """Move each extended degree-1 node along its traced trajectory up to `cap_mm` and append the tail to its edge."""
    if cap_mm <= 0 or not ext:
        return pn, pe
    pn2 = pn.copy()
    tails = {}
    for p, (pts, arc) in ext.items():
        if len(pts) < 2:
            continue
        if arc[-1] <= cap_mm:
            tail = pts
        else:
            j = int(np.searchsorted(arc, cap_mm, side='right')) - 1
            j = max(0, min(j, len(pts) - 2))
            frac = (cap_mm - arc[j]) / max(arc[j + 1] - arc[j], 1e-8)
            tip = pts[j] + np.clip(frac, 0.0, 1.0) * (pts[j + 1] - pts[j])
            tail = np.vstack([pts[:j + 1], tip[None]])
        pn2[p] = tail[-1]
        tails[p] = tail
    pe2 = []
    pdeg = degrees(len(pn), pe)
    seen = set()
    for a, b, pl in pe:
        pl2 = np.asarray(pl, float)
        if a in tails and pdeg[a] == 1 and a not in seen:
            pl2 = np.vstack([tails[a][::-1], pl2[1:]])
            seen.add(a)
        if b in tails and pdeg[b] == 1 and b not in seen:
            pl2 = np.vstack([pl2[:-1], tails[b]])
            seen.add(b)
        pe2.append((a, b, pl2))
    return pn2, pe2


def terminal_accounting(pn0, pn1, pe, gn, ge):
    """Compare matched terminals before (pn0) and after (pn1) moving degree-1 nodes:
    newly_matched_terminals, lost_matched_terminals (overshoot), net_terminal_tp."""
    gdeg = degrees(len(gn), ge)
    pdeg = degrees(len(pn0), pe)
    m0 = S.node_matching(pn0, gn)
    m1 = S.node_matching(pn1, gn)
    gt_t0 = {g for g in m0.values() if gdeg[g] == 1}
    gt_t1 = {g for g in m1.values() if gdeg[g] == 1}
    gt_j0 = {g for g in m0.values() if gdeg[g] >= 3}
    gt_j1 = {g for g in m1.values() if gdeg[g] >= 3}
    # Also track per-predicted-terminal fate (did an already-matched degree-1 pred node lose its match by overshooting, or was it a broken junction?)
    pred_lost = sum(1 for p in range(len(pn0)) if pdeg[p] == 1 and p in m0 and gdeg[m0[p]] == 1 and p not in m1)
    pred_junc_dragged = sum(1 for p in range(len(pn0)) if pdeg[p] == 1 and p in m0 and gdeg[m0[p]] >= 3 and p not in m1)
    pred_gained = sum(1 for p in range(len(pn0)) if pdeg[p] == 1 and p not in m0 and p in m1 and gdeg[m1[p]] == 1)
    moved_dist = [float(np.linalg.norm(pn1[p] - pn0[p])) for p in range(len(pn0)) if pdeg[p] == 1]
    return dict(gt_term_gained=len(gt_t1 - gt_t0), gt_term_lost=len(gt_t0 - gt_t1),
                gt_junc_gained=len(gt_j1 - gt_j0), gt_junc_lost=len(gt_j0 - gt_j1),
                pred_term_gained=pred_gained, pred_term_overshot=pred_lost, pred_junc_dragged=pred_junc_dragged,
                mean_shift_mm=float(np.mean(moved_dist)) if moved_dist else 0.0,
                moved_gt_0p5mm=int(sum(x > 0.5 for x in moved_dist)))


def twig_map_coverage(pn, pe, gn, ge, prob_u8, Ainv):
    """Q2 diagnostic: classify every GT terminal edge by curve coverage and centreline-map coverage."""
    gdeg = degrees(len(gn), ge)
    m = S.node_matching(pn, gn)
    inv = {g: p for p, g in m.items()}
    pool = Counter(tuple(sorted((m[x], m[y]))) for x, y, _ in pe if x in m and y in m and x != y)
    ptree = cKDTree(np.concatenate([S.densify(np.asarray(pl, float), 0.5) for _, _, pl in pe])) if pe else None
    counts = Counter()
    undrawn_lengths = []
    tendril_lengths = []
    for x, y, pl in ge:
        if min(gdeg[x], gdeg[y]) != 1:
            continue
        tip = x if gdeg[x] == 1 else y
        parent = y if tip == x else x
        d = S.densify(np.asarray(pl, float), 0.5)
        cov_curve = float((ptree.query(d)[0] <= 1.5).mean()) if ptree is not None else 0.0
        pr = sample_max3(prob_u8, vox(d, Ainv))
        cov_p05 = float((pr >= 0.5).mean())
        cov_p03 = float((pr >= 0.3).mean())
        key = tuple(sorted((x, y)))
        if pool[key] > 0:
            pool[key] -= 1
            counts['found'] += 1
            continue
        counts['missed_total'] += 1
        cb = 'curve>=80%' if cov_curve >= 0.8 else 'curve_20_80%' if cov_curve >= 0.2 else 'curve<20%'
        pb05 = 'prob05>=80%' if cov_p05 >= 0.8 else 'prob05_20_80%' if cov_p05 >= 0.2 else 'prob05<20%'
        pb03 = 'prob03>=80%' if cov_p03 >= 0.8 else 'prob03_20_80%' if cov_p03 >= 0.2 else 'prob03<20%'
        par = 'parent_matched' if parent in inv else 'parent_missed'
        counts[f'missed|{cb}'] += 1
        counts[f'missed|{cb}|{pb05}'] += 1
        counts[f'missed|{cb}|{pb03}'] += 1
        counts[f'missed|{cb}|{par}|{pb05}'] += 1
        if cov_curve < 0.2:
            arc = float(np.linalg.norm(np.diff(d, axis=0), axis=1).sum())
            undrawn_lengths.append(arc)
            if cov_p05 >= 0.8 and parent in inv:
                tendril_lengths.append(arc)
    return dict(counts=dict(counts), undrawn_arc_mm=undrawn_lengths, tendril_arc_mm=tendril_lengths)


def work_one(args):
    split, patient = args
    d1_dir = CTX['train_dir'] if split == 'train' else CTX['val_dir']
    gt, _, A = M.gt_of(patient)
    gn, ge = gt
    gn = np.asarray(gn, float).reshape(-1, 3)
    Ainv = np.linalg.inv(A)
    pn, pe = M.graph_d1(d1_dir, patient, CTX['nt'], CTX['et'], {}, traced_only=True)
    pn = np.asarray(pn, float).reshape(-1, 3)
    with np.load(d1_dir / f'{patient}-centreline.npz') as z:
        prob_u8 = z['prob_u8']
    grid = {}
    acc = {}
    max_cap = max(CAPS)
    base_score = {k: int(v) for k, v in S.score((pn, pe), gt).items()}
    for tau in TAUS:
        ext = trace_extensions(pn, pe, prob_u8, Ainv, tau=tau, max_mm=max_cap)
        for cap in CAPS:
            key = f'tau={tau:g}|cap={cap:g}'
            if cap == 0.0:
                grid[key] = base_score
                if split == 'val':
                    acc[key] = dict(gt_term_gained=0, gt_term_lost=0, gt_junc_gained=0, gt_junc_lost=0,
                                    pred_term_gained=0, pred_term_overshot=0, pred_junc_dragged=0,
                                    mean_shift_mm=0.0, moved_gt_0p5mm=0)
            else:
                pn2, pe2 = apply_cap(pn, pe, ext, cap)
                grid[key] = {k: int(v) for k, v in S.score((pn2, pe2), gt).items()}
                if split == 'val':
                    acc[key] = terminal_accounting(pn, pn2, pe, gn, ge)
    q2 = twig_map_coverage(pn, pe, gn, ge, prob_u8, Ainv) if split == 'val' else None
    print(f'{split} {patient}: base edge_tp={base_score["edge_tp"]} -> tau=0.5,cap=4 edge_tp={grid["tau=0.5|cap=4"]["edge_tp"]}', flush=True)
    return split, patient, dict(base=base_score, grid=grid, acc=acc, q2=q2)


def self_check():
    """Unit test on a synthetic straight tube along +z with a predicted terminal 3 mm (6 voxels) short of the GT tip,
    and a second branch already at its GT tip whose map continues 5 mm further (testing overshoot accounting)."""
    vol = np.zeros((30, 30, 60), dtype=np.uint8)
    # Branch 1: z = 10..40 (5..20 mm at 0.5 mm/vox), pred stops at z = 34 (17 mm), GT tip at z = 40 (20 mm) -> 3 mm short
    vol[9:12, 10, 10:41] = 230
    vol[10, 9:12, 10:41] = 230
    vol[10, 10, 10:41] = 250
    # Branch 2: z = 10..46 (5..23 mm), GT tip at z = 34 (17 mm), pred ALREADY at z = 34 (17 mm), prob continues to 23 mm!
    vol[20, 10, 10:47] = 250
    A = np.diag([0.5, 0.5, 0.5])
    Ainv = np.linalg.inv(A)
    # Junction at (7.5, 5.0, 5.0) connecting both branches so degrees at roots are >= 2 and only distal ends have degree 1
    gn = np.array([[7.5, 5.0, 5.0], [5.0, 5.0, 20.0], [10.0, 5.0, 17.0]])
    ge = [(0, 1, np.array([[7.5, 5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 5.0, 20.0]])),
          (0, 2, np.array([[7.5, 5.0, 5.0], [10.0, 5.0, 5.0], [10.0, 5.0, 17.0]]))]
    pn = np.array([[7.5, 5.0, 5.0], [5.0, 5.0, 17.0], [10.0, 5.0, 17.0]])
    pe = [(0, 1, np.array([[7.5, 5.0, 5.0], [5.0, 5.0, 5.0], [5.0, 5.0, 17.0]])),
          (0, 2, np.array([[7.5, 5.0, 5.0], [10.0, 5.0, 5.0], [10.0, 5.0, 17.0]]))]
    ext = trace_extensions(pn, pe, vol, Ainv, tau=0.5, max_mm=8.0)
    assert set(ext.keys()) == {1, 2}, f'expected degree-1 nodes {{1, 2}}, got {set(ext.keys())}'
    pn4, pe4 = apply_cap(pn, pe, ext, 4.0)
    # Branch 1 tip should advance ~3 mm to z ~ 20.0 (matching gn[1]); Branch 2 tip advances 4 mm to z ~ 21.0 (overshooting gn[2]!)
    assert np.linalg.norm(pn4[1] - gn[1]) < 0.6, f'branch 1 failed to reach tip: {pn4[1]} vs {gn[1]}'
    assert np.linalg.norm(pn4[2] - gn[2]) > 3.5, f'branch 2 expected overshoot: {pn4[2]} vs {gn[2]}'
    ac = terminal_accounting(pn, pn4, pe, gn, ge)
    assert ac['pred_term_gained'] == 1 and ac['pred_term_overshot'] == 1, f'bad accounting: {ac}'
    print('SELF-CHECK PASSED:', ac, flush=True)


def paired_delta(val_records, val_patients, key, B=2000, seed=261202):
    pts = sorted(val_patients)
    n = len(pts)
    ext_rows = [val_records[p]['grid'][key] for p in pts]
    base_rows = [val_records[p]['base'] for p in pts]
    keys = ('node_precision', 'node_recall', 'node_f1', 'edge_precision', 'edge_recall', 'edge_f1',
            'centreline_precision', 'centreline_recall')
    ext_full = S.pooled(ext_rows)
    base_full = S.pooled(base_rows)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(n, size=n)
        fe = S.pooled([ext_rows[i] for i in idx])
        fb = S.pooled([base_rows[i] for i in idx])
        for k in keys:
            boot[k].append(fe[k] - fb[k])
    higher = {k: sum(S.pooled([ext_rows[i]])[k] > S.pooled([base_rows[i]])[k] for i in range(n)) for k in keys}
    return {k: dict(point=float(ext_full[k] - base_full[k]),
                    ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))],
                    higher=int(higher[k])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-check', action='store_true')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--train', type=Path)
    ap.add_argument('--val', type=Path)
    ap.add_argument('--train-patients', nargs='+')
    ap.add_argument('--val-patients', nargs='+')
    ap.add_argument('--node-t', type=float, required=False, default=0.2)
    ap.add_argument('--edge-t', type=float, required=False, default=0.7)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    self_check()
    if a.self_check:
        return
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    src = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    M.CTX.update(source_root=src)
    CTX.update(train_dir=a.train, val_dir=a.val, nt=round(a.node_t, 4), et=round(a.edge_t, 4))
    tasks = [('train', p) for p in sorted(a.train_patients)] + [('val', p) for p in sorted(a.val_patients)]
    nproc = min(len(tasks), int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    with mp.get_context('fork').Pool(nproc) as pool:
        done = pool.map(work_one, tasks, chunksize=1)
    tr = {p: r for sp, p, r in done if sp == 'train'}
    va = {p: r for sp, p, r in done if sp == 'val'}
    tr_pats, va_pats = sorted(tr), sorted(va)

    keys = [f'tau={tau:g}|cap={cap:g}' for tau in TAUS for cap in CAPS]
    train_pooled = {}
    for k in keys:
        pl = S.pooled([tr[p]['grid'][k] for p in tr_pats])
        train_pooled[k] = dict(edge_f1=pl['edge_f1'], node_f1=pl['node_f1'],
                               edge_precision=pl['edge_precision'], edge_recall=pl['edge_recall'])
    best_key = max(keys, key=lambda k: (train_pooled[k]['edge_f1'], train_pooled[k]['node_f1']))

    val_sweep = {}
    for k in keys:
        pl = S.pooled([va[p]['grid'][k] for p in va_pats])
        ac_list = [va[p]['acc'][k] for p in va_pats]
        val_sweep[k] = dict(
            edge_f1=pl['edge_f1'], node_f1=pl['node_f1'],
            node_precision=pl['node_precision'], node_recall=pl['node_recall'],
            edge_precision=pl['edge_precision'], edge_recall=pl['edge_recall'],
            centreline_precision=pl['centreline_precision'], centreline_recall=pl['centreline_recall'],
            gt_term_gained=int(sum(x['gt_term_gained'] for x in ac_list)),
            gt_term_lost=int(sum(x['gt_term_lost'] for x in ac_list)),
            gt_junc_gained=int(sum(x['gt_junc_gained'] for x in ac_list)),
            gt_junc_lost=int(sum(x['gt_junc_lost'] for x in ac_list)),
            pred_term_gained=int(sum(x['pred_term_gained'] for x in ac_list)),
            pred_term_overshot=int(sum(x['pred_term_overshot'] for x in ac_list)),
            pred_junc_dragged=int(sum(x['pred_junc_dragged'] for x in ac_list)),
            moved_gt_0p5mm=int(sum(x['moved_gt_0p5mm'] for x in ac_list)),
            mean_shift_mm=float(np.mean([x['mean_shift_mm'] for x in ac_list])),
        )
    best_paired = paired_delta(va, va_pats, best_key)

    # Aggregate Q2 across validation volumes
    q2_counts = Counter()
    undrawn_arcs, tendril_arcs = [], []
    for p in va_pats:
        q2_counts.update(va[p]['q2']['counts'])
        undrawn_arcs.extend(va[p]['q2']['undrawn_arc_mm'])
        tendril_arcs.extend(va[p]['q2']['tendril_arc_mm'])
    pct = lambda arr: [round(float(v), 2) for v in np.percentile(arr, [25, 50, 75])] if arr else None
    q2_summary = dict(
        counts=dict(sorted(q2_counts.items())),
        undrawn_arc_quartiles_mm=pct(undrawn_arcs),
        tendril_arc_quartiles_mm=pct(tendril_arcs),
    )

    out = dict(
        definition=__doc__,
        entry=a.entry,
        thresholds=[CTX['nt'], CTX['et']],
        train_patients=tr_pats,
        val_patients=va_pats,
        chosen_on_train=best_key,
        train_base=train_pooled['tau=0.5|cap=0'],
        train_chosen=train_pooled[best_key],
        val_base=val_sweep['tau=0.5|cap=0'],
        val_chosen=val_sweep[best_key],
        val_paired_chosen_minus_base=best_paired,
        train_grid=train_pooled,
        val_grid=val_sweep,
        q2_terminal_twig_coverage=q2_summary,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(f'=== {a.entry}: chosen on train = {best_key}', flush=True)
    print('VAL base  :', json.dumps(val_sweep['tau=0.5|cap=0']), flush=True)
    print('VAL chosen:', json.dumps(val_sweep[best_key]), flush=True)
    for k, d in best_paired.items():
        print(f'  paired {k}: {d["point"]:+.4f} {[round(x, 4) for x in d["ci95"]]} ({d["higher"]}/{len(va_pats)})', flush=True)
    print('Q2 twig coverage:', json.dumps(q2_summary), flush=True)


if __name__ == '__main__':
    main()
