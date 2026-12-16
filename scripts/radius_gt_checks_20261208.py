#!/usr/bin/env python3
"""Radius GT checks (8 Dec 2026, CPU, TRAINING subjects only). Two questions before any radius head is built:

1. fit: how many cubic B-spline controls K_r does a GT radius profile along an edge need? For each GT edge (chain of
   centreline points between nodes of degree != 2, as in the source graph) the per-point radius is resampled at 64
   equal-arc samples (the model's curve parameter t is the sample index of the arc-length-resampled path), log r is
   fitted by least squares with K_r = 1 (constant), 2 (linear in t), 4, 6, 8, 12, 24 controls (clamped uniform cubic
   basis identical to models/spline.cubic_basis, ends free), and the error is measured on r (voxels and relative).
   Variants: 'whole' edges, and 'chunk64' (edges cut into equal pieces of <= 64 voxels of arc: a proxy for the pieces
   a 64^3 patch contains). Length-weighted and per-edge statistics, binned by arc length and by median radius.
   Noise reference: the median |r_i - r_i+1| between neighbouring centreline points.
2. murray: at each junction (degree >= 3, not at the sample border) the caliber of each incident edge is measured
   (a) in a window just past the junction bulb (arc [E, E + 6] voxels, E = largest first-point radius at the junction)
   and (b) as the median over the middle half of the edge. Parent = largest caliber (the graphs are undirected).
   Reported: Murray ratio (sum children^3)^(1/3) / parent, the per-bifurcation exponent k solving
   parent^k = sum children^k, and |log error| of predicting the parent from the children with k = 2, 3, the best
   global k, and the null 'parent = largest child'.

Radii: PARSE = Trexplorer Super / Kimimaro radius (mm in our converted sources; / 0.5 mm voxel), SyntheticMRI =
Voreen skeleton-voxel avgDistToSurface (voxels; 1 mm isotropic; minDistToSurface reported as a second definition).

usage: radius_gt_checks_20261208.py --dataset parse|synthetic [--limit N] --out JSON [--rows NPZ] [--workers W]
"""
import argparse
import csv
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PARSE_ROOT = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
SYN_ROOT = Path('/lustre/fsstor/projects/rech/vnc/upz25mj/datasets/syntheticMRI')  # SCRATCH copy purged ~7 Dec
SAMPLES = 64
KS = (1, 2, 4, 6, 8, 12, 24)
CHUNK = 64.0  # voxels of arc
LEN_BINS = (0, 10, 30, 64, 128, math.inf)
RAD_BINS = (0, 1, 2, 4, 8, math.inf)
R_MIN = 0.25  # voxels: floor before log (DT radii can be ~0 at the tips)


def cubic_basis(controls, samples=SAMPLES):
    """numpy copy of models/spline.cubic_basis (same knots, same last-row convention)."""
    knots = np.array([0.] * 4 + [i / (controls - 3) for i in range(1, controls - 3)] + [1.] * 4)
    t = np.linspace(0, 1, samples)
    v = ((t[:, None] >= knots[:-1]) & (t[:, None] < knots[1:])).astype(float)
    for d in range(1, 4):
        w = len(knots) - d - 1
        left = knots[d:d + w] - knots[:w]
        right = knots[d + 1:d + 1 + w] - knots[1:w + 1]
        v = ((t[:, None] - knots[:w]) / np.maximum(left, 1e-15) * v[:, :w] * (left > 0)
             + (knots[d + 1:d + 1 + w] - t[:, None]) / np.maximum(right, 1e-15) * v[:, 1:w + 1] * (right > 0))
    v[-1] = 0
    v[-1, -1] = 1
    return v


T = np.linspace(0, 1, SAMPLES)
PROJ = {}
for k in KS:
    B = np.ones((SAMPLES, 1)) if k == 1 else np.stack([np.ones(SAMPLES), T], 1) if k == 2 else cubic_basis(k)
    PROJ[k] = B @ np.linalg.pinv(B)  # least-squares fit = projection onto the basis span


def subjects(dataset):
    if dataset == 'parse':
        rows = list(csv.DictReader(open(PARSE_ROOT / 'patient_split.csv')))
        return [(r['patient_id'], PARSE_ROOT / 'graphs' / 'adaptive' / r['patient_id'] / 'graph.vvg')
                for r in rows if r['split'] == 'train']
    rows = list(csv.DictReader(open(SYN_ROOT / 'splits.csv')))
    return [(r['patient_id'], SYN_ROOT / 'graphs' / r['patient_id'] / 'graph.vvg') for r in rows if r['split'] == 'train']


def edge_points(dataset, e):
    sv = e['skeletonVoxels']
    pts = np.array([p['pos'] for p in sv], float)
    if dataset == 'parse':
        return pts / 0.5, np.array([p['radius'] for p in sv], float) / 0.5, None
    return (pts, np.array([p['avgDistToSurface'] for p in sv], float),
            np.array([p['minDistToSurface'] for p in sv], float))


def arc(pts):
    s = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return s


def profile_fit(s, r):
    """(64-sample r, {K: fitted r}) for one edge or chunk with arc coordinate s (voxels)."""
    u = s / s[-1]
    lr = np.interp(T, u, np.log(np.maximum(r, R_MIN)))
    return np.exp(lr), {k: np.exp(PROJ[k] @ lr) for k in KS}


def fit_rows(s, r, jitter, kind):
    r64, fits = profile_fit(s, r)
    row = [kind, s[-1], float(np.median(r)), jitter, float(np.std(np.log(np.maximum(r, R_MIN))))]
    for k in KS:
        d = np.abs(fits[k] - r64)
        row += [float(d.mean()), float(d.max()), float(np.mean(d / r64))]
    return row


def analyse(args):
    dataset, pid, path = args
    g = json.load(open(path))['graph']
    nodes = {int(n['id']): n for n in g['nodes']}
    fit, order_bad, junction_ends = [], 0, {}
    for e in g['edges']:
        if len(e.get('skeletonVoxels') or []) < 2:
            continue
        pts, r, rmin = edge_points(dataset, e)
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if np.any(steps > 3.0):
            order_bad += 1
            continue  # unordered or gapped chain: excluded and counted
        s = arc(pts)
        if s[-1] < 1.0:
            continue
        jitter = float(np.median(np.abs(np.diff(r)))) if len(r) > 2 else float('nan')
        fit.append(fit_rows(s, r, jitter, 0))
        if rmin is not None:
            fit.append(fit_rows(s, rmin, float(np.median(np.abs(np.diff(rmin)))) if len(rmin) > 2 else float('nan'), 2))
        n = int(math.ceil(s[-1] / CHUNK))
        if n > 1:
            cuts = np.linspace(0, s[-1], n + 1)
            for a, b in zip(cuts[:-1], cuts[1:]):
                m = (s >= a - 1e-9) & (s <= b + 1e-9)
                if m.sum() >= 2 and s[m][-1] - s[m][0] >= 1.0:
                    fit.append(fit_rows(s[m] - s[m][0], r[m], jitter, 1))
        else:
            fit.append(fit_rows(s, r, jitter, 1))
        for end, nid in ((0, int(e['node1'])), (1, int(e['node2']))):
            junction_ends.setdefault(nid, []).append((pts, r, s, end))
    murray = []
    for nid, inc in junction_ends.items():
        node = nodes.get(nid)
        if node is None or len(inc) < 3 or node.get('isAtSampleBorder'):
            continue
        p0 = np.array(node['pos'], float) / (0.5 if dataset == 'parse' else 1.0)
        oriented = []
        for pts, r, s, _ in inc:
            if np.linalg.norm(pts[0] - p0) > np.linalg.norm(pts[-1] - p0):
                pts, r = pts[::-1], r[::-1]
                s = s[-1] - s[::-1]
            oriented.append((r, s))
        E = max(r[0] for r, _ in oriented)
        win, mid = [], []
        for r, s in oriented:
            m = (s >= E) & (s <= E + 6.0)
            win.append(float(np.median(r[m])) if m.sum() >= 2 else float('nan'))
            q = (s >= 0.25 * s[-1]) & (s <= 0.75 * s[-1])
            mid.append(float(np.median(r[q])) if q.sum() >= 3 else float('nan'))
        murray.append((len(inc), sorted(win, reverse=True), sorted(mid, reverse=True)))
    return dataset, pid, np.array(fit, float), murray, order_bad, len(g['edges'])


def weighted_stats(rows, col, weight):
    v, w = rows[:, col], weight
    ok = np.isfinite(v)
    v, w = v[ok], w[ok]
    if len(v) == 0:
        return None
    return dict(n=int(len(v)), length_weighted_mean=float(np.sum(v * w) / np.sum(w)), median=float(np.median(v)),
                p90=float(np.percentile(v, 90)))


def summarise_fit(F):
    out = {}
    base = 5
    for kind, name in ((0, 'whole'), (1, 'chunk64'), (2, 'whole_minDistToSurface')):
        rows = F[F[:, 0] == kind]
        if not len(rows):
            continue
        w = rows[:, 1]
        res = dict(edges=int(len(rows)), total_arc_vox=float(w.sum()),
                   radius_median_vox=float(np.median(rows[:, 2])),
                   neighbour_jitter_vox=weighted_stats(rows, 3, w),
                   log_radius_sd_along_edge=weighted_stats(rows, 4, w), by_K={})
        for i, k in enumerate(KS):
            mae, mx, rel = base + 3 * i, base + 3 * i + 1, base + 3 * i + 2
            ent = dict(mae_vox=weighted_stats(rows, mae, w), max_abs_vox=weighted_stats(rows, mx, w),
                       rel=weighted_stats(rows, rel, w),
                       arc_fraction_mae_le_0p25vox=float(np.sum(w[rows[:, mae] <= 0.25]) / w.sum()),
                       arc_fraction_rel_le_0p10=float(np.sum(w[rows[:, rel] <= 0.10]) / w.sum()))
            ent['by_length'] = {}
            for a, b in zip(LEN_BINS[:-1], LEN_BINS[1:]):
                m = (rows[:, 1] >= a) & (rows[:, 1] < b)
                if m.any():
                    ent['by_length'][f'{a}-{b}'] = dict(n=int(m.sum()), mae_vox=weighted_stats(rows[m], mae, w[m]),
                                                         rel=weighted_stats(rows[m], rel, w[m]))
            ent['by_radius'] = {}
            for a, b in zip(RAD_BINS[:-1], RAD_BINS[1:]):
                m = (rows[:, 2] >= a) & (rows[:, 2] < b)
                if m.any():
                    ent['by_radius'][f'{a}-{b}'] = dict(n=int(m.sum()), mae_vox=weighted_stats(rows[m], mae, w[m]),
                                                         rel=weighted_stats(rows[m], rel, w[m]))
            res['by_K'][str(k)] = ent
        out[name] = res
    return out


def solve_k(parent, children):
    """k with parent^k = sum children^k (bisection on k in [0.25, 20]); None when no root in range."""
    f = lambda k: sum((c / parent) ** k for c in children) - 1.0
    lo, hi = 0.25, 20.0
    if f(lo) < 0 or f(hi) > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def summarise_murray(M):
    out = {}
    for which, idx in (('window_past_bulb', 1), ('middle_half', 2)):
        res = {}
        for deg_name, sel in (('bifurcations', lambda d: d == 3), ('all_junctions', lambda d: d >= 3)):
            cal = [m[idx] for m in M if sel(m[0]) and all(np.isfinite(m[idx])) and min(m[idx]) > 0]
            if not cal:
                continue
            ratio3 = np.array([sum(c ** 3 for c in x[1:]) ** (1 / 3) / x[0] for x in cal])
            ks = [solve_k(x[0], x[1:]) for x in cal]
            kv = np.array([k for k in ks if k is not None])
            child_ratio = np.array([x[1] / x[0] for x in cal])
            grid = np.round(np.arange(1.0, 6.01, 0.25), 2)

            def err(k):
                return np.abs(np.log(np.array([sum(c ** k for c in x[1:]) ** (1 / k) / x[0] for x in cal])))
            per_k = {str(k): float(np.median(err(k))) for k in grid}
            kbest = float(grid[np.argmin([np.median(err(k)) for k in grid])])
            null = np.abs(np.log(np.array([x[1] / x[0] for x in cal])))
            res[deg_name] = dict(
                n=len(cal), parent_caliber_median_vox=float(np.median([x[0] for x in cal])),
                murray3_ratio=dict(median=float(np.median(ratio3)), q25=float(np.percentile(ratio3, 25)),
                                   q75=float(np.percentile(ratio3, 75)),
                                   within_10pct=float(np.mean(np.abs(ratio3 - 1) <= 0.10)),
                                   within_20pct=float(np.mean(np.abs(ratio3 - 1) <= 0.20))),
                exponent_k=dict(solved=int(len(kv)), unsolved=int(len(ks) - len(kv)),
                                median=float(np.median(kv)) if len(kv) else None,
                                q25=float(np.percentile(kv, 25)) if len(kv) else None,
                                q75=float(np.percentile(kv, 75)) if len(kv) else None),
                largest_child_over_parent=dict(median=float(np.median(child_ratio)),
                                               fraction_ge_0p9=float(np.mean(child_ratio >= 0.9))),
                parent_prediction_median_abs_log_error={'k=2': float(np.median(err(2.0))), 'k=3': float(np.median(err(3.0))),
                                                        f'best_k={kbest}': per_k[str(kbest)],
                                                        'null_largest_child': float(np.median(null))},
                median_abs_log_error_by_k=per_k)
        out[which] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=('parse', 'synthetic'), required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--rows', type=Path)
    a = ap.parse_args()
    t0 = time.time()
    subs = subjects(a.dataset)
    if a.limit:
        subs = subs[:a.limit]
    F, M, bad, total = [], [], 0, 0
    with Pool(a.workers) as pool:
        for ds, pid, fit, murray, order_bad, n_edges in pool.imap_unordered(analyse, [(a.dataset, p, f) for p, f in subs]):
            F.append(fit)
            M += murray
            bad += order_bad
            total += n_edges
            print(f'{pid}: {len(fit)} fit rows, {len(murray)} junctions, {order_bad} gapped edges', flush=True)
    F = np.concatenate([f for f in F if len(f)])
    out = dict(definition=__doc__, dataset=a.dataset, split='train', subjects=[p for p, _ in subs],
               edges_total=total, edges_excluded_gapped=bad, K=list(KS), fit=summarise_fit(F),
               murray=summarise_murray(M), seconds=time.time() - t0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    if a.rows:
        a.rows.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.rows, fit=F, murray=np.array([json.dumps(m) for m in M]))
    for name, res in out['fit'].items():
        print(f'\n[{a.dataset} {name}] edges {res["edges"]}, median radius {res["radius_median_vox"]:.2f} vox, '
              f'neighbour jitter median {res["neighbour_jitter_vox"]["median"]:.3f} vox')
        for k in KS:
            e = res['by_K'][str(k)]
            print(f'  K={k:>2}: MAE {e["mae_vox"]["length_weighted_mean"]:.3f} vox (edge median {e["mae_vox"]["median"]:.3f}, '
                  f'p90 {e["mae_vox"]["p90"]:.3f}) | rel {e["rel"]["length_weighted_mean"]:.3f} | '
                  f'arc with MAE<=0.25 vox {e["arc_fraction_mae_le_0p25vox"]:.3f}, rel<=10% {e["arc_fraction_rel_le_0p10"]:.3f}')
    for which, res in out['murray'].items():
        for deg, r in res.items():
            print(f'\n[{a.dataset} murray {which} {deg}] n={r["n"]} ratio3 median {r["murray3_ratio"]["median"]:.3f} '
                  f'IQR [{r["murray3_ratio"]["q25"]:.3f}, {r["murray3_ratio"]["q75"]:.3f}] | k median {r["exponent_k"]["median"]} '
                  f'({r["exponent_k"]["solved"]} solved) | err {r["parent_prediction_median_abs_log_error"]}')
    print(f'\n{out["edges_excluded_gapped"]} of {total} edges excluded (gap > 3 voxels); {out["seconds"]:.0f} s')


if __name__ == '__main__':
    main()
