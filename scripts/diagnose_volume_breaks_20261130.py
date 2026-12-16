#!/usr/bin/env python3
"""Where do our stitched PARSE volume graphs break? (30 Nov 2026, CPU, diagnostic only: nothing is changed or tuned.)

Pieces of our graph that lie on the same GT tree are separated by GAPS along that tree. Here every gap is found and
measured on the GT itself, so only breaks that matter for connectivity are counted:
  1. the GT graph (2 mm simplified, as scored) is sampled every 0.5 mm into a sample graph that follows the tree;
  2. each GT sample takes the piece (connected component) of our nearest predicted sample within TOL mm, else none;
  3. a TOUCH is two adjacent GT samples covered by two different pieces (they overlap but were never joined);
     a GAP is a connected run of uncovered GT samples whose covered neighbours belong to >= 2 pieces; its length is the
     GT length between the covered borders;
  4. joins: in increasing gap length (touches first), union the pieces a touch / gap would connect; the counts per
     length bin = how many pieces would be joined by closing all breaks up to that length.
For every touch and gap:
  seam      the event's GT midpoint lies within SEAM mm of a core plane of the overlap grid (where the stitcher cuts and
            matches); reported with the chance rate = share of ALL GT samples within SEAM mm of a core plane;
  evidence  (gaps) share of the gap's samples within TOL mm of an edge some overlapping patch KEPT (both nodes >= node
            threshold, edge >= edge threshold; whole patch curve, not only its core), or of any CANDIDATE edge of any
            patch (any score); class kept / candidate / none by >= 50% of the samples.
Connected length: of our predicted length on the GT (within TOL), the share in the largest piece; pieces with no
sample on the GT. Radius: the GT radius (Trexplorer target trees, its unit) at each GT sample; coverage by radius
quartile and the median radius along each gap (are the long gaps the wide central arteries?). Our graphs = the exported stitched graphs that were scored (spline export, thresholds 0.30 / 0.80).
usage: diagnose_volume_breaks_20261130.py --export DIR --rows-dir DIR --out FILE [--subjects N]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_volume_20261112 as S  # noqa: E402
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402
from parse_volume_edges_20261130 import ours, xyz  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

STEP, TOL, SEAM, SIZE = 0.5, 1.5, 1.0, 64
BINS = [0.0, 2.0, 5.0, 10.0, 20.0, np.inf]  # touch = 0; gap length bins in mm
CTX = {}


def xyz_scalar(v):
    import torch
    return float(torch.as_tensor(v).cpu().reshape(-1)[0])


def comps(n, pairs):
    if not len(pairs):
        return n, np.arange(n)
    p = np.asarray(pairs)
    m = coo_matrix((np.ones(len(p)), (p[:, 0], p[:, 1])), shape=(n, n))
    return connected_components(m, directed=False)


def sample_graph(nodes, edges):
    """Vertices (nodes first, then interior samples every STEP mm) and links following each polyline."""
    verts, links = [np.asarray(nodes, float).reshape(-1, 3)], []
    n = len(verts[0])
    for a, b, p in edges:
        q = S.densify(np.asarray(p, float), STEP)
        ids = [a] + list(range(n, n + len(q) - 2)) + [b]
        verts.append(q[1:-1])
        n += len(q) - 2
        links += list(zip(ids[:-1], ids[1:]))
    return np.concatenate(verts), np.asarray(links, int).reshape(-1, 2)


def seam_dist(mm, Ainv, planes, spacing):
    vox = mm @ Ainv.T
    d = np.full(len(mm), np.inf)
    for k in range(3):
        if not len(planes[k]):
            continue
        pk = np.sort(np.asarray(planes[k], float))
        idx = np.searchsorted(pk, vox[:, k])
        lo, hi = pk[np.clip(idx - 1, 0, len(pk) - 1)], pk[np.clip(idx, 0, len(pk) - 1)]
        d = np.minimum(d, np.minimum(np.abs(vox[:, k] - lo), np.abs(vox[:, k] - hi)) * spacing[k])
    return d


def patch_curves(rows, A, node_t, edge_t):
    kept, cand = [], []
    for r in rows:
        if r['edge_scores'] is None or not len(r['pairs']):
            continue
        keep = r['node_scores'] >= node_t
        st = np.asarray(r['start'], float)
        P = (np.asarray(r['curves'], float) * SIZE + st) @ A.T
        ok = keep[r['pairs'][:, 0]] & keep[r['pairs'][:, 1]] & (r['edge_scores'] >= edge_t)
        cand.append(P.reshape(-1, 3))
        if ok.any():
            kept.append(P[ok].reshape(-1, 3))
    cat = lambda x: np.concatenate(x) if x else np.zeros((0, 3))  # noqa: E731
    return cat(kept), cat(cand)


def one(patient):
    a, node_t, edge_t, meta = CTX['a'], CTX['node_t'], CTX['edge_t'], CTX['meta']
    (pn, pe), A, _ = ours(a.export / f'{a.entry}-{patient}.json')
    n_comp, lab = comps(len(pn), [(u, v) for u, v, _ in pe])
    ps, pl = [], []
    for u, v, p in pe:  # exported polylines are dense (0.1 mm): resample evenly so counts are lengths
        q = sample_polyline_by_arclength(np.asarray(p, float), STEP)
        ps.append(q)
        pl.append(np.full(len(q), lab[u]))
    ps, pl = np.concatenate(ps), np.concatenate(pl)
    g, A_gt, _ = S.volume_gt_dense(CTX['source_root'], patient)
    assert np.allclose(A, A_gt), (patient, A, A_gt)
    simplify(g, 2.0)
    gn, ge = g.graph()
    V, L = sample_graph(gn, ge)
    seg = np.linalg.norm(V[L[:, 0]] - V[L[:, 1]], axis=1)
    d, i = cKDTree(ps).query(V, distance_upper_bound=TOL)
    cov = np.where(np.isfinite(d), pl[np.minimum(i, len(pl) - 1)], -1)
    # GT radius (Trexplorer target trees, its own unit) at each GT sample: nearest target node
    T = CTX['targets'][patient]
    tpos = np.stack([xyz(at['position']) @ A.T for _, at in T.nodes(data=True)])
    trad = np.asarray([float(xyz_scalar(at['radius'])) for _, at in T.nodes(data=True)])
    rad = trad[cKDTree(tpos).query(V)[1]]
    q = np.quantile(rad, [0.25, 0.5, 0.75])
    rq = np.searchsorted(q, rad, side='right')
    covv = cov >= 0
    radius = dict(quartile_edges=q.tolist(), covered_share_by_quartile=[float(np.mean(covv[rq == k])) for k in range(4)],
                  median_covered=float(np.median(rad[covv])) if covv.any() else None, median_uncovered=float(np.median(rad[~covv])))
    # planes of the overlap grid's cores (voxels), and the chance rate of being near one
    starts = meta[patient]['starts']
    planes = [[(s[k] + SIZE + s[k + 1]) / 2 for k in range(len(s) - 1)] for s in starts]
    assert np.allclose(A, np.diag(np.diag(A))), (patient, A)  # seam distances per axis assume an axis-aligned grid
    spacing = np.abs(np.diag(A))
    sd = seam_dist(V, np.linalg.inv(A), planes, spacing)
    chance = float(np.mean(sd <= SEAM))
    # touches
    events = []  # (length mm, frozenset pieces, midpoint vertex, kind, run vertices)
    c0, c1 = cov[L[:, 0]], cov[L[:, 1]]
    t = np.flatnonzero((c0 >= 0) & (c1 >= 0) & (c0 != c1))
    seen = set()
    for k in t:
        key = frozenset((int(c0[k]), int(c1[k])))
        if key in seen:
            continue
        seen.add(key)
        events.append((0.0, key, int(L[k, 0]), 'touch', None))
    # gaps
    unc = cov < 0
    inner = L[unc[L[:, 0]] & unc[L[:, 1]]]
    _, rl = comps(len(V), inner)
    border = np.flatnonzero(unc[L[:, 0]] ^ unc[L[:, 1]])
    runs = {}
    for k in border:
        x, y = L[k]
        r, c = (x, y) if unc[x] else (y, x)
        runs.setdefault(int(rl[r]), dict(pieces=set(), blen=0.0))
        runs[int(rl[r])]['pieces'].add(int(cov[c]))
        runs[int(rl[r])]['blen'] += float(seg[k])
    inner_len = np.bincount(rl[inner[:, 0]], weights=seg[unc[L[:, 0]] & unc[L[:, 1]]], minlength=len(V)) if len(inner) else np.zeros(len(V))
    members = {}
    for v in np.flatnonzero(unc):
        if int(rl[v]) in runs and len(runs[int(rl[v])]['pieces']) >= 2:
            members.setdefault(int(rl[v]), []).append(int(v))
    for r, info in runs.items():
        if len(info['pieces']) < 2:
            continue
        vs = np.asarray(members[r])
        length = float(inner_len[r] + info['blen'])
        mid = int(vs[np.argmin(np.linalg.norm(V[vs] - V[vs].mean(0), axis=1))])
        events.append((length, frozenset(info['pieces']), mid, 'gap', vs))
    # evidence in the overlapping patches (gaps only)
    rows = pickle.loads((a.rows_dir / 'overlap' / f'{patient}-node{node_t:g}.pkl').read_bytes())
    kept, cand = patch_curves(rows, A, node_t, edge_t)
    kt, ct = cKDTree(kept) if len(kept) else None, cKDTree(cand) if len(cand) else None
    # joins in increasing length
    parent = list(range(n_comp))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    bins = {f'{lo:g}-{hi:g}': dict(events=0, joins=0, seam=0, kept=0, candidate=0, none=0) for lo, hi in zip(BINS[:-1], BINS[1:])}
    bins = {'touch': dict(events=0, joins=0, seam=0), **bins}
    run_rad = {}
    for length, pieces, mid, kind, vs in sorted(events, key=lambda e: e[0]):
        if kind == 'touch':
            b = bins['touch']
        else:
            j = int(np.searchsorted(BINS, length, side='right')) - 1
            b = bins[f'{BINS[max(j, 0)]:g}-{BINS[max(j, 0) + 1]:g}']
        b['events'] += 1
        b['seam'] += int(sd[mid] <= SEAM)
        roots = {find(p) for p in pieces}
        b['joins'] += len(roots) - 1
        root = roots.pop()
        for r_ in roots:
            parent[r_] = root
        if kind == 'gap':
            pts = V[vs]
            fk = float(np.mean(np.isfinite(kt.query(pts, distance_upper_bound=TOL)[0]))) if kt is not None else 0.0
            fc = float(np.mean(np.isfinite(ct.query(pts, distance_upper_bound=TOL)[0]))) if ct is not None else 0.0
            b['kept' if fk >= 0.5 else 'candidate' if fc >= 0.5 else 'none'] += 1
            run_rad.setdefault(f'{BINS[max(j, 0)]:g}-{BINS[max(j, 0) + 1]:g}', []).append((float(np.median(rad[vs])), length))
    # connected length: our length on the GT, by piece
    on = np.isfinite(cKDTree(V).query(ps, distance_upper_bound=TOL)[0])
    by_piece = np.bincount(pl[on], minlength=n_comp) * STEP
    with_edges = np.unique(lab[[u for u, _, _ in pe]]) if pe else np.zeros(0, int)
    off = int(sum(by_piece[c] == 0 for c in with_edges))
    res = dict(patient=patient, pieces=int(n_comp), pieces_with_edges=int(len(with_edges)), pieces_off_gt=off,
               pieces_on_gt=int(np.sum(by_piece > 0)), on_gt_length_mm=float(by_piece.sum()),
               largest_piece_share=float(by_piece.max() / by_piece.sum()) if by_piece.sum() else 0.0,
               top5_share=float(np.sort(by_piece)[::-1][:5].sum() / by_piece.sum()) if by_piece.sum() else 0.0,
               gt_covered_share=float(np.sum(seg[(cov[L[:, 0]] >= 0) & (cov[L[:, 1]] >= 0)]) / seg.sum()),
               seam_chance=chance, bins=bins, radius=radius, gap_radius=run_rad, kept_points=int(len(kept)), candidate_points=int(len(cand)))
    print(patient, json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--rows-dir', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True, help='val_compare_L500.pkl (target trees carry the GT radius)')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    meta = S.load_meta(a.rows_dir / 'overlap')
    patients = sorted(meta)[:a.subjects] if a.subjects else sorted(meta)
    th = meta[patients[0]]['decoding']['record_thresholds']
    d = pickle.loads(a.trx.read_bytes())
    targets = {f'{i:06d}': t for i, t in zip(d['ids'], d['targets'])}
    CTX.update(a=a, meta=meta, source_root=source_root, node_t=th['node'], edge_t=th['edge'], targets=targets)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    with mp.get_context('fork').Pool(min(workers, len(patients))) as pool:
        per = pool.map(one, patients)
    tot = {}
    for r in per:
        for b, c in r['bins'].items():
            for k, v in c.items():
                tot.setdefault(b, {}).setdefault(k, 0)
                tot[b][k] += v
    summary = dict(volumes=len(per), pieces_mean=float(np.mean([r['pieces'] for r in per])),
                   pieces_off_gt_mean=float(np.mean([r['pieces_off_gt'] for r in per])),
                   largest_piece_share_mean=float(np.mean([r['largest_piece_share'] for r in per])),
                   top5_share_mean=float(np.mean([r['top5_share'] for r in per])),
                   seam_chance_mean=float(np.mean([r['seam_chance'] for r in per])), bins_total=tot,
                   covered_share_by_radius_quartile=np.mean([r['radius']['covered_share_by_quartile'] for r in per], 0).tolist(),
                   gap_radius_median={b: float(np.median([m for r in per for m, _ in r['gap_radius'].get(b, [])])) if any(r['gap_radius'].get(b) for r in per) else None
                                      for b in tot if b != 'touch'},
                   gt_radius_median=float(np.median([r['radius']['quartile_edges'][1] for r in per])))
    out = dict(definition=__doc__, step_mm=STEP, tol_mm=TOL, seam_mm=SEAM, thresholds=th, summary=summary, per_volume=per)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print('SUMMARY', json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
