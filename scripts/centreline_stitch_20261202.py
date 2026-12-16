#!/usr/bin/env python3
"""Centreline-guided stitcher (2 Dec 2026, CPU; the user's proposal, docs/research/parse_dvg_20261128.md, "New
stitching approaches"). The patch model is frozen; nothing here is trained.

The current spline stitcher (stitch_splines_20261117.stitch) keeps, for every region, the patch whose core contains
it, cuts each patch's edges at its core planes into "cut points", and merges cut points of the two sides of a core
plane when they are within 2 mm (Hungarian). Here the decision is taken on the model's own centreline map instead:
the centreline probabilities of ALL overlapping patches averaged into one volume map (written by
scripts/direction1_volume_decode_20261202.py; Gaussian sliding-window weights), read with the model's own stage-2
neighbour rule:
  regions  geodesic Voronoi regions of seed points inside the map's centreline mask (p >= 0.5, plus a 2-voxel ball
           around each seed; step cost = step length / (p + 0.05)), exactly the cost and domain of
           T.geodesic_regions, computed by multi-source Dijkstra on the mask voxels; seeds = EVERY vertex of the
           stitched graph (the splines sampled about every voxel), so a region only reaches the next vertex;
  touch    two seeds are neighbours along the vessel when their regions touch (or they share a voxel); cost = the
           cheapest contact (T.traced_pairs). No 16-NN fallback (user, 2 Dec).
Arms (the owner's core is always kept, as now; user, 2 Dec):
  current  the 2 mm Hungarian merge (= stitch_splines_20261117.stitch), for reference;
  connect  (a) cut points of the two sides of a core plane are linked when they touch on the map; one partner each
           (Hungarian on the contact cost). Replaces the 2 mm rule; adds nothing else;
  fill     (b) connect + what only a NEIGHBOUR drew: every patch's kept edge also runs outside its own core (up to the
           window face, 12 voxels into the neighbour's core); a sample of such a run is added when the averaged map
           supports it (p >= 0.5) and no vertex of the graph (owner's, or an earlier fill) lies within 1.5 mm
           (FILL_COVER_MM, the scoring tolerance: "already drawn"); runs are taken best-centred view first (distance of
           the run's middle to its patch centre) and only pieces >= 2 mm (FILL_MIN_MM, the cleaning scale) are kept.
           Each added piece's two ends are linked to the vertex they touch on the map (cheapest contact, another piece
           or the owner's graph).
Fixed constants that remain (to be replaced by a learned stitching head later, user 2 Dec): the map's 0.5 mask level
and 2-voxel balls (the model's own tracing), FILL_COVER_MM, FILL_MIN_MM.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

TAU_U8 = 128            # p >= 0.5 on the uint8 map (p * 255 rounded)
SEED_RADIUS = 2         # voxels, as T.SEED_RADIUS
BALL = np.asarray([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if i * i + j * j + k * k <= SEED_RADIUS ** 2])
OFF26 = np.asarray([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
STEP26 = np.linalg.norm(OFF26, axis=1)
HALF = np.asarray([o for o in OFF26.tolist() if tuple(o) > (0, 0, 0)])
HALF_STEP = np.linalg.norm(HALF, axis=1)
FILL_COVER_MM, FILL_MIN_MM = 1.5, 2.0


def stitch_parts(patches, grid, A):
    """stitch_splines_20261117.stitch without the cut-point merge: (graph, splines, cuts per face, foreign runs).
    A foreign run = consecutive samples of a kept edge OUTSIDE its patch's core: (centrality voxels, points mm, srcs)."""
    g = SS.SplineVolume()
    bounds = S.core_bounds(grid)
    cuts = defaultdict(lambda: dict(lo=[], hi=[]))
    spl, foreign, stats = {}, [], Counter()
    for pi, (start, nodes, keep, edges) in enumerate(patches):
        start = np.asarray(start, float)
        lo = np.array([bounds[k][int(start[k])][0] for k in range(3)])
        hi = np.array([bounds[k][int(start[k])][1] for k in range(3)])
        centre = start + (SS.SIZE - 1) / 2
        vox = nodes + start
        node_src = defaultdict(set)
        for ei, (a, b, t, C) in enumerate(edges):
            spl[(pi, ei)] = (t, (C + start) @ A.T)
            node_src[a].add(((pi, ei), 0.0)), node_src[b].add(((pi, ei), 1.0))
        vertex = {}
        for i in np.flatnonzero(keep):
            if np.all(vox[i] >= lo) and np.all(vox[i] < hi):
                vertex[int(i)] = g.add(vox[i] @ A.T, boundary=True, src=node_src.get(int(i), set()))
        for ei, (a, b, t, C) in enumerate(edges):
            key, Cv = (pi, ei), C + start
            sp = BSpline(t, Cv, 3)
            u = SS.arc_u(t, Cv)
            P = sp(u)
            P[0], P[-1] = vox[a], vox[b]
            flags = np.all(P >= lo, axis=1) & np.all(P < hi, axis=1)
            i = 0
            while i < len(P):  # foreign runs (outside the own core)
                if flags[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(P) and not flags[j + 1]:
                    j += 1
                mid = P[(i + j) // 2]
                foreign.append((float(np.linalg.norm(mid - centre)), P[i:j + 1] @ A.T, [{(key, float(u[q]))} for q in range(i, j + 1)]))
                i = j + 1
            i = 0
            while i < len(P):  # in-core runs, exactly as SS.stitch
                if not flags[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(P) and flags[j + 1]:
                    j += 1
                ends = []
                for idx, out in ((i, i - 1), (j, j + 1)):
                    if 0 <= out < len(P):
                        uc, face = SS.crossing(sp, u[idx], u[out], P[idx], P[out], lo, hi)
                        v = g.add(sp(uc) @ A.T, src={(key, uc)})
                        d = (P[out] - P[idx]) @ A.T
                        cuts[face[:2]][face[2]].append((v, d / max(1e-9, np.linalg.norm(d))))
                        stats['cut_nodes'] += 1
                        ends.append(v)
                    else:
                        n_ = a if idx == 0 else b
                        if n_ not in vertex:
                            vertex[n_] = g.add(vox[n_] @ A.T, boundary=True, src=node_src[n_])
                        ends.append(vertex[n_])
                inner = [q for q in range(i, j + 1) if not ((q == 0 and ends[0] == vertex.get(a)) or (q == len(P) - 1 and ends[1] == vertex.get(b)))]
                cur = ends[0]
                for q in inner:
                    k = g.add(P[q] @ A.T, src={(key, float(u[q]))})
                    g.link(cur, k)
                    cur = k
                g.link(cur, ends[1])
                i = j + 1
    return g, spl, cuts, foreign, stats


def merge_current(g, cuts, stats):
    """The current rule (SS.stitch): Hungarian merge of the two sides' cut points within 2 mm."""
    merged = set()
    for face, sides in cuts.items():
        hs = [(v, d) for v, d in sides['hi'] if v in g.adj and v not in merged]
        ls = [(v, d) for v, d in sides['lo'] if v in g.adj and v not in merged]
        a = np.asarray([g.pos[v] for v, _ in hs]).reshape(-1, 3)
        b = np.asarray([g.pos[v] for v, _ in ls]).reshape(-1, 3)
        for i, j in S.match_pairs(a, b, SS.TOL):
            x, y = hs[i][0], ls[j][0]
            if x in g.adj and y in g.adj and x != y:
                g.merge(x, y)
                merged.update((x, y))
                stats['merged_pairs'] += 1


class MapRegions:
    """Geodesic Voronoi regions of seed vertices on the averaged centreline map (mask voxels only)."""

    def __init__(self, prob_u8, A):
        self.prob, self.shape = prob_u8, np.asarray(prob_u8.shape)
        self.Ainv = np.linalg.inv(np.asarray(A, float))
        self.mask_lin = np.flatnonzero(prob_u8.ravel() >= TAU_U8)

    def vox(self, pts_mm):
        return np.asarray(pts_mm, float).reshape(-1, 3) @ self.Ainv.T

    def p_at(self, pts_mm):
        v = np.clip(np.rint(self.vox(pts_mm)).astype(np.int64), 0, self.shape - 1)
        return self.prob[v[:, 0], v[:, 1], v[:, 2]] / 255.0

    def run(self, ids, pts_mm, interest):
        """ids: vertex ids of the seeds, pts_mm their positions; interest: seed ids whose contacts are needed.
        Returns {vertex id: {touching vertex id: cost}} for the interest seeds (0 for a shared voxel)."""
        sv = np.clip(np.rint(self.vox(pts_mm)).astype(np.int64), 0, self.shape - 1)
        seed_lin = np.ravel_multi_index(sv.T, self.shape)
        around = np.clip(sv[:, None] + BALL[None], 0, self.shape - 1).reshape(-1, 3)
        lin = np.union1d(self.mask_lin, np.ravel_multi_index(around.T, self.shape))
        n = len(lin)
        coords = np.stack(np.unravel_index(lin, self.shape), 1)
        w = 1.0 / (self.prob.ravel()[lin] / 255.0 + 0.05)
        rows, cols, data = [], [], []
        for o, s in zip(OFF26, STEP26):
            nb = coords + o
            ok = np.all((nb >= 0) & (nb < self.shape), axis=1)
            nl = np.ravel_multi_index(nb[ok].T, self.shape)
            pos = np.minimum(np.searchsorted(lin, nl), n - 1)
            hit = lin[pos] == nl
            src = np.flatnonzero(ok)[hit]
            rows.append(src.astype(np.int32))
            cols.append(pos[hit].astype(np.int32))
            data.append(s * w[pos[hit]])
        G = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        del rows, cols, data
        seed_pos = np.searchsorted(lin, seed_lin)
        starts = np.unique(seed_pos)
        dist, _, source = dijkstra(G, directed=True, indices=starts, min_only=True, return_predecessors=True)
        del G
        by_pos = defaultdict(list)
        for vid, sp_ in zip(ids, seed_pos):
            by_pos[int(sp_)].append(vid)
        want = {int(sp_) for vid, sp_ in zip(ids, seed_pos) if vid in interest}
        best = {}
        for o, s in zip(HALF, HALF_STEP):
            nb = coords + o
            ok = np.all((nb >= 0) & (nb < self.shape), axis=1)
            nl = np.ravel_multi_index(nb[ok].T, self.shape)
            pos = np.minimum(np.searchsorted(lin, nl), n - 1)
            hit = lin[pos] == nl
            i = np.flatnonzero(ok)[hit]
            j = pos[hit]
            a, b = source[i], source[j]
            sel = (a >= 0) & (b >= 0) & (a != b) & np.isfinite(dist[i]) & np.isfinite(dist[j])
            if want:
                wl = np.fromiter(want, np.int64)
                sel &= np.isin(a, wl) | np.isin(b, wl)
            i, j, a, b = i[sel], j[sel], a[sel], b[sel]
            cost = dist[i] + dist[j] + s * w[i]
            for x, y, c in zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist(), cost.tolist()):
                if c < best.get((x, y), np.inf):
                    best[(x, y)] = c
        out = defaultdict(dict)
        for (x, y), c in best.items():
            for u_ in by_pos[x]:
                for v_ in by_pos[y]:
                    if u_ in interest:
                        out[u_][v_] = min(c, out[u_].get(v_, np.inf))
                    if v_ in interest:
                        out[v_][u_] = min(c, out[v_].get(u_, np.inf))
        for p_, vs in by_pos.items():  # seeds sharing a voxel touch at no cost
            if len(vs) > 1 and p_ in want:
                for u_ in vs:
                    if u_ in interest:
                        for v_ in vs:
                            if v_ != u_:
                                out[u_][v_] = 0.0
        return out


def connect(g, cuts, regions, stats):
    """(a): link cut points of the two sides of each core plane that touch on the map, one partner each."""
    ids = sorted(g.adj)
    cut_ids = {v for sides in cuts.values() for side in ('lo', 'hi') for v, _ in sides[side] if v in g.adj}
    touch = regions.run(ids, [g.pos[k] for k in ids], cut_ids)
    for face, sides in cuts.items():
        hs = [v for v, _ in sides['hi'] if v in g.adj]
        ls = [v for v, _ in sides['lo'] if v in g.adj]
        if not hs or not ls:
            continue
        C = np.full((len(hs), len(ls)), np.inf)
        for i, x in enumerate(hs):
            for j, y in enumerate(ls):
                c = touch.get(x, {}).get(y)
                if c is not None:
                    C[i, j] = c
        if not np.isfinite(C).any():
            continue
        r, c = linear_sum_assignment(np.where(np.isfinite(C), C, 1e12))
        for i, j in zip(r, c):
            if np.isfinite(C[i, j]):
                x, y = hs[i], ls[j]
                if np.linalg.norm(g.pos[x] - g.pos[y]) < 1e-6:
                    g.merge(x, y)
                else:
                    g.link(x, y)
                stats['connected_pairs'] += 1
    stats['cut_points'] = len(cut_ids)


class Occupancy:
    """Points within FILL_COVER_MM of any stored point (hash grid of FILL_COVER_MM cells)."""

    def __init__(self, pts):
        self.cells = defaultdict(list)
        self.add(pts)

    def add(self, pts):
        for p in np.asarray(pts, float).reshape(-1, 3):
            self.cells[tuple(np.floor(p / FILL_COVER_MM).astype(int))].append(p)

    def covered(self, pts):
        out = np.zeros(len(pts), bool)
        for n, p in enumerate(np.asarray(pts, float).reshape(-1, 3)):
            c = np.floor(p / FILL_COVER_MM).astype(int)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        q = self.cells.get((c[0] + dx, c[1] + dy, c[2] + dz))
                        if q and (np.linalg.norm(np.asarray(q) - p, axis=1) <= FILL_COVER_MM).any():
                            out[n] = True
                            break
                    if out[n]:
                        break
                if out[n]:
                    break
        return out


def fill(g, foreign, regions, stats):
    """(b): add the parts only a neighbour drew, where the map supports them; link their ends on the map."""
    owner = cKDTree(np.asarray([g.pos[k] for k in g.adj]).reshape(-1, 3))
    occ = Occupancy(np.zeros((0, 3)))  # earlier fills
    pieces = []
    for _, pts, srcs in sorted(foreign, key=lambda r: r[0]):
        covered = (owner.query(pts, distance_upper_bound=FILL_COVER_MM)[0] <= FILL_COVER_MM) | occ.covered(pts)
        ok = (regions.p_at(pts) >= TAU_U8 / 255.0 - 1e-9) & ~covered
        i = 0
        while i < len(pts):
            if not ok[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(pts) and ok[j + 1]:
                j += 1
            seg = pts[i:j + 1]
            if len(seg) >= 2 and np.linalg.norm(np.diff(seg, axis=0), axis=1).sum() >= FILL_MIN_MM:
                vids = [g.add(seg[0], src=srcs[i])]
                for q in range(i + 1, j + 1):
                    k = g.add(pts[q], src=srcs[q])
                    g.link(vids[-1], k)
                    vids.append(k)
                pieces.append(vids)
                occ.add(seg)
                stats['fill_pieces'] += 1
                stats['fill_mm'] += float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum())
            i = j + 1
    if not pieces:
        return
    member = {v: n for n, vids in enumerate(pieces) for v in vids}
    ends = {v for vids in pieces for v in (vids[0], vids[-1])}
    ids = sorted(g.adj)
    touch = regions.run(ids, [g.pos[k] for k in ids], ends)
    for e in sorted(ends):
        cand = {v: c for v, c in touch.get(e, {}).items() if member.get(v) != member[e] and v in g.adj}
        if not cand:
            continue
        v = min(cand, key=cand.get)
        if v not in g.adj[e]:
            g.link(e, v)
            stats['fill_links'] += 1


def stitch(patches, grid, A, arm, prob_u8=None):
    g, spl, cuts, foreign, stats = stitch_parts(patches, grid, A)
    if arm == 'current':
        merge_current(g, cuts, stats)
        return g, spl, stats
    regions = MapRegions(prob_u8, A)
    connect(g, cuts, regions, stats)
    if arm == 'fill':
        fill(g, foreign, regions, stats)
    return g, spl, stats
