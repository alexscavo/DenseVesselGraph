#!/usr/bin/env python3
"""Where Direction 1 still breaks, and what its false positives are (2 Dec 2026, CPU; validation, diagnostic only:
nothing is chosen or tuned here; user questions after seeing the volume views).

Graphs (the scored ones, scripts/stitch_select_20261202.py builders):
  current  the current pipeline: spline stitcher on the adopted rows at 0.30 / 0.80;
  d1       Direction 1, traced pairs only, at its training-chosen operating point (select_d1_traced_20261202.json).
GT = the 2 mm GT tree (as scored), sampled every 0.5 mm; GT radius, branching generation (bifurcations passed from the
tree's root, the pulmonary trunk) and depth come from the nearest node of Trexplorer's target tree (the same trees).

1. Pieces. Connected components of the predicted graph; per piece its length and its length on the GT (within 1.5 mm);
   off-tree pieces (nothing on the GT); size classes. Breaks along the GT tree between two pieces, exactly as
   scripts/diagnose_volume_breaks_20261130.py (touch = two pieces cover adjacent GT samples; gap = uncovered GT run
   between >= 2 pieces; bins by gap length), each located by GT radius, generation and whether it lies within 3 mm of a
   GT junction. For d1 every gap gets the model's evidence there (first class covering >= 50% of its GT samples within
   1.5 mm): 'rejected' = a traced candidate pair the edge head scored below the edge threshold; 'shortcut' = a 16-NN
   straight candidate above it (dropped by traced-only); 'map' = no candidate, but the averaged centreline map >= 0.5
   (the model sees the vessel, the decoding has no node pair there); 'weak map' = 0.25 <= map < 0.5; 'none'.
2. False positives. Predicted samples every 0.5 mm farther than 1.5 mm from the GT polylines (the centreline precision
   misses), grouped in runs along edges, each sample described by facts independent of the model:
     mask      inside PARSE's artery segmentation (an annotated artery whose GT centreline does not come within 1.5 mm)
               or within 2 mm of it;
     bright    CT value (max of the 3x3x3 voxels at the sample) >= the 10th percentile of the same value on that
               volume's TRUE-positive samples (as bright as our correct vessels);
     tube      bright-tube shape: Hessian of the CT (clipped to [-1000, 700] HU) at the best of 1 and 2 mm scales,
               eigenvalues |l1| <= |l2| <= |l3| with l2, l3 < 0, |l1| / sqrt(|l2 l3|) < 0.5, |l2| / |l3| > 0.5
               (Frangi's line conditions); the rate on true-positive samples is reported as calibration;
     map       the averaged centreline probability of the model there (how sure the model was).
   Classes (length-weighted): inside the artery mask / next to it (<= 2 mm) / vessel-like elsewhere (bright tube) /
   bright not tube / dark (CT < -500 HU: lung, airway) / other.
usage: d1_diagnosis_20261202.py --rows DIR --d1 DIR --select JSON --trx PKL --out JSON [--subjects N]
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter, deque
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from diagnose_volume_breaks_20261130 import comps, sample_graph, xyz_scalar  # noqa: E402
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402
from parse_volume_edges_20261130 import xyz  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

STEP, TOL, JUNCTION_MM, MASK_NEAR_VOX = 0.5, 1.5, 3.0, 4
BINS = [0.0, 2.0, 5.0, 10.0, 20.0, np.inf]
SIZE_BINS = [0.0, 5.0, 20.0, 100.0, np.inf]
SIGMAS = (2.0, 4.0)  # voxels (0.5 mm): 1 and 2 mm
CTX = {}


def hessian_kernels(sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=float)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    d2 = (x ** 2 / sigma ** 4 - 1 / sigma ** 2) * g
    d1 = (-x / sigma ** 2) * g
    K = {}
    for a in range(3):
        for b in range(a, 3):
            parts = []
            for k in range(3):
                parts.append(d2 if (k == a == b) else d1 if (k in (a, b) and a != b) else g)
            K[(a, b)] = np.einsum('i,j,k->ijk', *parts) * sigma ** 2  # scale-normalised
    return r, K


KERNELS = {s: hessian_kernels(s) for s in SIGMAS}


def tube_test(ct, vox):
    """(tube flag, bright-tube strength) at integer voxels: best scale of SIGMAS."""
    out = np.zeros(len(vox), bool)
    shape = np.asarray(ct.shape)
    for s in SIGMAS:
        r, K = KERNELS[s]
        for n, v in enumerate(vox):
            if out[n]:
                continue
            lo, hi = v - r, v + r + 1
            if np.any(lo < 0) or np.any(hi > shape):
                continue
            c = ct[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            H = np.empty((3, 3))
            for (a, b), k in K.items():
                H[a, b] = H[b, a] = float((c * k).sum())
            ev = np.linalg.eigvalsh(H)
            ev = ev[np.argsort(np.abs(ev))]
            l1, l2, l3 = ev
            if l2 < 0 and l3 < 0 and abs(l1) / np.sqrt(abs(l2 * l3)) < 0.5 and abs(l2) / abs(l3) > 0.5:
                out[n] = True
    return out


def tree_info(T, A):
    """Per target node: position mm, radius, generation (bifurcations passed from the root), depth mm."""
    names = list(T.nodes)
    idx = {n: i for i, n in enumerate(names)}
    pos = np.stack([xyz(T.nodes[n]['position']) @ A.T for n in names])
    rad = np.asarray([xyz_scalar(T.nodes[n]['radius']) for n in names])
    gen, depth = np.full(len(names), -1), np.zeros(len(names))
    roots = [n for n in names if T.in_degree(n) == 0]
    q = deque()
    for r in roots:
        gen[idx[r]] = 0
        q.append(r)
    while q:
        u = q.popleft()
        for v in T.successors(u):
            if gen[idx[v]] >= 0:
                continue
            gen[idx[v]] = gen[idx[u]] + (1 if T.out_degree(u) >= 2 else 0)
            depth[idx[v]] = depth[idx[u]] + float(np.linalg.norm(pos[idx[v]] - pos[idx[u]]))
            q.append(v)
    return pos, rad, gen, depth, len(roots)


def samples(graph):
    """Predicted samples every STEP mm per edge: points, piece label, edge id."""
    nodes, edges = graph
    n_comp, lab = comps(len(nodes), [(u, v) for u, v, _ in edges])
    pts, pl, eid = [], [], []
    for k, (u, v, p) in enumerate(edges):
        q = sample_polyline_by_arclength(np.asarray(p, float), STEP)
        pts.append(q)
        pl.append(np.full(len(q), lab[u]))
        eid.append(np.full(len(q), k))
    cat = lambda x, d: np.concatenate(x) if x else np.zeros(d)  # noqa: E731
    return n_comp, lab, cat(pts, (0, 3)), cat(pl, 0).astype(int), cat(eid, 0).astype(int)


def pieces_and_breaks(graph, G, evidence=None, keep=False):
    V, L, seg, rad, gen, junc_d = G['V'], G['L'], G['seg'], G['rad'], G['gen'], G['junc_d']
    n_comp, lab, ps, pl, _ = samples(graph)
    d, i = cKDTree(ps).query(V, distance_upper_bound=TOL)
    cov = np.where(np.isfinite(d), pl[np.minimum(i, len(pl) - 1)], -1)
    on = np.isfinite(G['tree'].query(ps, distance_upper_bound=TOL)[0])
    total = np.bincount(pl, minlength=n_comp) * STEP
    ontree = np.bincount(pl[on], minlength=n_comp) * STEP
    has_edges = np.unique(lab[[u for u, _, _ in graph[1]]]) if graph[1] else np.zeros(0, int)
    pieces = []
    for c in has_edges:
        gs = gen[cov == c]
        pieces.append(dict(length=float(total[c]), on_tree=float(ontree[c]), gen_median=float(np.median(gs)) if len(gs) else None,
                           rad_median=float(np.median(rad[cov == c])) if len(gs) else None))
    size = Counter()
    for p in pieces:
        kind = 'off-tree' if p['on_tree'] == 0 else 'on-tree'
        j = int(np.searchsorted(SIZE_BINS, p['length'], side='right')) - 1
        size[f'{kind} {SIZE_BINS[j]:g}-{SIZE_BINS[j + 1]:g} mm'] += 1
    # breaks along the GT
    events = []
    c0, c1 = cov[L[:, 0]], cov[L[:, 1]]
    seen = set()
    for k in np.flatnonzero((c0 >= 0) & (c1 >= 0) & (c0 != c1)):
        key = frozenset((int(c0[k]), int(c1[k])))
        if key not in seen:
            seen.add(key)
            events.append(dict(kind='touch', length=0.0, pieces=key, vs=np.asarray([L[k, 0]])))
    unc = cov < 0
    inner = L[unc[L[:, 0]] & unc[L[:, 1]]]
    _, rl = comps(len(V), inner)
    runs = {}
    for k in np.flatnonzero(unc[L[:, 0]] ^ unc[L[:, 1]]):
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
        if len(info['pieces']) >= 2:
            events.append(dict(kind='gap', length=float(inner_len[r] + info['blen']), pieces=frozenset(info['pieces']), vs=np.asarray(members[r])))
    parent = list(range(n_comp))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    out = []
    for ev in sorted(events, key=lambda e: e['length']):
        roots = {find(p) for p in ev['pieces']}
        joins = len(roots) - 1
        root = roots.pop()
        for r_ in roots:
            parent[r_] = root
        vs = ev['vs']
        row = dict(kind=ev['kind'], length=ev['length'], joins=joins, gen=float(np.median(gen[vs])), rad=float(np.median(rad[vs])),
                   at_junction=bool(np.min(junc_d[vs]) <= JUNCTION_MM))
        if evidence is not None and ev['kind'] == 'gap':
            row['evidence'] = evidence(V[vs])
        if keep:  # geometry for figures (scripts/d1_examples_20261202.py)
            row.update(vs=vs, piece_ids=sorted(ev['pieces']), mid=V[vs[np.argmin(np.linalg.norm(V[vs] - V[vs].mean(0), axis=1))]])
        out.append(row)
    share = float(ontree.max() / ontree.sum()) if ontree.sum() else 0.0
    if keep:
        return dict(events=out, cov=cov, lab=lab, ps=ps, pl=pl)
    return dict(pieces=len(has_edges), off_tree_pieces=int(sum(p['on_tree'] == 0 for p in pieces)), size_classes=dict(size),
                largest_share=share, on_tree_mm=float(ontree.sum()), total_mm=float(total.sum()), events=out, piece_list=pieces)


def false_positives(graph, G, vol):
    n_comp, lab, ps, pl, eid = samples(graph)
    d = G['tree'].query(ps)[0]
    off = d > TOL
    vox = np.clip(np.rint(ps @ G['Ainv'].T).astype(int), 0, np.asarray(vol['ct'].shape) - 1)

    def cube_max(arr, v, r):
        out = np.empty(len(v), arr.dtype)
        for n, (x, y, z) in enumerate(v):
            out[n] = arr[max(0, x - r):x + r + 1, max(0, y - r):y + r + 1, max(0, z - r):z + r + 1].max()
        return out
    ct_max = cube_max(vol['ct'], vox, 1).astype(float)
    tp = ~off
    rng = np.random.default_rng(261202)
    tp_idx = np.flatnonzero(tp)
    tp_sub = tp_idx if len(tp_idx) <= 3000 else rng.choice(tp_idx, 3000, replace=False)
    bright_t = float(np.percentile(ct_max[tp], 10)) if tp.any() else np.inf
    tp_tube = float(np.mean(tube_test(vol['ctc'], vox[tp_sub]))) if len(tp_sub) else None
    fi = np.flatnonzero(off)
    res = dict(samples=int(len(ps)), fp_samples=int(len(fi)), fp_mm=float(len(fi) * STEP), total_mm=float(len(ps) * STEP),
               bright_threshold_hu=bright_t, tp_tube_rate=tp_tube, tp_ct_median=float(np.median(ct_max[tp])) if tp.any() else None)
    if not len(fi):
        res['classes_mm'] = {}
        return res
    inside = vol['seg'][vox[fi, 0], vox[fi, 1], vox[fi, 2]] > 0
    near = cube_max(vol['seg'], vox[fi], MASK_NEAR_VOX) > 0
    bright = ct_max[fi] >= bright_t
    tube = tube_test(vol['ctc'], vox[fi])
    mp_ = vol['map'][vox[fi, 0], vox[fi, 1], vox[fi, 2]] / 255.0 if vol['map'] is not None else np.full(len(fi), np.nan)
    cls = np.where(inside, 'inside artery mask', np.where(near, 'next to artery mask (<= 2 mm)', np.where(
        bright & tube, 'vessel-like elsewhere (bright tube)', np.where(bright, 'bright, not tube-shaped', np.where(
            ct_max[fi] < -500, 'dark (lung / airway)', 'other (soft tissue)')))))
    res['classes_mm'] = {k: float(v * STEP) for k, v in Counter(cls.tolist()).items()}
    res['fp_tube_rate'] = float(tube.mean())
    res['fp_bright_rate'] = float(bright.mean())
    res['fp_ct_median'] = float(np.median(ct_max[fi]))
    res['fp_dist_mm_median'] = float(np.median(d[fi]))
    res['fp_map_median'] = float(np.nanmedian(mp_)) if np.isfinite(mp_).any() else None
    res['tp_map_median'] = float(np.median(vol['map'][vox[tp, 0], vox[tp, 1], vox[tp, 2]] / 255.0)) if vol['map'] is not None and tp.any() else None
    # runs along edges (consecutive off-tree samples of one edge), by length
    runs = []
    k = 0
    while k < len(fi):
        j = k
        while j + 1 < len(fi) and fi[j + 1] == fi[j] + 1 and eid[fi[j + 1]] == eid[fi[k]]:
            j += 1
        runs.append((j - k + 1) * STEP)
        k = j + 1
    res['runs'] = dict(n=len(runs), median_mm=float(np.median(runs)), over_10mm=int(sum(r > 10 for r in runs)), mm_in_runs_over_10mm=float(sum(r for r in runs if r > 10)))
    return res


def one(patient):
    a = CTX['a']
    gt, tree, A = M.gt_of(patient)
    V, L = sample_graph(*gt)
    seg = np.linalg.norm(V[L[:, 0]] - V[L[:, 1]], axis=1)
    T = CTX['targets'][patient]
    tpos, trad, tgen, tdepth, n_roots = tree_info(T, A)
    nn = cKDTree(tpos).query(V)[1]
    deg = Counter(L.ravel().tolist())
    gt_nodes, gt_edges = gt
    gdeg = Counter([u for u, _, _ in gt_edges] + [v for _, v, _ in gt_edges])
    junctions = np.asarray([gt_nodes[k] for k, c in gdeg.items() if c >= 3]).reshape(-1, 3)
    junc_d = cKDTree(junctions).query(V)[0] if len(junctions) else np.full(len(V), np.inf)
    G = dict(V=V, L=L, seg=seg, rad=trad[nn], gen=tgen[nn], depth=tdepth[nn], junc_d=junc_d, tree=tree, Ainv=np.linalg.inv(A))
    src = CTX['source_root']
    ct = np.asarray(nib.load(str(src / 'raw' / f'{patient}.nii.gz')).dataobj)
    vol = dict(ct=ct, ctc=np.clip(ct, -1000, 700).astype(np.float32), seg=np.asarray(nib.load(str(src / 'seg' / f'{patient}.nii.gz')).dataobj))
    with np.load(a.d1 / f'{patient}-centreline.npz') as z:
        vol['map'] = z['prob_u8']
    t, e = CTX['chosen']
    doc = pickle.loads((a.d1 / f'{patient}.pkl').read_bytes())['per_threshold'][t]
    rej = doc['traced'] & (doc['scores'] < e)
    short = ~doc['traced'] & (doc['scores'] >= e)
    trees = {k: cKDTree(np.concatenate([S.densify(np.asarray(c, float), 0.5) for c in doc['curves_mm'][m]])) if m.any() else None
             for k, m in (('rejected', rej), ('shortcut', short))}
    Ainv = np.linalg.inv(A)

    def evidence(pts):
        for k in ('rejected', 'shortcut'):
            if trees[k] is not None and np.mean(np.isfinite(trees[k].query(pts, distance_upper_bound=TOL)[0])) >= 0.5:
                return k
        v = np.clip(np.rint(pts @ Ainv.T).astype(int), 0, np.asarray(vol['map'].shape) - 1)
        p = vol['map'][v[:, 0], v[:, 1], v[:, 2]] / 255.0
        return 'map' if np.mean(p >= 0.5) >= 0.5 else 'weak map' if np.mean(p >= 0.25) >= 0.5 else 'none'
    graphs = dict(current=M.graph_baseline(a.rows, patient, *M.CURRENT, {}),
                  d1=M.graph_d1(a.d1, patient, t, e, {}, traced_only=True))
    res = dict(patient=patient, gt_mm=float(seg.sum()), gt_roots=n_roots, gt_generation_max=int(tgen.max()),
               gt_generation_quartiles=np.percentile(G['gen'], [25, 50, 75]).tolist())
    for name, graph in graphs.items():
        res[name] = dict(pieces=pieces_and_breaks(graph, G, evidence if name == 'd1' else None), fp=false_positives(graph, G, vol))
        r = res[name]
        print(f"{patient} {name}: {r['pieces']['pieces']} pieces ({r['pieces']['off_tree_pieces']} off-tree), largest {r['pieces']['largest_share']:.3f}; "
              f"FP {r['fp']['fp_mm']:.0f} of {r['fp']['total_mm']:.0f} mm: {json.dumps(r['fp'].get('classes_mm'))}; TP tube rate {r['fp']['tp_tube_rate']}", flush=True)
    for name in graphs:
        for ev in res[name]['pieces']['events']:
            ev.pop('pieces', None)
    return patient, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--select', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    sel = json.loads(a.select.read_text())
    assert sel['arm'] == 'd1_traced'
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    d = pickle.loads(a.trx.read_bytes())
    targets = {f'{i:06d}': t for i, t in zip(d['ids'], d['targets'])}
    meta = S.load_meta(a.rows / 'overlap')
    patients = sorted(meta)[:a.subjects] if a.subjects else sorted(meta)
    M.CTX.update(source_root=source_root, meta={str(a.rows): meta})
    CTX.update(a=a, source_root=source_root, targets=targets, chosen=tuple(sel['chosen']))
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(patients))) as pool:
        per = dict(pool.map(one, patients))
    summary = {}
    for name in ('current', 'd1'):
        P = [per[p][name]['pieces'] for p in patients]
        Fp = [per[p][name]['fp'] for p in patients]
        ev = [e for p in P for e in p['events']]
        cls = Counter()
        for f in Fp:
            cls.update(f.get('classes_mm', {}))
        size = Counter()
        for p in P:
            size.update(p['size_classes'])
        by_bin = Counter()
        for e in ev:
            if e['kind'] == 'touch':
                by_bin['touch'] += e['joins']
            else:
                j = int(np.searchsorted(BINS, e['length'], side='right')) - 1
                by_bin[f'gap {BINS[j]:g}-{BINS[j + 1]:g} mm'] += e['joins']
        gens = [e['gen'] for e in ev if e['joins']]
        n = len(patients)
        summary[name] = dict(
            pieces_per_volume=float(np.mean([p['pieces'] for p in P])), off_tree_pieces_per_volume=float(np.mean([p['off_tree_pieces'] for p in P])),
            size_classes_per_volume={k: v / n for k, v in sorted(size.items())}, largest_share=float(np.mean([p['largest_share'] for p in P])),
            joins_per_volume_by_break={k: v / n for k, v in sorted(by_bin.items())},
            joins_at_junction_share=float(np.mean([e['at_junction'] for e in ev if e['joins']])) if gens else None,
            break_generation_quartiles=np.percentile(gens, [25, 50, 75]).tolist() if gens else None,
            gt_generation_quartiles=np.mean([per[p]['gt_generation_quartiles'] for p in patients], axis=0).tolist(),
            break_radius_median=float(np.median([e['rad'] for e in ev if e['joins']])) if gens else None,
            fp_mm_per_volume=float(np.mean([f['fp_mm'] for f in Fp])), total_mm_per_volume=float(np.mean([f['total_mm'] for f in Fp])),
            fp_classes_mm_per_volume={k: v / n for k, v in cls.most_common()},
            fp_tube_rate=float(np.mean([f['fp_tube_rate'] for f in Fp if 'fp_tube_rate' in f])), tp_tube_rate=float(np.mean([f['tp_tube_rate'] for f in Fp])),
            fp_bright_rate=float(np.mean([f['fp_bright_rate'] for f in Fp if 'fp_bright_rate' in f])),
            fp_map_median=float(np.mean([f['fp_map_median'] for f in Fp if f.get('fp_map_median') is not None])),
            tp_map_median=float(np.mean([f['tp_map_median'] for f in Fp if f.get('tp_map_median') is not None])))
        if name == 'd1':
            evc = Counter()
            for e in ev:
                if e['kind'] == 'gap':
                    evc[e['evidence']] += e['joins']
            summary[name]['gap_joins_by_evidence_per_volume'] = {k: v / n for k, v in evc.most_common()}
    out = dict(definition=__doc__, chosen=list(CTX['chosen']), patients=patients, summary=summary, per_volume=per)
    a.out.write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(json.dumps(summary, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()
