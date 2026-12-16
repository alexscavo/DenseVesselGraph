#!/usr/bin/env python3
"""Example figures for the PARSE comparison page (2 Dec 2026, CPU; user: show an example as PNG, and how Direction 1
works). One validation volume (000261, the page's default view); every example is picked by a stated RULE, not by
eye; nothing is tuned. The patch model is frozen (run on two 64^3 windows on CPU for the explainer only).

Figures (PNG, labels kept out of the images; the page carries titles, captions and legend):
  break_<k>_{ct,ov}.png  where Direction 1 breaks. Rule: Direction 1 gaps within 3 mm of a GT bifurcation, per evidence
                 class ('map' = the averaged centreline map shows the vessel but no candidate pair covers it;
                 'rejected' = a traced candidate the edge head scored below the threshold); in each class the gap whose
                 length is closest to the class median.
  fp_<k>_{ct,ov}.png     Direction 1 false positives (> 1.5 mm from the GT). Rule: the longest off-tree run that continues
                 a correct branch past a GT end ('end'), and the longest whole off-tree edge whose samples are mostly
                 bright tube-shaped structures away from the artery mask ('tube').
  how_<n>.png    Direction 1 step by step. Rule: among the current stitcher's breaks (touch or gap <= 10 mm) within 1 mm of
                 a core plane (a patch seam), where every GT sample within 6 mm is covered by ONE Direction 1 piece, the
                 one with the most GT length covered by Direction 1 in its crop.
Each figure: a 48 mm square crop, maximum-intensity projection of a 12 mm slab across the axis along which the shown
structure is thinnest; CT window [-1000, 700] HU; overlays drawn only where they lie inside the slab.
Writes the PNGs and examples.json (what each panel shows, picked events, numbers for the captions) to --out.
usage: d1_examples_20261202.py --rows DIR --d1 DIR --select JSON --trx PKL --out DIR [--patient 000261]
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import d1_diagnosis_20261202 as DG  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import direction1_volume_decode_20261202 as D1  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from diagnose_volume_breaks_20261130 import sample_graph, seam_dist  # noqa: E402
from metrics.representation_geometry import sample_polyline_by_arclength  # noqa: E402

HALF, SLAB, PX = 48, 12, 4          # crop half-size (voxels, 24 mm), slab half-thickness (voxels, 6 mm), pixels per voxel
BLUE, AQUA, INK, GT_GREY, INK2 = '#338ced', '#00a888', '#efefef', '#9c9c9c', '#666666'   # dark-surface steps (validated)
SEQ = LinearSegmentedColormap.from_list('blue', ['#191919', '#0f4a96', '#257de0', '#84b9f3', '#cce3fd'])
SIZE = 64


class Frame:
    """A crop centred on a voxel, projected along one axis over a slab."""

    def __init__(self, centre_vox, axis, shape):
        self.c = np.rint(centre_vox).astype(int)
        self.ax = axis
        self.uv = [k for k in range(3) if k != axis]
        self.lo = self.c - HALF
        self.lo[axis] = self.c[axis] - SLAB
        self.hi = self.c + HALF
        self.hi[axis] = self.c[axis] + SLAB + 1
        self.shape = np.asarray(shape)

    def crop(self, vol, fill=0):
        out = np.full(tuple(self.hi - self.lo), fill, dtype=vol.dtype)
        a, b = np.maximum(self.lo, 0), np.minimum(self.hi, self.shape)
        out[tuple(slice(x - l, y - l) for x, y, l in zip(a, b, self.lo))] = vol[tuple(slice(x, y) for x, y in zip(a, b))]
        return out

    def mip(self, vol, fill=0):
        return self.crop(vol, fill).max(axis=self.ax)

    def project(self, vox):
        """(N,2) display coordinates (u, v) and an in-slab mask."""
        rel = vox - self.lo
        ins = (rel[:, self.ax] >= 0) & (rel[:, self.ax] < self.hi[self.ax] - self.lo[self.ax])
        return rel[:, self.uv], ins


def thin_axis(pts_vox):
    """Coordinate axis most aligned with the smallest principal direction of the points (the view looks along it)."""
    if len(pts_vox) < 3:
        return 1
    w, v = np.linalg.eigh(np.cov((pts_vox - pts_vox.mean(0)).T))
    return int(np.argmax(np.abs(v[:, 0])))


def canvas(img2d, cmap, vmin, vmax):
    h, w = img2d.shape[1], img2d.shape[0]  # display u horizontally, v vertically
    fig = plt.figure(figsize=(w * PX / 100, h * PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img2d.T, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='bilinear', extent=(-0.5, w - 0.5, -0.5, h - 0.5))
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(-0.5, h - 0.5)
    ax.axis('off')
    return fig, ax


def lines(ax, fr, polys_vox, color, lw, ls='-', alpha=1.0, z=3):
    """Draw the parts of each polyline inside the slab as continuous paths (so dash patterns run along the curve);
    returns how many points fell inside the crop (0 = nothing visible)."""
    runs, seen = [], 0
    for p in polys_vox:
        p = np.asarray(p, float)
        uv, ins = fr.project(p)
        inside = ins & np.all((uv >= -0.5) & (uv <= 2 * HALF - 0.5), axis=1)
        seen += int(inside.sum())
        k = 0
        while k < len(p):
            if not ins[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(p) and ins[j + 1]:
                j += 1
            if j > k:
                runs.append(uv[k:j + 1])
            k = j + 1
    if runs:
        ax.add_collection(LineCollection(runs, colors=color, linewidths=lw, linestyles=ls, alpha=alpha, zorder=z, capstyle='round'))
    return seen


def points(ax, fr, pts_vox, **kw):
    if not len(pts_vox):
        return
    uv, ins = fr.project(np.asarray(pts_vox, float))
    if ins.any():
        ax.scatter(uv[ins, 0], uv[ins, 1], **kw)


def save(fig, path):
    fig.savefig(path, dpi=100, facecolor='#191919')
    plt.close(fig)


def mm2vox(polys_mm, Ainv):
    return [np.asarray(p, float) @ Ainv.T for p in polys_mm]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--select', type=Path, required=True)
    ap.add_argument('--trx', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--patient', default='000261')
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--run', default='traced_unet_wide_long_r1128')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(__import__('os').environ.get('SLURM_CPUS_PER_TASK', '1')))
    p = a.patient
    sel = json.loads(a.select.read_text())
    t, e = sel['chosen']
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    src = Path(gen['source_root'])
    meta = S.load_meta(a.rows / 'overlap')
    M.CTX.update(source_root=src, meta={str(a.rows): meta})
    info = dict(patient=p, operating_point=dict(node=t, edge=e))
    # ---------------------------------------------------------------- data
    gt, tree, A = M.gt_of(p)
    Ainv = np.linalg.inv(A)
    V, L = sample_graph(*gt)
    seg_len = np.linalg.norm(V[L[:, 0]] - V[L[:, 1]], axis=1)
    trx = pickle.loads(a.trx.read_bytes())
    Tt = dict(zip([f'{i:06d}' for i in trx['ids']], trx['targets']))[p]
    tpos, trad, tgen, tdepth, _ = DG.tree_info(Tt, A)
    nn = cKDTree(tpos).query(V)[1]
    gdeg = Counter([u for u, _, _ in gt[1]] + [v for _, v, _ in gt[1]])
    junctions = np.asarray([gt[0][k] for k, c in gdeg.items() if c >= 3]).reshape(-1, 3)
    junc_d = cKDTree(junctions).query(V)[0]
    G = dict(V=V, L=L, seg=seg_len, rad=trad[nn], gen=tgen[nn], depth=tdepth[nn], junc_d=junc_d, tree=tree, Ainv=Ainv)
    raw = nib.load(str(src / 'raw' / f'{p}.nii.gz'))
    ct = np.asarray(raw.dataobj)
    ctc = np.clip(ct, -1000, 700).astype(np.float32)
    seg = np.asarray(nib.load(str(src / 'seg' / f'{p}.nii.gz')).dataobj)
    with np.load(a.d1 / f'{p}-centreline.npz') as z:
        cmap_u8 = z['prob_u8']
    doc = pickle.loads((a.d1 / f'{p}.pkl').read_bytes())['per_threshold'][t]
    nodes_vox = doc['nodes_mm'] @ Ainv.T
    d1g = M.graph_d1(a.d1, p, t, e, {}, traced_only=True)
    cur = M.graph_baseline(a.rows, p, *M.CURRENT, {})
    gt_polys = mm2vox([pl for _, _, pl in gt[1]], Ainv)
    d1_polys = mm2vox([pl for _, _, pl in d1g[1]], Ainv)
    cur_polys = mm2vox([pl for _, _, pl in cur[1]], Ainv)
    rej = doc['traced'] & (doc['scores'] < e)
    short = ~doc['traced'] & (doc['scores'] >= e)
    ctrees = {k: cKDTree(np.concatenate([S.densify(np.asarray(c, float), 0.5) for c in doc['curves_mm'][m]])) for k, m in (('rejected', rej), ('shortcut', short)) if m.any()}

    def evidence(pts):
        for k in ('rejected', 'shortcut'):
            if k in ctrees and np.mean(np.isfinite(ctrees[k].query(pts, distance_upper_bound=DG.TOL)[0])) >= 0.5:
                return k
        v = np.clip(np.rint(pts @ Ainv.T).astype(int), 0, np.asarray(cmap_u8.shape) - 1)
        q = cmap_u8[v[:, 0], v[:, 1], v[:, 2]] / 255.0
        return 'map' if np.mean(q >= 0.5) >= 0.5 else 'weak map' if np.mean(q >= 0.25) >= 0.5 else 'none'

    def ct_panel(fr, path):
        fig, ax = canvas(fr.mip(ctc, -1000), 'gray', -1000, 700)
        save(fig, path)

    def dim_ct(fr):
        return canvas(fr.mip(ctc, -1000), LinearSegmentedColormap.from_list('dim', ['#000000', '#5a5a5a']), -1000, 700)

    # ---------------------------------------------------------------- 1. breaks
    br = DG.pieces_and_breaks(d1g, G, evidence, keep=True)
    lab_piece = br['lab']
    d1_piece_of_edge = [lab_piece[u] for u, _, _ in d1g[1]]
    picked = []
    for cls in ('map', 'rejected'):
        evs = [x for x in br['events'] if x['kind'] == 'gap' and x['joins'] and x['at_junction'] and x.get('evidence') == cls]
        if not evs:
            continue
        med = np.median([x['length'] for x in evs])
        x = min(evs, key=lambda r: abs(r['length'] - med))
        picked.append((cls, x, len(evs)))
    info['breaks'] = []
    for k, (cls, x, n_cls) in enumerate(picked):
        vs = x['vs']
        near_pts = np.concatenate([V[vs], br['ps'][np.isin(br['pl'], x['piece_ids'])]]) @ Ainv.T
        near_pts = near_pts[np.linalg.norm(near_pts - x['mid'] @ Ainv.T, axis=1) < HALF]
        fr = Frame(x['mid'] @ Ainv.T, thin_axis(near_pts), ct.shape)
        ct_panel(fr, a.out / f'break_{k}_ct.png')
        fig, ax = dim_ct(fr)
        lines(ax, fr, gt_polys, GT_GREY, 1.3, ls=(0, (1, 2.5)), z=2)
        pa, pb = x['piece_ids'][:2]
        others = [pl for pl, c in zip(d1_polys, d1_piece_of_edge) if c not in (pa, pb)]
        shown_others = lines(ax, fr, others, BLUE, 1.6, alpha=0.45)
        lines(ax, fr, [pl for pl, c in zip(d1_polys, d1_piece_of_edge) if c == pa], BLUE, 2.4)
        lines(ax, fr, [pl for pl, c in zip(d1_polys, d1_piece_of_edge) if c == pb], AQUA, 2.4)
        nd = d1g[0] @ Ainv.T
        points(ax, fr, nd[lab_piece[:len(nd)] == pa], s=34, c=BLUE, edgecolors='#191919', linewidths=1.5, zorder=5, marker='o')
        points(ax, fr, nd[lab_piece[:len(nd)] == pb], s=34, c=AQUA, edgecolors='#191919', linewidths=1.5, zorder=5, marker='s')
        jn = junctions[cKDTree(V[vs]).query(junctions)[0] <= 3.0] @ Ainv.T
        juv, jin = fr.project(jn)
        jin &= np.all((juv >= 0) & (juv <= 2 * HALF - 1), axis=1)
        points(ax, fr, jn[jin], s=170, facecolors='none', edgecolors=INK, linewidths=2.0, zorder=6)
        if cls == 'rejected':
            cand = [c @ Ainv.T for c, m, s in zip(doc['curves_mm'], rej, doc['scores']) if m and
                    np.min(np.linalg.norm(c - x['mid'], axis=1)) <= 6]
            lines(ax, fr, cand, INK, 2.0, ls=(0, (3, 2)), z=4)
            sc = [float(s) for c, m, s in zip(doc['curves_mm'], rej, doc['scores']) if m and np.min(np.linalg.norm(c - x['mid'], axis=1)) <= 6]
        else:
            sc = []
        save(fig, a.out / f'break_{k}_ov.png')
        info['breaks'].append(dict(kind=cls, gaps_of_this_kind=n_cls, gap_mm=round(x['length'], 1), generation=x['gen'], view_axis=fr.ax,
                                   visible=dict(other_pieces=shown_others > 0, bifurcation_rings=int(jin.sum()), rejected_candidate=bool(sc)),
                                   rejected_scores=sorted(round(s, 3) for s in sc)))
    # ---------------------------------------------------------------- 2. false positives
    runs = []
    bright_t = None
    on_pts = []
    for k_e, (u, v, poly) in enumerate(d1g[1]):
        q = sample_polyline_by_arclength(np.asarray(poly, float), 0.5)
        off = tree.query(q)[0] > 1.5
        on_pts.append(q[~off])
        i = 0
        while i < len(q):
            if not off[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(q) and off[j + 1]:
                j += 1
            attached = (i > 0 and not off[i - 1]) or (j < len(q) - 1 and not off[j + 1])
            runs.append(dict(edge=k_e, pts=q[i:j + 1], attached=attached, open_end=(i == 0 or j == len(q) - 1),
                             anchor=q[i - 1] if (i > 0 and not off[i - 1]) else (q[j + 1] if j < len(q) - 1 and not off[j + 1] else None)))
            i = j + 1
    on_pts = np.concatenate(on_pts)
    vox_on = np.clip(np.rint(on_pts @ Ainv.T).astype(int), 0, np.asarray(ct.shape) - 1)
    ct_on = np.asarray([ct[max(0, x - 1):x + 2, max(0, y - 1):y + 2, max(0, z - 1):z + 2].max() for x, y, z in vox_on], float)
    bright_t = float(np.percentile(ct_on, 10))
    ends = np.asarray([gt[0][k] for k, c in gdeg.items() if c == 1]).reshape(-1, 3)
    et = cKDTree(ends)
    for r in runs:
        r['length'] = 0.5 * len(r['pts'])
        r['past_end'] = bool(r['attached'] and r['open_end'] and r['anchor'] is not None and et.query(r['anchor'])[0] <= 3.0)
    end_runs = [r for r in runs if r['past_end']]
    whole = [r for r in runs if not r['attached'] and r['length'] >= 5]
    tube_runs = []
    for r in sorted(whole, key=lambda r: -r['length'])[:40]:
        vx = np.clip(np.rint(r['pts'] @ Ainv.T).astype(int), 0, np.asarray(ct.shape) - 1)
        mx = np.asarray([ct[max(0, x - 1):x + 2, max(0, y - 1):y + 2, max(0, z - 1):z + 2].max() for x, y, z in vx], float)
        near = np.asarray([seg[max(0, x - 4):x + 5, max(0, y - 4):y + 5, max(0, z - 4):z + 5].max() for x, y, z in vx]) > 0
        tube = DG.tube_test(ctc, vx)
        if np.mean(~near & (mx >= bright_t) & tube) > 0.5:
            r['tube_share'] = float(np.mean(tube))
            r['ct_median'] = float(np.median(mx))
            tube_runs.append(r)
    info['false_positives'] = []
    for k, (name, pool) in enumerate((('end', end_runs), ('tube', tube_runs))):
        if not pool:
            continue
        r = max(pool, key=lambda r: r['length'])
        vx = np.clip(np.rint(r['pts'] @ Ainv.T).astype(int), 0, np.asarray(ct.shape) - 1)
        mx = np.asarray([ct[max(0, q0 - 1):q0 + 2, max(0, q1 - 1):q1 + 2, max(0, q2 - 1):q2 + 2].max() for q0, q1, q2 in vx], float)
        r['tube_share'] = float(np.mean(DG.tube_test(ctc, vx)))
        r['ct_median'] = float(np.median(mx))
        r['bright_share'] = float(np.mean(mx >= bright_t))
        r['inside_mask_share'] = float(np.mean(seg[vx[:, 0], vx[:, 1], vx[:, 2]] > 0))
        r['map_median'] = float(np.median(cmap_u8[vx[:, 0], vx[:, 1], vx[:, 2]] / 255.0))
        pv = r['pts'] @ Ainv.T
        fr = Frame(pv.mean(0), thin_axis(pv), ct.shape)
        ct_panel(fr, a.out / f'fp_{k}_ct.png')
        fig, ax = dim_ct(fr)
        mask2d = fr.mip(seg, 0)
        ax.contour(np.arange(mask2d.shape[0]), np.arange(mask2d.shape[1]), mask2d.T.astype(float), levels=[0.5], colors=[INK2], linewidths=1.0, zorder=2)
        lines(ax, fr, gt_polys, GT_GREY, 1.3, ls=(0, (1, 2.5)), z=2)
        # every Direction 1 edge split into on-tree (blue) and off-tree (ink) segments
        on_s, off_s = [], []
        for _, _, poly in d1g[1]:
            q = sample_polyline_by_arclength(np.asarray(poly, float), 0.5)
            off = tree.query(q)[0] > 1.5
            qv = q @ Ainv.T
            for j in range(len(q) - 1):
                (off_s if (off[j] or off[j + 1]) else on_s).append(qv[j:j + 2])
        lines(ax, fr, on_s, BLUE, 2.0)
        lines(ax, fr, off_s, INK, 2.2, z=4)
        save(fig, a.out / f'fp_{k}_ov.png')
        info['false_positives'].append(dict(kind=name, candidates=len(pool), run_mm=r['length'], view_axis=fr.ax,
                                            tube_share=r['tube_share'], ct_median_hu=r['ct_median'], bright_share=r['bright_share'],
                                            inside_mask_share=r['inside_mask_share'], map_median=r['map_median'], bright_threshold_hu=bright_t))
    # ---------------------------------------------------------------- 3. how Direction 1 works
    cb = DG.pieces_and_breaks(cur, G, None, keep=True)
    starts = meta[p]['starts']
    planes = [[(s[k] + SIZE + s[k + 1]) / 2 for k in range(len(s) - 1)] for s in starts]
    spacing = np.abs(np.diag(A))
    cand = []
    d1cov = br['cov']
    gt_tree_v = cKDTree(V)
    for x in cb['events']:
        if not x['joins'] or x['length'] > 10:
            continue
        if seam_dist(x['mid'][None], Ainv, planes, spacing)[0] > 1.0:
            continue
        near = gt_tree_v.query_ball_point(x['mid'], 6.0)
        ids = set(d1cov[near].tolist())
        if len(ids) != 1 or -1 in ids:
            continue
        box = np.all(np.abs(V - x['mid']) <= HALF * 0.5, axis=1)
        cand.append((float(np.sum(d1cov[box] >= 0)), x))
    if not cand:
        raise SystemExit('no seam break of the current stitcher repaired by Direction 1 in this volume')
    _, x = max(cand, key=lambda r: r[0])
    mv = x['mid'] @ Ainv.T
    # the seam: the core plane nearest to the point, its axis k; windows A (core below) and B (core above)
    best = None
    for k in range(3):
        for pl in planes[k]:
            d = abs(mv[k] - pl)
            if best is None or d < best[0]:
                best = (d, k, pl)
    _, ks, plane = best
    bounds = S.core_bounds(starts)
    win = []
    for side in (0, 1):
        st = []
        for k in range(3):
            if k == ks:
                st.append(next(s for s in starts[k] if abs(bounds[k][s][1 - side] - plane) < 1e-6))
            else:
                st.append(next(s for s in starts[k] if bounds[k][s][0] <= mv[k] < bounds[k][s][1]))
        win.append(np.asarray(st))
    axes_ok = [k for k in range(3) if k != ks]
    pts_here = np.concatenate([pl for pl in d1_polys if np.min(np.linalg.norm(pl - mv, axis=1)) < HALF])
    sub = pts_here[np.linalg.norm(pts_here - mv, axis=1) < HALF]
    w, vecs = np.linalg.eigh(np.cov((sub - sub.mean(0)).T))
    view = max(axes_ok, key=lambda k: abs(vecs[k, 0]))
    fr = Frame(mv, view, ct.shape)
    # frozen model on the two windows (CPU, single pass), centreline probability
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32))
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location='cpu')['model'])
    model.eval()
    volume = P.normalise(raw, gen['normalization'])
    wprob = []
    for st in win:
        crop = np.ascontiguousarray(volume[st[0]:st[0] + SIZE, st[1]:st[1] + SIZE, st[2]:st[2] + SIZE])
        with torch.no_grad():
            out = model.forward_image(torch.from_numpy(crop).float()[None, None] - P.FOREGROUND_MEAN)
        full = np.zeros(ct.shape, np.float32)
        full[st[0]:st[0] + SIZE, st[1]:st[1] + SIZE, st[2]:st[2] + SIZE] = torch.sigmoid(out[0, 4]).numpy()
        wprob.append(full)
    avg = cmap_u8.astype(np.float32) / 255.0
    # geodesic regions of the Direction 1 nodes on the averaged map, in the crop plus a margin (seeds = saved nodes)
    mg = 24
    lo = np.maximum(fr.lo - mg, 0)
    hi = np.minimum(fr.hi + mg, np.asarray(ct.shape))
    lo[view], hi[view] = max(fr.lo[view] - mg, 0), min(fr.hi[view] + mg, ct.shape[view])
    sub_map = torch.from_numpy(np.ascontiguousarray(avg[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]))
    inn = np.all((nodes_vox >= lo) & (nodes_vox < hi), axis=1)
    seeds = torch.from_numpy((nodes_vox[inn] - lo).astype(np.float32))
    blo, m_, dist_, label_, weight_, _ = D1.regions(sub_map, seeds)
    lab3 = np.full(sub_map.shape, -1.0, np.float32)
    bb = tuple(slice(int(b0), int(b0) + s) for b0, s in zip(blo, label_.shape))
    lab3[bb] = label_.numpy()
    edge = np.zeros(lab3.shape, bool)
    for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        a1 = lab3[:lab3.shape[0] - o[0], :lab3.shape[1] - o[1], :lab3.shape[2] - o[2]]
        a2 = lab3[o[0]:, o[1]:, o[2]:]
        diff = (a1 >= 0) & (a2 >= 0) & (a1 != a2)
        edge[:lab3.shape[0] - o[0], :lab3.shape[1] - o[1], :lab3.shape[2] - o[2]] |= diff
    region_edge = np.zeros(ct.shape, bool)
    region_edge[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = edge

    def seam_and_windows(ax, which=(0, 1), seam=True):
        for n in which:
            st = win[n]
            uv0 = st[fr.uv] - fr.lo[fr.uv]
            ax.add_patch(plt.Rectangle(uv0 - 0.5, SIZE, SIZE, fill=False, edgecolor=(BLUE, AQUA)[n], linewidth=1.8, zorder=6))
        if seam:
            j = fr.uv.index(ks)
            c0 = plane - 0.5 - fr.lo[ks]
            if j == 0:
                ax.axvline(c0, color=INK, linestyle=(0, (5, 4)), linewidth=1.4, zorder=6)
            else:
                ax.axhline(c0, color=INK, linestyle=(0, (5, 4)), linewidth=1.4, zorder=6)

    ct_panel(fr, a.out / 'how_0_ct.png')
    fig, ax = dim_ct(fr)
    seam_and_windows(ax)
    save(fig, a.out / 'how_1_windows.png')
    for n in (0, 1):
        fig, ax = canvas(fr.mip(wprob[n], 0), SEQ, 0, 1)
        seam_and_windows(ax, which=(n,))
        save(fig, a.out / f'how_{2 + n}_window{"AB"[n]}.png')
    fig, ax = canvas(fr.mip(avg, 0), SEQ, 0, 1)
    seam_and_windows(ax, which=())
    save(fig, a.out / 'how_4_average.png')
    # territories: each pixel shows the region of the most vessel-like voxel of its column in the slab; touching
    # regions get different shades (greedy 3-colouring of the region adjacency: the shades mark borders, not identity)
    adj = {}
    for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        a1 = lab3[:lab3.shape[0] - o[0], :lab3.shape[1] - o[1], :lab3.shape[2] - o[2]]
        a2 = lab3[o[0]:, o[1]:, o[2]:]
        dm = (a1 >= 0) & (a2 >= 0) & (a1 != a2)
        for x_, y_ in set(zip(a1[dm].astype(int).tolist(), a2[dm].astype(int).tolist())):
            adj.setdefault(x_, set()).add(y_)
            adj.setdefault(y_, set()).add(x_)
    shade = {}
    for r_ in sorted(set(np.unique(lab3[lab3 >= 0]).astype(int).tolist())):
        used = {shade.get(q) for q in adj.get(r_, ())}
        shade[r_] = next((c_ for c_ in range(3) if c_ not in used), r_ % 3)
    lab_full = np.full(ct.shape, -1, np.int32)
    lab_full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = lab3.astype(np.int32)
    lc, pc = fr.crop(lab_full, -1), fr.crop(avg, 0.0)
    k_ = np.expand_dims(pc.argmax(axis=fr.ax), fr.ax)
    lab2 = np.take_along_axis(lc, k_, axis=fr.ax).squeeze(fr.ax)
    vis = np.take_along_axis(pc, k_, axis=fr.ax).squeeze(fr.ax) >= 0.5
    tones = np.asarray([matplotlib.colors.to_rgb(c_) for c_ in ('#1b64be', '#519ced', '#b6d5f8')])
    rgb = np.tile(np.asarray(matplotlib.colors.to_rgb('#191919')), lab2.shape + (1,))
    ok_ = vis & (lab2 >= 0)
    rgb[ok_] = tones[[shade.get(int(q), 0) for q in lab2[ok_]]]
    fig = plt.figure(figsize=(rgb.shape[0] * PX / 100, rgb.shape[1] * PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(np.transpose(rgb, (1, 0, 2)), origin='lower', interpolation='nearest', extent=(-0.5, rgb.shape[0] - 0.5, -0.5, rgb.shape[1] - 0.5))
    ax.set_xlim(-0.5, rgb.shape[0] - 0.5)
    ax.set_ylim(-0.5, rgb.shape[1] - 0.5)
    ax.axis('off')
    points(ax, fr, nodes_vox, s=52, c=INK, edgecolors='#191919', linewidths=1.8, zorder=5)
    save(fig, a.out / 'how_5_nodes_regions.png')
    info['regions_shades_needed'] = int(max(shade.values()) + 1) if shade else 0
    fig, ax = dim_ct(fr)
    kept_c, rej_c = [], []
    for (i, j), s, tr, c in zip(doc['pairs'], doc['scores'], doc['traced'], doc['curves_mm']):
        if not tr:
            continue
        cv = c @ Ainv.T
        uvv, ins = fr.project(cv)
        if not ins.any():
            continue
        (kept_c if s >= e else rej_c).append(cv)
    lines(ax, fr, rej_c, GT_GREY, 1.6, ls=(0, (3, 2)), z=3)
    lines(ax, fr, kept_c, BLUE, 2.2, z=4)
    points(ax, fr, nodes_vox, s=40, c=BLUE, edgecolors='#191919', linewidths=1.5, zorder=5)
    save(fig, a.out / 'how_6_scores.png')
    d1_here = int(next(iter(set(d1cov[gt_tree_v.query_ball_point(x['mid'], 6.0)].tolist()))))
    cur_lab = cb['lab']
    cur_piece_of_edge = [cur_lab[u] for u, _, _ in cur[1]]
    ca, cbp = x['piece_ids'][:2]
    for name, polys, owner, main in (('7_d1', d1_polys, d1_piece_of_edge, (d1_here,)), ('8_current', cur_polys, cur_piece_of_edge, (ca, cbp))):
        fig, ax = dim_ct(fr)
        lines(ax, fr, gt_polys, GT_GREY, 1.3, ls=(0, (1, 2.5)), z=2)
        lines(ax, fr, [pl for pl, c in zip(polys, owner) if c not in main], BLUE, 1.6, alpha=0.45, z=3)
        lines(ax, fr, [pl for pl, c in zip(polys, owner) if c == main[0]], BLUE, 2.4, z=4)
        if len(main) > 1:
            lines(ax, fr, [pl for pl, c in zip(polys, owner) if c == main[1]], AQUA, 2.4, z=4)
            seam_and_windows(ax, which=())
            points(ax, fr, x['mid'][None] @ Ainv.T, s=260, facecolors='none', edgecolors=INK, linewidths=2.0, zorder=6)
        save(fig, a.out / f'how_{name}.png')
    info['how'] = dict(centre_vox=[float(c_) for c_ in mv], plane=float(plane), regions_shades_needed=info.pop('regions_shades_needed', None), rule_candidates=len(cand), break_kind=x['kind'], break_mm=round(x['length'], 1), seam_axis=int(ks), view_axis=int(view),
                       windows=[w.tolist() for w in win],
                       nodes_in_crop=int(np.all((nodes_vox >= fr.lo - 0.5) & (nodes_vox < fr.hi - 0.5), axis=1).sum()),
                       traced_candidates_shown=len(kept_c) + len(rej_c), kept_shown=len(kept_c))
    (a.out / 'examples.json').write_text(json.dumps(info, indent=1, default=float) + '\n')
    print(json.dumps(info, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()
