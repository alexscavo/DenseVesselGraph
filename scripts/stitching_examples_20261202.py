#!/usr/bin/env python3
"""Figures for the "Stitching techniques" section of the PARSE comparison page (2 Dec 2026, CPU; user request). Same
place as the Direction 1 explainer (scripts/d1_examples_20261202.py: volume 261, the seam between windows A and B, picked
by rule there; its examples.json gives the crop), same drawing conventions; PNG, labels kept on the page.
  st_1_whole   current stitcher, input: the whole graphs of window A (blue) and B (aqua) at the run's own 0.30 / 0.80;
  st_2_cores   each graph kept only on its own side of the seam (the plane between the two cores), with the cut points
               where its edges cross it (white);
               the matched result is how_8_current.png of the explainer;
  cl_fill      centreline-guided stitcher at its training-chosen 0.20 / 0.80: the connect result (blue) and what fill
               adds from neighbouring windows (white);
  pf_1_whole   learned patch-graph fusion, input: the whole graphs of A and B at 0.20 / 0.75 (kept whole, overlapping);
  pf_2_cands   its candidates between A and B: node pairs under 2 mm (rings), a node lying on the other window's curve
               (squares), node pairs whose territories touch on the averaged map (thin lines);
  pf_3_result  the graph a perfect head would give (ground-truth decisions: merges and splices, one copy per stretch).
usage: stitching_examples_20261202.py --rows DIR --d1 DIR --examples JSON --out DIR [--patient 000261]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import centreline_stitch_20261202 as CL  # noqa: E402
import d1_examples_20261202 as DX  # noqa: E402
import patch_fusion_oracle_20261202 as PF  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from refine_features_20261130 import GTTree  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

SIZE = 64
DIM = LinearSegmentedColormap.from_list('dim', ['#000000', '#5a5a5a'])


def window_curves(row, t, e):
    """Kept edges of one patch row as (64,3) voxel polylines."""
    if row['edge_scores'] is None or not len(row['pairs']):
        return []
    keep = row['node_scores'] >= t
    st = np.asarray(row['start'], float)
    return [np.asarray(row['curves'][k], float) * SIZE + st for k, (a, b) in enumerate(row['pairs'])
            if keep[a] and keep[b] and row['edge_scores'][k] >= e]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--examples', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--patient', default='000261')
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    p = a.patient
    ex = json.loads(a.examples.read_text())['how']
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    src = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    meta = S.load_meta(a.rows / 'overlap')
    M.CTX.update(source_root=src, meta={str(a.rows): meta})
    A = np.asarray(meta[p]['A'], float)
    Ainv = np.linalg.inv(A)
    starts = meta[p]['starts']
    ct = np.asarray(nib.load(str(src / 'raw' / f'{p}.nii.gz')).dataobj)
    ctc = np.clip(ct, -1000, 700).astype(np.float32)
    fr = DX.Frame(np.asarray(ex['centre_vox']), int(ex['view_axis']), ct.shape)
    win = [tuple(int(x) for x in w) for w in ex['windows']]
    ks, plane = int(ex['seam_axis']), float(ex['plane'])
    gt, tree, _ = M.gt_of(p)
    gt_polys = DX.mm2vox([pl for _, _, pl in gt[1]], Ainv)
    a.out.mkdir(parents=True, exist_ok=True)
    info = {}

    def base():
        fig, ax = DX.canvas(fr.mip(ctc, -1000), DIM, -1000, 700)
        return fig, ax

    def frames(ax, which=(0, 1), seam=True):
        for n in which:
            uv0 = np.asarray(win[n])[fr.uv] - fr.lo[fr.uv]
            ax.add_patch(plt.Rectangle(uv0 - 0.5, SIZE, SIZE, fill=False, edgecolor=(DX.BLUE, DX.AQUA)[n], linewidth=1.8, zorder=6))
        if seam:
            c0 = plane - 0.5 - fr.lo[ks]
            (ax.axvline if fr.uv.index(ks) == 0 else ax.axhline)(c0, color=DX.INK, linestyle=(0, (5, 4)), linewidth=1.4, zorder=6)

    def rows_at(t):
        r = pickle.loads((a.rows / 'overlap' / f'{p}-node{t:g}.pkl').read_bytes())
        by = {tuple(int(x) for x in row['start']): row for row in r}
        return r, by[win[0]], by[win[1]]

    # ---------------- current stitcher
    _, ra, rb = rows_at(0.3)
    ca, cb = window_curves(ra, 0.3, 0.8), window_curves(rb, 0.3, 0.8)
    fig, ax = base()
    DX.lines(ax, fr, ca, DX.BLUE, 2.0, z=4)
    DX.lines(ax, fr, cb, DX.AQUA, 2.0, z=4)
    frames(ax)
    DX.save(fig, a.out / 'st_1_whole.png')
    bounds = S.core_bounds(starts)
    fig, ax = base()
    cuts = []
    for curves, w, col in ((ca, win[0], DX.BLUE), (cb, win[1], DX.AQUA)):
        lo = np.full(3, -np.inf)  # only the cut across the seam between A and B is shown (other planes belong to other windows)
        hi = np.full(3, np.inf)
        lo[ks], hi[ks] = bounds[ks][w[ks]]
        inside_runs = []
        for c in curves:
            q = S.densify(c, 0.25)
            ins = np.all((q >= lo) & (q < hi), axis=1)
            k = 0
            while k < len(q):
                if not ins[k]:
                    k += 1
                    continue
                j = k
                while j + 1 < len(q) and ins[j + 1]:
                    j += 1
                if j > k:
                    inside_runs.append(q[k:j + 1])
                for idx, out in ((k, k - 1), (j, j + 1)):
                    if 0 <= out < len(q):
                        cuts.append((q[idx] + q[out]) / 2)
                k = j + 1
        DX.lines(ax, fr, inside_runs, col, 2.0, z=4)
    DX.points(ax, fr, np.asarray(cuts).reshape(-1, 3), s=26, c=DX.INK, edgecolors='#191919', linewidths=1.2, zorder=6)
    frames(ax)
    DX.save(fig, a.out / 'st_2_cores.png')
    info['current'] = dict(window_edges=[len(ca), len(cb)], cut_points=len(cuts))
    # ---------------- centreline-guided: connect + fill at 0.20 / 0.80
    rows02, ra2, rb2 = rows_at(0.2)
    with np.load(a.d1 / f'{p}-centreline.npz') as z:
        prob = z['prob_u8']
    patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, 0.2, 0.8)) for r in rows02]
    out = {}
    for arm in ('connect', 'fill'):
        g, spl, st = CL.stitch(patches, starts, A, arm, prob)
        simplify(g, SS.SCALE)
        nodes, edges, _ = SS.export_graph(g, spl)
        out[arm] = DX.mm2vox([pl for _, _, pl, _ in edges], Ainv)
        info[arm] = {k: float(v) for k, v in st.items()}
    con = np.concatenate([S.densify(np.asarray(pl, float), 0.5) for pl in out['connect']])
    ct_tree = cKDTree(con)
    added = []
    for pl in out['fill']:
        q = S.densify(np.asarray(pl, float), 0.5)
        far = ct_tree.query(q)[0] > 2.0  # voxels (1 mm)
        k = 0
        while k < len(q):
            if not far[k]:
                k += 1
                continue
            j = k
            while j + 1 < len(q) and far[j + 1]:
                j += 1
            if j > k:
                added.append(q[max(0, k - 1):j + 2])
            k = j + 1
    fig, ax = base()
    DX.lines(ax, fr, gt_polys, DX.GT_GREY, 1.3, ls=(0, (1, 2.5)), z=2)
    DX.lines(ax, fr, out['connect'], DX.BLUE, 2.0, z=4)
    DX.lines(ax, fr, added, DX.INK, 2.2, z=5)
    DX.save(fig, a.out / 'cl_fill.png')
    # ---------------- learned patch-graph fusion at 0.20 / 0.75 (perfect decisions)
    PF.CTX['a'] = SimpleNamespace(fallback=10.0)
    ca2, cb2 = window_curves(ra2, 0.2, 0.75), window_curves(rb2, 0.2, 0.75)
    fig, ax = base()
    DX.lines(ax, fr, ca2, DX.BLUE, 2.0, z=4)
    DX.lines(ax, fr, cb2, DX.AQUA, 2.0, z=4)
    frames(ax, seam=False)
    DX.save(fig, a.out / 'pf_1_whole.png')
    nodes, npatch, nscore, nface, edges, grid = PF.patch_graphs(rows02, A, starts)
    regions = CL.MapRegions(prob, A)
    cand, on = PF.candidates(nodes, npatch, edges, grid, regions)
    G = GTTree(*gt)
    lab, on_lab, is_on = PF.gt_labels(nodes, npatch, edges, cand, on, G)
    starts_rows = [tuple(int(x) for x in r['start']) for r in rows02]
    ia, ib = starts_rows.index(win[0]), starts_rows.index(win[1])
    ab = {ia, ib}
    nv = nodes @ Ainv.T
    fig, ax = base()
    DX.lines(ax, fr, ca2, DX.BLUE, 1.4, alpha=0.6, z=3)
    DX.lines(ax, fr, cb2, DX.AQUA, 1.4, alpha=0.6, z=3)
    pair_ab = [(u, v, k_) for (u, v), k_ in cand.items() if {npatch[u], npatch[v]} == ab]
    touch = [np.stack([nv[u], nv[v]]) for u, v, k_ in pair_ab if k_ == 'touch']
    DX.lines(ax, fr, touch, DX.INK, 1.2, z=5)
    dups = np.asarray([(nv[u] + nv[v]) / 2 for u, v, k_ in pair_ab if k_ == 'dup']).reshape(-1, 3)
    DX.points(ax, fr, dups, s=120, facecolors='none', edgecolors=DX.INK, linewidths=1.8, zorder=6)
    ons = np.asarray([nv[u] for (u, e_, k_) in on if npatch[u] in ab and edges[e_]['patch'] in ab]).reshape(-1, 3)
    DX.points(ax, fr, ons, s=46, facecolors='none', edgecolors=DX.INK, linewidths=1.6, marker='s', zorder=6)
    DX.save(fig, a.out / 'pf_2_cands.png')
    same = [k for k, l in lab.items() if l == 'same']
    on_same = [o for o, l in zip(on, on_lab) if l]
    gres = PF.assemble(nodes, nface, edges, same, on_same, [], geom=True)
    fig, ax = base()
    DX.lines(ax, fr, gt_polys, DX.GT_GREY, 1.3, ls=(0, (1, 2.5)), z=2)
    DX.lines(ax, fr, DX.mm2vox([pl for _, _, pl in gres[1]], Ainv), DX.BLUE, 2.2, z=4)
    DX.save(fig, a.out / 'pf_3_result.png')
    info['fusion'] = dict(candidates_between_A_B={k_: sum(1 for *_, kk in pair_ab if kk == k_) for k_ in ('dup', 'touch', 'near')},
                          on_curve_between_A_B=int(len(ons)), assembly=dict(PF.INFO))
    (a.out / 'stitching_examples.json').write_text(json.dumps(info, indent=1, default=float) + '\n')
    print(json.dumps(info, indent=1, default=float), flush=True)


if __name__ == '__main__':
    main()
