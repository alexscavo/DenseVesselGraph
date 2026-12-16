#!/usr/bin/env python3
"""Does the vessel continue past each GT vessel end? (3 Dec 2026 evening, CPU, validation, diagnostic; user: "Do both
points 1 and 2", point 2 = the label-limit measurement on all tips)

For every GT tip (degree-1 node of the 2 mm simplified volume GT, volume-border ends excluded; the tips, groups and
vessel levels of experiments/tip_viz_20261203/tip_viz_<DS>_20261203.npz), on the fused maps of the frozen model
($SCRATCH/.../tip_maps_20261203/<DS>/<patient>-maps.npz: averaged centreline probability, model-input image):
  continuation  in a 12 mm crop around the tip, voxels with centreline probability >= 0.5 that are either within 2 mm
                of the tip or farther than 1.5 mm from every GT edge (territory no GT vessel covers); the 26-connected
                components touching the tip's 1 mm ball; reach = the largest distance (mm) from the tip among their
                voxels. A vessel the model's map follows past the annotated end gives a reach well beyond 2 mm; a map
                that stops at the tip gives <= ~2 mm.
  image         mean image / volume vessel level over the continuation voxels farther than 2 mm from the tip.
  direction     cosine between the outward end tangent of the GT branch (last 2 mm) and the direction to the
                continuation voxels' centroid (> 0 = forward).
Tips with reach >= 4 mm (2 mm past the match radius) count as "continues". Shares by outcome group (a found, b drawn
but end short, c undrawn but covered by the map, o other) and the agreement with the 36 gallery tips labelled by eye
(MANUAL; docs/research/parse_dvg_20261128.md, visual tally).
usage: tip_continuation_20261203.py --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

GROUPS = ('a', 'b', 'c', 'o')
MAPS = Path(os.environ['SCRATCH']) / 'experiments/gnbm/stitching_20261112/tip_maps_20261203'
TIPS = ROOT / 'experiments/tip_viz_20261203'
ENTRY = {'PARSE': 'PARSE-simp2', 'IXI': 'IXI-simp2'}
CROP_MM, BALL_MM, SEED_MM, TUBE_MM, CONT_MM = 12.0, 2.0, 1.0, 1.5, 4.0
# by eye on the F1 galleries (3 Dec): cont = vessel continues past the ring, vis = visible to the ring and stops there,
# fade = fades before the ring, other
MANUAL = {
    ('IXI', '000019', 74): 'cont', ('IXI', '000019', 161): 'vis', ('IXI', '000039', 67): 'cont', ('IXI', '000039', 83): 'cont',
    ('IXI', '000058', 200): 'cont', ('IXI', '000084', 62): 'vis', ('IXI', '000086', 95): 'cont', ('IXI', '000086', 103): 'fade',
    ('IXI', '000155', 36): 'vis', ('IXI', '000155', 173): 'vis', ('IXI', '000163', 125): 'other', ('IXI', '000166', 38): 'cont',
    ('PARSE', '000239', 212): 'cont', ('PARSE', '000239', 622): 'vis', ('PARSE', '000242', 1011): 'cont', ('PARSE', '000245', 202): 'vis',
    ('PARSE', '000245', 1281): 'vis', ('PARSE', '000247', 53): 'fade', ('PARSE', '000247', 797): 'fade', ('PARSE', '000247', 858): 'cont',
    ('PARSE', '000255', 575): 'cont', ('PARSE', '000263', 773): 'cont', ('PARSE', '000263', 983): 'cont', ('PARSE', '000273', 946): 'vis',
    ('PARSE', '000239', 1135): 'vis', ('PARSE', '000242', 132): 'vis', ('PARSE', '000245', 201): 'vis', ('PARSE', '000245', 219): 'cont',
    ('PARSE', '000247', 761): 'cont', ('PARSE', '000261', 326): 'cont', ('PARSE', '000263', 29): 'vis', ('PARSE', '000273', 511): 'cont',
    ('PARSE', '000273', 677): 'vis', ('PARSE', '000273', 1141): 'cont', ('PARSE', '000273', 1265): 'cont', ('PARSE', '000273', 1455): 'vis',
}


def one(job):
    ds, patient, tips, vessel_ref = job
    plan = json.loads(S.PLAN.read_text())['datasets'][ENTRY[ds]]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    (gn, ge), _, _ = M.gt_of(patient)
    gn = np.asarray(gn, float).reshape(-1, 3)
    with np.load(MAPS / ds / f'{patient}-maps.npz') as z:
        prob, image, A = z['prob_u8'], z['image_u8'], np.asarray(z['A'], float)
    Ainv = np.linalg.inv(A)
    spacing = np.linalg.norm(A, axis=0)
    shape = np.asarray(prob.shape)
    pts = np.concatenate([S.densify(np.asarray(pl, float), 0.25) for _, _, pl in ge]) @ Ainv.T  # GT samples, voxels
    adj = {}
    for a, b, pl in ge:
        adj.setdefault(a, []).append((np.asarray(pl, float), 0))
        adj.setdefault(b, []).append((np.asarray(pl, float), 1))
    r_vox = np.ceil(CROP_MM / spacing).astype(int)
    out = []
    for t in tips:
        tip_mm = gn[t]
        tv = tip_mm @ Ainv.T
        c = np.rint(tv).astype(int)
        lo, hi = np.maximum(c - r_vox, 0), np.minimum(c + r_vox + 1, shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
        pc = prob[sl] >= 128
        grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).astype(float)
        dtip = np.linalg.norm((grid - tv) @ A.T, axis=-1)
        gt_r = np.zeros(pc.shape, bool)
        q = np.rint(pts).astype(int)
        q = q[np.all((q >= lo) & (q < hi), axis=1)] - lo
        gt_r[q[:, 0], q[:, 1], q[:, 2]] = True
        dgt = ndimage.distance_transform_edt(~gt_r, sampling=spacing) if gt_r.any() else np.full(pc.shape, np.inf)
        allowed = pc & ((dgt > TUBE_MM) | (dtip <= BALL_MM))
        seeds = allowed & (dtip <= SEED_MM)
        reach, img, cos = 0.0, float('nan'), float('nan')
        if seeds.any():
            lab, _ = ndimage.label(allowed, structure=np.ones((3, 3, 3)))
            keep = np.isin(lab, np.unique(lab[seeds]))
            reach = float(dtip[keep].max())
            far = keep & (dtip > BALL_MM)
            if far.any():
                img = float(image[sl][far].mean() / 255.0 / vessel_ref)
                pl = adj[t][0][0]
                pl = pl if np.linalg.norm(pl[-1] - tip_mm) <= np.linalg.norm(pl[0] - tip_mm) else pl[::-1]  # ends at the tip
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]
                back = pl[np.searchsorted(arc, max(arc[-1] - 2.0, 0.0))] if arc[-1] > 0 else pl[0]
                tan = tip_mm - back
                cen = (grid[far] @ A.T).mean(0) - tip_mm
                n1, n2 = np.linalg.norm(tan), np.linalg.norm(cen)
                cos = float(tan @ cen / (n1 * n2)) if n1 > 1e-6 and n2 > 1e-6 else float('nan')
        out.append(dict(node=int(t), reach_mm=min(reach, CROP_MM), prob_at_tip=bool(prob[tuple(np.clip(c, 0, shape - 1))] >= 128),
                        image=img, cos=cos))
    print(ds, patient, len(tips), 'tips', flush=True)
    return ds, patient, out


def summary(rows):
    def share(sel, cond):
        sel = [r for r in rows if sel(r)]
        return dict(n=len(sel), share=round(sum(cond(r) for r in sel) / max(len(sel), 1), 4))
    res = {}
    for g in GROUPS + ('missed',):
        sel = (lambda r, g=g: r['group'] in 'bco') if g == 'missed' else (lambda r, g=g: r['group'] == g)
        res[g] = dict(
            continues_ge4mm=share(sel, lambda r: r['reach_mm'] >= CONT_MM),
            continues_ge4mm_forward=share(sel, lambda r: r['reach_mm'] >= CONT_MM and r['cos'] > 0),
            continues_ge6mm=share(sel, lambda r: r['reach_mm'] >= 6.0),
            continues_ge4mm_image_ge05=share(sel, lambda r: r['reach_mm'] >= CONT_MM and (r['image'] or 0) >= 0.5),
            map_at_tip=share(sel, lambda r: r['prob_at_tip']),
            reach_quartiles_mm=[round(float(x), 2) for x in np.percentile([r['reach_mm'] for r in rows if sel(r)] or [0], [25, 50, 75])])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    jobs, meta = [], {}
    for ds in ('PARSE', 'IXI'):
        z = np.load(TIPS / f'tip_viz_{ds}_20261203.npz')
        pats = [str(p) for p in z['patients']]
        for i, p in enumerate(pats):
            m = (z['tip_patient'] == i) & ~z['tip_border']
            idx = np.nonzero(m)[0]
            meta.update({(ds, p, int(z['tip_node'][k])): GROUPS[int(z['tip_group'][k])] for k in idx})
            jobs.append((ds, p, [int(z['tip_node'][k]) for k in idx], float(z['vessel_ref'][i])))
    with mp.get_context('fork').Pool(min(len(jobs), int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))) as pool:
        done = pool.map(one, jobs, chunksize=1)
    rows = {ds: [] for ds in ('PARSE', 'IXI')}
    for ds, p, out in done:
        for r in out:
            r.update(patient=p, group=meta[(ds, p, r['node'])])
            rows[ds].append(r)
    res = {ds: summary(rows[ds]) for ds in rows}
    agree = []
    for (ds, p, n), lab in MANUAL.items():
        r = next((x for x in rows[ds] if x['patient'] == p and x['node'] == n), None)
        if r is not None:
            agree.append(dict(ds=ds, patient=p, node=n, manual=lab, reach_mm=round(r['reach_mm'], 2), cos=r['cos'], image=r['image'],
                              auto_continues=r['reach_mm'] >= CONT_MM))
    tab = {}
    for x in agree:
        k = f"manual {x['manual']} -> auto {'continues' if x['auto_continues'] else 'stops'}"
        tab[k] = tab.get(k, 0) + 1
    a.out.write_text(json.dumps(dict(definition=__doc__, summary=res, manual_agreement=dict(table=dict(sorted(tab.items())), tips=agree),
                                     per_tip={ds: rows[ds] for ds in rows}), indent=1, default=float) + '\n')
    print(json.dumps(dict(summary=res, manual=dict(sorted(tab.items()))), indent=1), flush=True)


if __name__ == '__main__':
    main()
