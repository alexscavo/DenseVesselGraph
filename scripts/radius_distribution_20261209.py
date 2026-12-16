#!/usr/bin/env python3
"""Vessel-radius distribution of every dataset's TRAINING GT (9 Dec 2026, CPU; user: "running the radius-distribution
measurements on all datasets"), the input of the vessel-size normalisation rule (docs/research/scale_normalisation_20261209.md).

Per dataset, up to N training patients (plan entry train_ids, spread over the sorted list): the raw GT centreline
(vessel_graph_tool.import_source, no simplification) sampled every 0.5 mm; at each sample the radius by ONE estimator
for every dataset -- the Euclidean distance transform (EDT, mm, true voxel spacing) of the dataset's own segmentation
mask, read at the nearest voxel ('direct') and as the 3x3x3 maximum ('ridge', the IXI label recipe; measured on PARSE:
direct -0.04 mm on ridge points, ridge +0.13 mm, label_bias_parse_20261209.json) -- plus the source graph's own radius
where it has one ('native': PARSE in mm per its provenance; other sources read as voxels x mean voxel edge, unit
assumed, stated per dataset).
Reported (length-weighted): percentiles p10/p25/p50/p75/p90/p99/max, length share by radius bin, native voxel spacing
per axis, and the spacing the rule would give: s_fine = max(finest native axis, r_ref / k) for r_ref = p25 / p50 of the
'direct' estimator and k = 2 voxels per radius, with the 64^3 window extent at s_fine and at 4 x s_fine.
usage: radius_distribution_20261209.py --out JSON [--patients N] [--datasets ...]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
STORE = Path(os.environ.get('STORE', '/lustre/fsstor/projects/rech/vnc/upz25mj'))
DATASETS = {  # entry -> (source root, native radius unit)
    'PARSE-simp2': ('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources', 'mm'),
    'IXI-simp2': ('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_restored_20261209', 'voxel'),  # 9 Dec: restored
    'BRAVA-simp2': ('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava/prepared_swc_20261020-132057/sources', 'voxel'),
    'TopBrainCTA-simp2': ('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/ct', 'voxel'),  # 9 Dec: restored from STORE
    'TopBrainMRA-simp2': ('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/mr', 'voxel'),
    # TopBrainMRA-simp2: its labels_mr and mr graph targets were PURGED from SCRATCH (9 Dec check) and STORE holds no
    # TopBrain copy; it returns here once restored from the original download.
    'SyntheticMRI-simp2': (str(STORE / 'datasets/syntheticMRI'), 'voxel'),  # SCRATCH copies purged; STORE (prepost only)
}
# Which estimator defines r_ref (the rule): the mask EDT needs a VESSEL mask. BRAVA's 'seg' is a brain-mask hull
# (sub-*_desc-brain_mask, 36% foreground), so its EDT is meaningless and BRAVA uses its native SWC radius (converted to
# voxels at 0.62 mm when prepared, BRAVA_preparation.md; read back as voxels x mean voxel edge).
RULE_ESTIMATOR = {'BRAVA-simp2': 'native'}
IXI_RESTORED = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/labelsTr_restored_20261209')
PCT = (10, 25, 50, 75, 90, 99, 100)
BINS = (0, 0.5, 1, 2, 3, 5, 8, 100)
K, COARSE = 2.0, 4.0


def paths(entry, src, pid):
    src = Path(src)
    if entry.startswith('SyntheticMRI'):
        name = str(int(pid))
        g = src / 'graphs' / name
        seg = next(iter(sorted((src / 'seg').glob(f'{name}.nii*'))), None) or next(iter(sorted((src / 'seg').glob(f'*{name}*'))), None)
        return g, seg
    g = src / 'graphs' / 'adaptive' / pid
    if not g.is_dir():
        g = src / 'graphs' / pid
    seg = src / 'seg' / f'{pid}.nii.gz'
    if seg.is_symlink() and not seg.exists() and entry.startswith('IXI'):
        seg = IXI_RESTORED / Path(os.readlink(seg)).name
    return g, seg


def wpct(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o]) / w.sum()
    return [float(v[o][min(np.searchsorted(c, x / 100.0), len(v) - 1)]) for x in q]


def patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    import vessel_graph_tool as VT
    entry, src, unit, pid = job
    g_dir, seg = paths(entry, src, pid)
    if seg is None or not Path(seg).exists() or not g_dir.is_dir():
        return entry, pid, None, f'missing graph {g_dir} or seg {seg}'
    img = nib.load(str(seg))
    zooms = np.array([float(z) for z in img.header.get_zooms()[:3]])
    try:
        g = VT.VesselGraph.from_doc(VT.import_source(g_dir, image=seg, radius_unit=unit))
    except Exception as e:  # noqa: BLE001
        return entry, pid, None, f'import failed: {e}'
    q, rn = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        r = g.curve_radii(i, 0.5)
        q.append(c)
        rn.append(np.full(len(c), np.nan) if r is None else r)
    q, rn = np.concatenate(q), np.concatenate(rn)
    vol = np.asarray(img.dataobj) > 0
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)
    inv = np.linalg.inv(img.affine)
    v = np.clip(np.rint(q @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(vol.shape) - 1)
    direct = edt[v[:, 0], v[:, 1], v[:, 2]]
    ridge = maximum_filter(edt, size=3)[v[:, 0], v[:, 1], v[:, 2]]
    inside = vol[v[:, 0], v[:, 1], v[:, 2]]
    return entry, pid, dict(zooms=zooms.tolist(), direct=direct, ridge=ridge, native=rn, inside=inside), None


def summarise(entry, rows, unit):
    z = np.array([r['zooms'] for r in rows])
    out = dict(patients=len(rows), voxel_mm_median=np.median(z, 0).round(4).tolist(), native_unit=unit, estimators={})
    fine_native = float(np.median(z.min(1)))
    for est in ('direct', 'ridge', 'native'):
        v = np.concatenate([r[est] for r in rows]).astype(float)
        ok = np.isfinite(v) & (v > 0)
        if ok.sum() < 100:
            out['estimators'][est] = None
            continue
        v, w = v[ok], np.full(ok.sum(), 0.5)
        p = wpct(v, w, PCT)
        e = dict(points=int(ok.sum()), length_mm=float(w.sum()), **{f'p{q}': round(x, 3) for q, x in zip(PCT, p)},
                 share_by_bin={f'{a}-{b}': round(float(w[(v >= a) & (v < b)].sum() / w.sum()), 4) for a, b in zip(BINS[:-1], BINS[1:])})
        out['estimators'][est] = e
    out['inside_mask_share'] = float(np.concatenate([r['inside'] for r in rows]).mean())
    est = RULE_ESTIMATOR.get(entry, 'direct')
    out['rule_estimator'] = est
    if est != 'direct':
        out['estimators']['direct_invalid_reason'] = 'seg is not a vessel mask'
    d = out['estimators'].get(est)
    if d:
        rule = {}
        for ref in ('p25', 'p50'):
            s = max(fine_native, d[ref] / K)
            rule[ref] = dict(r_ref_mm=d[ref], s_fine_mm=round(s, 3), fine_limited_by_native=bool(d[ref] / K < fine_native),
                             window_fine_mm=round(64 * s, 1), window_coarse_mm=round(64 * COARSE * s, 1))
        out['rule_k2'] = dict(finest_native_axis_mm=round(fine_native, 3), **rule)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--patients', type=int, default=16)
    ap.add_argument('--datasets', nargs='+', default=list(DATASETS))
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    plan = json.loads(PLAN.read_text())['datasets']
    jobs = []
    for entry in a.datasets:
        src, unit = DATASETS[entry]
        pids = sorted({s.split('_')[1] for s in plan[entry]['train_ids']})
        step = max(1, len(pids) // a.patients)
        jobs += [(entry, src, unit, p) for p in pids[::step][:a.patients]]
    print(f'{len(jobs)} patient jobs over {len(a.datasets)} datasets', flush=True)
    res, errors = {e: [] for e in a.datasets}, []
    with Pool(a.workers) as pool:
        for entry, pid, r, err in pool.imap_unordered(patient_job, jobs):
            if err:
                errors.append(f'{entry} {pid}: {err}')
                print('SKIP', entry, pid, err, flush=True)
            else:
                res[entry].append(r)
                print('done', entry, pid, flush=True)
    out = dict(definition=__doc__, errors=errors, datasets={})
    for entry in a.datasets:
        if res[entry]:
            out['datasets'][entry] = summarise(entry, res[entry], DATASETS[entry][1])
            s = out['datasets'][entry]
            d, nt = s['estimators'].get('direct'), s['estimators'].get('native')
            print(f'== {entry}: {s["patients"]} patients, voxel {s["voxel_mm_median"]} mm, inside mask {s["inside_mask_share"]:.3f}', flush=True)
            for est, x in s['estimators'].items():
                if isinstance(x, dict):
                    print(f'   {est:6s} p10 {x["p10"]:.2f} p25 {x["p25"]:.2f} p50 {x["p50"]:.2f} p90 {x["p90"]:.2f} p99 {x["p99"]:.2f} max {x["p100"]:.1f} mm', flush=True)
            if 'rule_k2' in s:
                r = s['rule_k2']
                print(f'   rule k=2 (estimator {s["rule_estimator"]}): finest native {r["finest_native_axis_mm"]} | p25 -> s {r["p25"]["s_fine_mm"]} mm (window {r["p25"]["window_fine_mm"]} / '
                      f'{r["p25"]["window_coarse_mm"]} mm) | p50 -> s {r["p50"]["s_fine_mm"]} mm (window {r["p50"]["window_fine_mm"]} / {r["p50"]["window_coarse_mm"]} mm)', flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
