#!/usr/bin/env python3
"""Track A (T3 scale augmentation {0.71, 1.0, 1.41}, 12 Dec 2026): build 3-scale PARSE & IXI caches + plan entries.

Subcommands:
  parse-resample   Resample 57 non-gate PARSE train patients (train-only sources) and 15 PARSE gate patients
                   to 0.355^3 mm (x0.71) and 0.705^3 mm (x1.41) using t4_resample_20261209.target_grid.
  parse-select     Select artery (75%) + empty (25%) train patches from index_grid/patch_index.csv.
  ixi-resample     Resample 123 IXI train patients to 0.3328125^3 mm (x0.71) and 0.6609375^3 mm (x1.41),
                   plus 15 TopBrain MRA train volumes to 0.332^3 mm (if not already present).
  ixi-select       Select active train patches from index_grid/patch_index.csv (hash-ranked).
  active-index     Write active_train_index.csv from materialized patches.
  parse-radius     Add guide_radius_mm & node_radius_mm sampled in world mm from NATIVE PARSE GT trees.
  ixi-radius       Add guide_radius_mm & node_radius_mm sampled in world mm from NATIVE IXI mask EDT ridge.
  parse-combine    Combine 1.0x (PARSE-t2pilot non-gate) + 0.71x + 1.41x (3,226 per scale = 9,678 train) + 1.0x val (1,024).
  ixi-combine      Combine 1.0x (IXI-t1-iso0469) + 0.71x + 1.41x (4,096 per scale = 12,288 train) + 1.0x val (2,961).
  plan             Back up plan.json and add PARSE-t3-aug and IXI-t3-aug entries.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
SIZE = 64

PARSE_BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
PARSE_NAT_SRC = PARSE_BASE / 'sources'
PARSE_T2_CACHE = PARSE_BASE / 't2pilot_cache_20261210'
PARSE_T2_ENTRY = 'PARSE-t2pilot'
PARSE_SELECT_JSON = ROOT / 'experiments/thick_pilot_20261207/select.json'
PARSE_ORIG_SEL = PARSE_BASE / 'selection_4096_1024_e25.csv'

IXI_BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI')
IXI_NAT_SRC = IXI_BASE / 'vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_restored_20261209'
IXI_ISO_SRC = IXI_BASE / 'sources_iso0469_20261211'
IXI_ISO_CACHE = IXI_BASE / 't1_iso0469_cache_20261211'
IXI_ISO_ENTRY = 'IXI-t1-iso0469'

TB_NAT_SRC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/mr')
TB_PIDS = ['000000', '000001', '000004', '000005', '000006', '000007', '000009',
           '000010', '000015', '000016', '000017', '000020', '000021', '000022', '000024']


def _q(x, ps=(1, 10, 25, 50, 75, 90, 99, 100)):
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}


def _parse_rank(sample_id: str):
    return hashlib.sha256(f'364505/{sample_id}'.encode()).hexdigest()


def _ixi_rank(sample_id: str, split: str = 'train'):
    return hashlib.sha256(f'364505/{split}/{sample_id}'.encode()).digest()


def _parse_kind(r):
    fg, nodes, edges = int(r['foreground_voxels']), int(r['node_count']), int(r['edge_count'])
    if fg > 0 and edges > 0:
        return 'artery'
    if fg == 0 and nodes == 0:
        return 'empty'
    return 'other'


def _resample_one(job):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from t4_resample_20261209 import target_grid
    import vessel_graph_tool as VT

    native_src, out_src, pid, vox, check_inside = job
    native_scale = None
    seg_data = seg_aff = out_shape = None
    for k, order, dt in (('raw', 1, np.float32), ('seg', 0, np.uint8)):
        img = nib.load(str(native_src / k / f'{pid}.nii.gz'))
        if k == 'seg':
            native_scale = float(np.prod(np.linalg.norm(img.affine[:3, :3], axis=0)) ** (1.0 / 3.0))
        x = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine)
        shape, aff = target_grid(img, vox)
        r = resample_from_to(x, (shape, aff), order=order)
        y = nib.Nifti1Image(np.asarray(r.dataobj).astype(dt), aff)
        y.header.set_xyzt_units('mm')
        y.set_qform(aff, 1)
        y.set_sform(aff, 1)
        assert nib.aff2axcodes(aff) == nib.aff2axcodes(img.affine), (pid, k)
        nib.save(y, str(out_src / k / f'{pid}.nii.gz'))
        if k == 'seg':
            seg_data = np.asarray(y.dataobj) > 0
            seg_aff = aff
            out_shape = shape
    link = out_src / 'graphs' / 'adaptive' / pid
    if not link.exists():
        os.symlink(os.path.realpath(native_src / 'graphs' / 'adaptive' / pid), link)
    inside, total = 0, 0
    if check_inside:
        g = VT.VesselGraph.from_doc(VT.import_source(link, image=out_src / 'seg' / f'{pid}.nii.gz'))
        pts = [g.curve(i, 0.5) for i in range(len(g.edges))]
        pts = np.concatenate(pts) if pts else np.zeros((0, 3))
        if len(pts):
            inv = np.linalg.inv(seg_aff)
            vox_c = np.clip(np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(seg_data.shape) - 1)
            inside = int(seg_data[vox_c[:, 0], vox_c[:, 1], vox_c[:, 2]].sum())
            total = int(len(pts))
    return pid, out_shape, native_scale, inside, total


def _run_resample(native_src: Path, out_src: Path, pids, vox, workers: int, *,
                  write_split_train: bool, check_inside: bool = True, readme: str = ''):
    if (out_src / 'provenance.json').is_file():
        existing = [p.stem[:-4] for p in (out_src / 'seg').glob('*.nii.gz')]
        if set(pids).issubset(set(existing)):
            print(f'resample already complete: {out_src} ({len(pids)} patients)', flush=True)
            return dict(out=str(out_src), skipped=True, patients=len(pids))
    for k in ('raw', 'seg', 'graphs/adaptive'):
        (out_src / k).mkdir(parents=True, exist_ok=True)
    if write_split_train:
        with (out_src / 'patient_split.csv').open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['patient_id', 'split'])
            for pid in sorted(pids):
                w.writerow([pid, 'train'])
    jobs = [(native_src, out_src, pid, vox, check_inside) for pid in sorted(pids)]
    native_scales, tot_in, tot_pts, per_share = [], 0, 0, {}
    with Pool(workers) as pool:
        for k, (pid, shape, ns, ins, tot) in enumerate(pool.imap_unordered(_resample_one, jobs)):
            native_scales.append(ns)
            tot_in += ins
            tot_pts += tot
            if tot:
                per_share[pid] = ins / tot
            if (k + 1) % 15 == 0 or (k + 1) == len(jobs):
                msg = f'resample {out_src.name} {k + 1}/{len(jobs)} ({pid} -> {shape})'
                if tot_pts:
                    msg += f' cum_inside={tot_in / tot_pts:.4f}'
                print(msg, flush=True)
    prov = {'resampled_from': str(native_src), 'target_voxel_mm': list(vox)}
    nat_prov = native_src / 'provenance.json'
    if nat_prov.is_file() and 'radius in mm' in nat_prov.read_text():
        prov['radius_unit'] = 'radius in mm'
    elif native_scales:
        prov['native_voxel_radius_scale_mm'] = float(np.median(native_scales))
    (out_src / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
    (out_src / 'README.txt').write_text(readme + f'\nnative root: {native_src}\nvoxel sizes: {vox}\n')
    overall = tot_in / max(1, tot_pts) if tot_pts else None
    min_pid = min(per_share, key=per_share.get) if per_share else None
    return dict(
        out=str(out_src),
        patients=len(pids),
        target_voxel_mm=list(vox),
        inside_mask_share=overall,
        min_patient_share=(dict(patient=min_pid, share=per_share[min_pid]) if min_pid else None),
        total_curve_points=tot_pts,
    )


def _parse_cohorts():
    plan_doc = json.loads(PLAN.read_text())['datasets']
    t2 = plan_doc[PARSE_T2_ENTRY]
    gate = sorted(json.loads(PARSE_SELECT_JSON.read_text())['gate_patients'])
    train57 = sorted({s.split('_')[1] for s in t2['train_ids']})
    val8 = sorted({s.split('_')[1] for s in t2['val_ids']})
    assert len(train57) == 57 and len(gate) == 15 and len(val8) == 8
    assert not (set(train57) & set(gate)) and not (set(train57) & set(val8)) and not (set(gate) & set(val8))
    return train57, gate, val8


def cmd_parse_resample(a):
    train57, gate, _ = _parse_cohorts()
    res = {}
    res['train_0355'] = _run_resample(
        PARSE_NAT_SRC, a.train_0355, train57, (0.355, 0.355, 0.355), a.workers_fine,
        write_split_train=True, check_inside=True, readme='PARSE 57 non-gate train volumes at 0.355 mm (0.71x)',
    )
    res['train_0705'] = _run_resample(
        PARSE_NAT_SRC, a.train_0705, train57, (0.705, 0.705, 0.705), a.workers_coarse,
        write_split_train=True, check_inside=True, readme='PARSE 57 non-gate train volumes at 0.705 mm (1.41x)',
    )
    res['gate_0355'] = _run_resample(
        PARSE_NAT_SRC, a.gate_0355, gate, (0.355, 0.355, 0.355), a.workers_fine,
        write_split_train=False, check_inside=True, readme='PARSE 15 gate volumes at 0.355 mm (0.71x)',
    )
    res['gate_0705'] = _run_resample(
        PARSE_NAT_SRC, a.gate_0705, gate, (0.705, 0.705, 0.705), a.workers_coarse,
        write_split_train=False, check_inside=True, readme='PARSE 15 gate volumes at 0.705 mm (1.41x)',
    )
    for k, v in res.items():
        if v.get('inside_mask_share') is not None:
            assert v['inside_mask_share'] > 0.85, (k, v)
    (a.work / 'parse_resample.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


def cmd_parse_select(a):
    rows = [r for r in csv.DictReader((a.index_dir / 'patch_index.csv').open()) if r['split'] == 'train']
    by_kind = {'artery': [], 'empty': []}
    other = 0
    for r in rows:
        k = _parse_kind(r)
        if k in by_kind:
            by_kind[k].append(r)
        else:
            other += 1
    chosen = []
    for k, want in (('artery', a.artery), ('empty', a.empty)):
        pool = sorted(by_kind[k], key=lambda r: _parse_rank(r['sample_id']))
        print(f'parse-select {k}: {len(pool)} available -> selecting {want} (other={other})', flush=True)
        assert len(pool) >= want, f'Not enough {k} patches: {len(pool)} < {want}'
        chosen.extend(
            dict(sample_id=r['sample_id'], split='train', kind=k, patient_id=r['patient_id'])
            for r in pool[:want]
        )
    chosen.sort(key=lambda r: r['sample_id'])
    a.selection.parent.mkdir(parents=True, exist_ok=True)
    with a.selection.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['sample_id', 'split', 'kind', 'patient_id'], lineterminator='\n')
        w.writeheader()
        w.writerows(chosen)
    print(f'wrote {len(chosen)} rows to {a.selection}', flush=True)


def cmd_ixi_select(a):
    rows = [r for r in csv.DictReader((a.index_dir / 'patch_index.csv').open()) if r['split'] == 'train']
    active = [
        r for r in rows
        if int(r['foreground_voxels']) > 0 and int(r['node_count']) > 0 and int(r['edge_count']) > 0
    ]
    ranked = sorted(active, key=lambda r: _ixi_rank(r['sample_id'], 'train'))
    print(f'ixi-select train: {len(ranked)} active out of {len(rows)} -> taking {a.train_select}', flush=True)
    assert len(ranked) >= a.train_select, f'Not enough active IXI patches: {len(ranked)} < {a.train_select}'
    chosen = ranked[:a.train_select]
    a.selection.parent.mkdir(parents=True, exist_ok=True)
    with a.selection.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(chosen)
    print(f'wrote {len(chosen)} rows to {a.selection}', flush=True)


def cmd_active_index(a):
    sel_ids = {r['sample_id'] for r in csv.DictReader(a.selection.open())}
    rows = list(csv.DictReader((a.patches / 'patch_index.csv').open()))
    fields = list(rows[0].keys())
    sp_rows = [r for r in rows if r['split'] == 'train' and r['sample_id'] in sel_ids]
    assert len(sp_rows) == len(sel_ids), f'Expected {len(sel_ids)} active rows, found {len(sp_rows)}'
    for r in sp_rows:
        sid = r['sample_id']
        assert (a.patches / 'train' / 'raw' / f'{sid}_data.nii.gz').is_file(), f'missing {sid} raw'
        assert (a.patches / 'train' / 'seg' / f'{sid}_seg.nii.gz').is_file(), f'missing {sid} seg'
    out_csv = a.patches / 'active_train_index.csv'
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        w.writerows(sp_rows)
    print(f'wrote {len(sp_rows)} rows to {out_csv}', flush=True)


def _ixi_cohorts():
    plan_doc = json.loads(PLAN.read_text())['datasets']
    e = plan_doc[IXI_ISO_ENTRY]
    train123 = sorted({s.split('_')[1] for s in e['train_ids']})
    val26 = sorted({s.split('_')[1] for s in e['val_ids']})
    assert len(train123) == 123 and len(val26) == 26 and not (set(train123) & set(val26))
    return train123, val26


def cmd_ixi_resample(a):
    train123, _ = _ixi_cohorts()
    res = {}
    res['train_03328'] = _run_resample(
        IXI_NAT_SRC, a.train_03328, train123, (0.46875 * 0.71,) * 3, a.workers,
        write_split_train=True, check_inside=True, readme='IXI 123 train volumes at 0.3328125 mm (0.71x)',
    )
    res['train_06609'] = _run_resample(
        IXI_NAT_SRC, a.train_06609, train123, (0.46875 * 1.41,) * 3, a.workers,
        write_split_train=True, check_inside=True, readme='IXI 123 train volumes at 0.6609375 mm (1.41x)',
    )
    res['topbrain_0332'] = _run_resample(
        TB_NAT_SRC, a.tb_0332, TB_PIDS, (0.332, 0.332, 0.332), min(a.workers, 15),
        write_split_train=False, check_inside=True, readme='TopBrain MRA 15 train volumes at 0.332 mm (k=2 rule)',
    )
    assert (res['train_03328'].get('skipped') or res['train_03328']['inside_mask_share'] > 0.97), res['train_03328']
    assert (res['train_06609'].get('skipped') or res['train_06609']['inside_mask_share'] > 0.85), res['train_06609']
    assert (res['topbrain_0332'].get('skipped') or res['topbrain_0332']['inside_mask_share'] > 0.97), res['topbrain_0332']
    (a.work / 'ixi_resample.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


def _parse_gt_world(patient):
    import nibabel as nib
    import vessel_graph_tool as VT
    seg = PARSE_NAT_SRC / 'seg' / f'{patient}.nii.gz'
    g = VT.VesselGraph.from_doc(VT.import_source(PARSE_NAT_SRC / 'graphs' / 'adaptive' / patient, image=seg))
    q, r = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        rr = g.curve_radii(i, 0.5)
        q.append(c)
        r.append(np.full(len(c), np.nan) if rr is None else rr)
    q, r = np.concatenate(q), np.concatenate(r)
    ok = np.isfinite(r) & (r > 0)
    return q[ok], r[ok]


def _parse_radius_patient_job(job):
    import nibabel as nib
    from scipy.spatial import cKDTree
    patient, items, simp_dir, sources_dir, out = job
    q, r = _parse_gt_world(patient)
    tree = cKDTree(q)
    seg_img = nib.load(str(sources_dir / 'seg' / f'{patient}.nii.gz'))
    seg_vol = np.asarray(seg_img.dataobj) > 0
    aff = seg_img.affine
    shape = np.array(seg_vol.shape)
    mismatch, g_max_d, n_max_d = 0, 0.0, 0.0
    g_rad, n_rad = [], []
    for s, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = simp_dir / 'train' / k / name
            if k != 'vtp' or src.exists():
                (out / 'train' / k / name).symlink_to(src.resolve())
        start = np.array(start, dtype=int)
        assert (start >= 0).all() and (start + SIZE <= shape).all(), (s, start, shape)
        crop = seg_vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        patch = np.asarray(nib.load(str(simp_dir / 'train' / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            mismatch += 1
        d = dict(np.load(simp_dir / 'train' / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)
        if len(g):
            vox = start[None, :] + g.reshape(-1, 3) * SIZE
            world = vox @ aff[:3, :3].T + aff[:3, 3]
            dist, j = tree.query(world)
            gr = r[j].astype(np.float32)
            assert np.isfinite(gr).all() and (gr > 0).all(), s
            d['guide_radius_mm'] = gr.reshape(len(g), 64)
            g_max_d = max(g_max_d, float(dist.max()))
            g_rad.append(gr)
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)
        n = d['nodes'].astype(float)
        if len(n):
            vox = start[None, :] + n * SIZE
            world = vox @ aff[:3, :3].T + aff[:3, 3]
            dist, j = tree.query(world)
            nr = r[j].astype(np.float32)
            assert np.isfinite(nr).all() and (nr > 0).all(), s
            d['node_radius_mm'] = nr
            n_max_d = max(n_max_d, float(dist.max()))
            n_rad.append(nr)
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)
        np.savez(out / 'train' / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    return patient, len(items), mismatch, g_max_d, n_max_d, cat(g_rad), cat(n_rad)


def cmd_parse_radius(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    simp_manifest = json.loads((a.simp_dir / 'simplify_manifest.json').read_text())
    splines_dir = Path(simp_manifest['source'])
    index = {r['sample_id']: r for r in csv.DictReader((splines_dir / 'patch_index.csv').open())}
    by_patient = defaultdict(list)
    for p in sorted((a.simp_dir / 'train' / 'spline').glob('*.npz')):
        s = p.stem
        row = index[s]
        assert row['split'] == 'train'
        by_patient[row['patient_id']].append((s, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for k in ('raw', 'seg', 'vtp', 'spline'):
        (out / 'train' / k).mkdir(parents=True)
    jobs = [(p, items, a.simp_dir, a.sources, out) for p, items in sorted(by_patient.items())]
    mismatch, n_patches, g_max_d, n_max_d, g_rad, n_rad = 0, 0, 0.0, 0.0, [], []
    with Pool(a.workers) as pool:
        for k, (patient, cnt, mm, gd, nd, gr, nr) in enumerate(pool.imap_unordered(_parse_radius_patient_job, jobs)):
            n_patches += cnt
            mismatch += mm
            g_max_d = max(g_max_d, gd)
            n_max_d = max(n_max_d, nd)
            g_rad.append(gr)
            n_rad.append(nr)
            if (k + 1) % 15 == 0 or (k + 1) == len(jobs):
                print(f'parse-radius {k + 1}/{len(jobs)} ({patient}): patches={n_patches}, mm={mismatch}, g_max_d={g_max_d:.3f}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (a.simp_dir / f).exists():
            shutil.copy(a.simp_dir / f, out / f)
    # Write patch_index.csv for surviving patches
    rows_out = [index[p.stem] for p in sorted((out / 'train' / 'spline').glob('*.npz'))]
    with (out / 'patch_index.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows_out)
    gx = np.concatenate(g_rad) if g_rad else np.zeros(0)
    nx = np.concatenate(n_rad) if n_rad else np.zeros(0)
    res = dict(
        out=str(out), patients=len(jobs), patches=n_patches, crop_mismatches=mismatch,
        guide_to_gt_max_mm=g_max_d, node_to_gt_max_mm=n_max_d,
        guide_radius_mm=dict(_q(gx), points=int(len(gx)), zero_share=float((gx <= 0).mean()) if len(gx) else None),
        node_radius_mm=dict(_q(nx), count=int(len(nx)), zero_share=float((nx <= 0).mean()) if len(nx) else None),
    )
    if a.summary:
        a.summary.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in {out}')


def _ixi_radius_patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    patient, items, simp_dir, iso_sources, out = job
    nat_img = nib.load(str(IXI_NAT_SRC / 'seg' / f'{patient}.nii.gz'))
    nat_vol = np.asarray(nat_img.dataobj) > 0
    nat_zooms = tuple(float(z) for z in nat_img.header.get_zooms()[:3])
    nat_edt = distance_transform_edt(nat_vol, sampling=nat_zooms).astype(np.float32)
    nat_ridge = maximum_filter(nat_edt, size=3)
    nat_inv = np.linalg.inv(nat_img.affine)
    nat_shape = np.array(nat_vol.shape)
    min_r = float(min(nat_zooms))

    iso_img = nib.load(str(iso_sources / 'seg' / f'{patient}.nii.gz'))
    iso_vol = np.asarray(iso_img.dataobj) > 0
    iso_aff = iso_img.affine
    iso_shape = np.array(iso_vol.shape)

    mismatch, g_fb, n_fb = 0, 0, 0
    g_rad, n_rad = [], []

    def sample_native_ridge(pts_norm, start_iso):
        v_iso = start_iso[None, :] + pts_norm * SIZE
        world = v_iso @ iso_aff[:3, :3].T + iso_aff[:3, 3]
        v_nat = world @ nat_inv[:3, :3].T + nat_inv[:3, 3]
        idx = np.clip(np.round(v_nat).astype(int), 0, nat_shape - 1)
        r = nat_ridge[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float32)
        bad = (~np.isfinite(r)) | (r <= 0)
        fb = int(bad.sum())
        if fb:
            r = np.where(bad, min_r, r).astype(np.float32)
        assert np.isfinite(r).all() and (r > 0).all()
        return r, fb

    for s, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = simp_dir / 'train' / k / name
            if k != 'vtp' or src.exists():
                (out / 'train' / k / name).symlink_to(src.resolve())
        start = np.array(start, dtype=int)
        assert (start >= 0).all() and (start + SIZE <= iso_shape).all(), (s, start, iso_shape)
        crop = iso_vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        patch = np.asarray(nib.load(str(simp_dir / 'train' / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            mismatch += 1
        d = dict(np.load(simp_dir / 'train' / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)
        if len(g):
            r, fb = sample_native_ridge(g.reshape(-1, 3), start)
            g_fb += fb
            d['guide_radius_mm'] = r.reshape(len(g), 64).astype(np.float32)
            g_rad.append(r)
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)
        n = d['nodes'].astype(float)
        if len(n):
            r, fb = sample_native_ridge(n, start)
            n_fb += fb
            d['node_radius_mm'] = r.astype(np.float32)
            n_rad.append(r)
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)
        np.savez(out / 'train' / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    return patient, len(items), mismatch, g_fb, n_fb, cat(g_rad), cat(n_rad)


def cmd_ixi_radius(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    simp_manifest = json.loads((a.simp_dir / 'simplify_manifest.json').read_text())
    splines_dir = Path(simp_manifest['source'])
    index = {r['sample_id']: r for r in csv.DictReader((splines_dir / 'patch_index.csv').open())}
    by_patient = defaultdict(list)
    for p in sorted((a.simp_dir / 'train' / 'spline').glob('*.npz')):
        s = p.stem
        row = index[s]
        assert row['split'] == 'train'
        by_patient[row['patient_id']].append((s, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for k in ('raw', 'seg', 'vtp', 'spline'):
        (out / 'train' / k).mkdir(parents=True)
    jobs = [(p, items, a.simp_dir, a.sources, out) for p, items in sorted(by_patient.items())]
    mismatch, g_fb, n_fb, n_patches, g_rad, n_rad = 0, 0, 0, 0, [], []
    with Pool(a.workers) as pool:
        for k, (patient, cnt, mm, gfb, nfb, gr, nr) in enumerate(pool.imap_unordered(_ixi_radius_patient_job, jobs)):
            n_patches += cnt
            mismatch += mm
            g_fb += gfb
            n_fb += nfb
            g_rad.append(gr)
            n_rad.append(nr)
            if (k + 1) % 25 == 0 or (k + 1) == len(jobs):
                print(f'ixi-radius {k + 1}/{len(jobs)} ({patient}): patches={n_patches}, mm={mismatch}, g_fb={g_fb}, n_fb={n_fb}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (a.simp_dir / f).exists():
            shutil.copy(a.simp_dir / f, out / f)
    rows_out = [index[p.stem] for p in sorted((out / 'train' / 'spline').glob('*.npz'))]
    with (out / 'patch_index.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(rows_out)
    gx = np.concatenate(g_rad) if g_rad else np.zeros(0)
    nx = np.concatenate(n_rad) if n_rad else np.zeros(0)
    res = dict(
        out=str(out), patients=len(jobs), patches=n_patches, crop_mismatches=mismatch,
        guide_fallback_count=g_fb, node_fallback_count=n_fb,
        guide_radius_mm=dict(_q(gx), points=int(len(gx)), zero_share=float((gx <= 0).mean()) if len(gx) else None),
        node_radius_mm=dict(_q(nx), count=int(len(nx)), zero_share=float((nx <= 0).mean()) if len(nx) else None),
    )
    if a.summary:
        a.summary.write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in {out}')


def _rename_sid(sid: str, scale_tag: str) -> str:
    # sample_<pid>_<idx> -> sample_<pid>_<tag><idx:05d>, always matching sample_<pid>_\d+
    parts = sid.split('_')
    assert len(parts) == 3 and parts[0] == 'sample', sid
    return f'sample_{parts[1]}_{scale_tag}{int(parts[2]):05d}'


def _link_sample(src_split: Path, src_id: str, dst_split: Path, dst_id: str):
    for k, suf in (('raw', '_data.nii.gz'), ('seg', '_seg.nii.gz'), ('vtp', '_graph.vtp'), ('spline', '.npz')):
        src = (src_split / k / f'{src_id}{suf}').resolve()
        assert src.is_file(), f'missing {src}'
        (dst_split / k / f'{dst_id}{suf}').symlink_to(src)


def _verify_npz_radii(npz_path: Path):
    with np.load(npz_path, allow_pickle=False) as z:
        assert 'guide_radius_mm' in z.files and 'node_radius_mm' in z.files, npz_path
        gr, nr = z['guide_radius_mm'], z['node_radius_mm']
        assert np.isfinite(gr).all() and (gr > 0).all(), (npz_path, 'bad guide_radius_mm')
        assert np.isfinite(nr).all() and (nr > 0).all(), (npz_path, 'bad node_radius_mm')
        return len(z['nodes']), gr, nr


def cmd_parse_combine(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    train57, gate, _ = _parse_cohorts()
    plan_t2 = json.loads(PLAN.read_text())['datasets'][PARSE_T2_ENTRY]
    ids_10 = list(plan_t2['train_ids'])
    val_ids = list(plan_t2['val_ids'])
    orig_kind = {r['sample_id']: r['kind'] for r in csv.DictReader(PARSE_ORIG_SEL.open())}
    want_art = sum(orig_kind[s] == 'artery' for s in ids_10)
    want_emp = sum(orig_kind[s] == 'empty' for s in ids_10)
    assert want_art + want_emp == len(ids_10) == 3226, (want_art, want_emp)

    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)

    INDEX_COLS = ('sample_id', 'patient_id', 'split', 'patch_index', 'start_d', 'start_h', 'start_w')
    index_rows = []
    # 1.0x from PARSE-t2pilot
    orig_index = {r['sample_id']: r for r in csv.DictReader((PARSE_BASE / 'patches/patch_index.csv').open())}
    max_nodes = 0
    stats_by_scale = {}
    gr_10, nr_10 = [], []
    for s in ids_10:
        assert s.split('_')[1] in set(train57) and s.split('_')[1] not in set(gate)
        _link_sample(PARSE_T2_CACHE / 'train', s, out / 'train', s)
        nn, gr, nr = _verify_npz_radii(out / 'train' / 'spline' / f'{s}.npz')
        max_nodes = max(max_nodes, nn)
        if len(gr):
            gr_10.append(gr.reshape(-1))
        if len(nr):
            nr_10.append(nr)
        index_rows.append({k: orig_index[s][k] for k in INDEX_COLS})
    stats_by_scale['1.0x'] = dict(
        patches=len(ids_10), artery=want_art, empty=want_emp,
        guide_radius_mm=_q(np.concatenate(gr_10)), node_radius_mm=_q(np.concatenate(nr_10)),
    )

    # 0.71x and 1.41x
    train_ids_all = list(ids_10)
    for tag, scale_label, cache_dir, sel_csv in (
        ('071', '0.71x', a.cache_071, a.sel_071),
        ('141', '1.41x', a.cache_141, a.sel_141),
    ):
        kind_map = {r['sample_id']: r['kind'] for r in csv.DictReader(sel_csv.open())}
        sub_index = {r['sample_id']: r for r in csv.DictReader((cache_dir / 'patch_index.csv').open())}
        surv = sorted(p.stem for p in (cache_dir / 'train' / 'spline').glob('*.npz'))
        art = sorted((s for s in surv if kind_map[s] == 'artery'), key=_parse_rank)
        emp = sorted((s for s in surv if kind_map[s] == 'empty'), key=_parse_rank)
        assert len(art) >= want_art and len(emp) >= want_emp, (scale_label, len(art), want_art, len(emp), want_emp)
        picked = sorted(art[:want_art] + emp[:want_emp])
        gr_l, nr_l = [], []
        for s in picked:
            pid = s.split('_')[1]
            assert pid in set(train57) and pid not in set(gate)
            ns = _rename_sid(s, tag)
            _link_sample(cache_dir / 'train', s, out / 'train', ns)
            nn, gr, nr = _verify_npz_radii(out / 'train' / 'spline' / f'{ns}.npz')
            max_nodes = max(max_nodes, nn)
            if len(gr):
                gr_l.append(gr.reshape(-1))
            if len(nr):
                nr_l.append(nr)
            row = {k: sub_index[s][k] for k in INDEX_COLS}
            row['sample_id'] = ns
            index_rows.append(row)
            train_ids_all.append(ns)
        stats_by_scale[scale_label] = dict(
            patches=len(picked), artery=want_art, empty=want_emp,
            guide_radius_mm=_q(np.concatenate(gr_l)), node_radius_mm=_q(np.concatenate(nr_l)),
        )

    # Validation split = 1.0x PARSE val patches
    for s in val_ids:
        _link_sample(PARSE_T2_CACHE / 'val', s, out / 'val', s)
        nn, _, _ = _verify_npz_radii(out / 'val' / 'spline' / f'{s}.npz')
        max_nodes = max(max_nodes, nn)
        index_rows.append({k: orig_index[s][k] for k in INDEX_COLS})

    # Metadata & source_index (for direction1_volume_decode & radius_head compatibility)
    for f in ('generation_config.json', 'source_manifest.json'):
        shutil.copy(PARSE_T2_CACHE / f, out / f)
    src_idx = out / 'source_index'
    src_idx.mkdir()
    shutil.copy(PARSE_T2_CACHE / 'generation_config.json', src_idx / 'generation_config.json')
    with (src_idx / 'patch_index.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(INDEX_COLS), lineterminator='\n')
        w.writeheader()
        w.writerows(index_rows)
    (out / 'simplify_manifest.json').write_text(json.dumps({'source': str(src_idx), 'min_edge_mm': 2.0}, indent=1) + '\n')

    res = dict(
        out=str(out), train_total=len(train_ids_all), val_total=len(val_ids),
        max_target_nodes=int(max_nodes),
        patients_train=len({s.split('_')[1] for s in train_ids_all}),
        patients_val=len({s.split('_')[1] for s in val_ids}),
        gate_patients_overlap=len(set(gate) & {s.split('_')[1] for s in train_ids_all}),
        scales=stats_by_scale,
    )
    assert res['gate_patients_overlap'] == 0
    (a.work / 'parse_t3_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


def cmd_ixi_combine(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    train123, val26 = _ixi_cohorts()
    plan_iso = json.loads(PLAN.read_text())['datasets'][IXI_ISO_ENTRY]
    ids_10 = list(plan_iso['train_ids'])
    val_ids = list(plan_iso['val_ids'])
    want = len(ids_10)
    assert want == 4096

    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)

    INDEX_COLS = ('sample_id', 'patient_id', 'split', 'patch_index', 'start_d', 'start_h', 'start_w')
    index_rows = []
    iso_orig_dir = Path(json.loads((IXI_ISO_CACHE / 'simplify_manifest.json').read_text())['source'])
    iso_index = {r['sample_id']: r for r in csv.DictReader((iso_orig_dir / 'patch_index.csv').open())}
    max_nodes = 0
    stats_by_scale = {}
    gr_10, nr_10 = [], []
    for s in ids_10:
        assert s.split('_')[1] in set(train123) and s.split('_')[1] not in set(val26)
        _link_sample(IXI_ISO_CACHE / 'train', s, out / 'train', s)
        nn, gr, nr = _verify_npz_radii(out / 'train' / 'spline' / f'{s}.npz')
        max_nodes = max(max_nodes, nn)
        if len(gr):
            gr_10.append(gr.reshape(-1))
        if len(nr):
            nr_10.append(nr)
        index_rows.append({k: iso_index[s][k] for k in INDEX_COLS})
    stats_by_scale['1.0x'] = dict(
        patches=len(ids_10), guide_radius_mm=_q(np.concatenate(gr_10)), node_radius_mm=_q(np.concatenate(nr_10)),
    )

    train_ids_all = list(ids_10)
    for tag, scale_label, cache_dir in (
        ('071', '0.71x', a.cache_071),
        ('141', '1.41x', a.cache_141),
    ):
        sub_index = {r['sample_id']: r for r in csv.DictReader((cache_dir / 'patch_index.csv').open())}
        surv = sorted((p.stem for p in (cache_dir / 'train' / 'spline').glob('*.npz')), key=lambda x: _ixi_rank(x, 'train'))
        assert len(surv) >= want, (scale_label, len(surv), want)
        picked = sorted(surv[:want])
        gr_l, nr_l = [], []
        for s in picked:
            pid = s.split('_')[1]
            assert pid in set(train123) and pid not in set(val26)
            ns = _rename_sid(s, tag)
            _link_sample(cache_dir / 'train', s, out / 'train', ns)
            nn, gr, nr = _verify_npz_radii(out / 'train' / 'spline' / f'{ns}.npz')
            max_nodes = max(max_nodes, nn)
            if len(gr):
                gr_l.append(gr.reshape(-1))
            if len(nr):
                nr_l.append(nr)
            row = {k: sub_index[s][k] for k in INDEX_COLS}
            row['sample_id'] = ns
            index_rows.append(row)
            train_ids_all.append(ns)
        stats_by_scale[scale_label] = dict(
            patches=len(picked), guide_radius_mm=_q(np.concatenate(gr_l)), node_radius_mm=_q(np.concatenate(nr_l)),
        )

    for s in val_ids:
        _link_sample(IXI_ISO_CACHE / 'val', s, out / 'val', s)
        nn, _, _ = _verify_npz_radii(out / 'val' / 'spline' / f'{s}.npz')
        max_nodes = max(max_nodes, nn)
        index_rows.append({k: iso_index[s][k] for k in INDEX_COLS})

    for f in ('generation_config.json', 'source_manifest.json'):
        shutil.copy(IXI_ISO_CACHE / f, out / f)
    src_idx = out / 'source_index'
    src_idx.mkdir()
    shutil.copy(IXI_ISO_CACHE / 'generation_config.json', src_idx / 'generation_config.json')
    with (src_idx / 'patch_index.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(INDEX_COLS), lineterminator='\n')
        w.writeheader()
        w.writerows(index_rows)
    (out / 'simplify_manifest.json').write_text(json.dumps({'source': str(src_idx), 'min_edge_mm': 2.0}, indent=1) + '\n')

    res = dict(
        out=str(out), train_total=len(train_ids_all), val_total=len(val_ids),
        max_target_nodes=int(max_nodes),
        patients_train=len({s.split('_')[1] for s in train_ids_all}),
        patients_val=len({s.split('_')[1] for s in val_ids}),
        val_patients_overlap=len(set(val26) & {s.split('_')[1] for s in train_ids_all}),
        scales=stats_by_scale,
    )
    assert res['val_patients_overlap'] == 0
    (a.work / 'ixi_t3_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


def cmd_plan(a):
    doc = json.loads(PLAN.read_text())
    bak_local = PLAN.with_name('plan.before-t3-aug-20261212.json')
    if not bak_local.exists():
        shutil.copy2(PLAN, bak_local)
    bak_work = a.work / 'plan.json.backup'
    if not bak_work.exists():
        shutil.copy2(PLAN, bak_work)

    if a.parse_cache and 'PARSE-t3-aug' not in doc['datasets']:
        base = doc['datasets'][PARSE_T2_ENTRY]
        stats = json.loads((a.work / 'parse_t3_cache.json').read_text())
        tr_ids = sorted(p.stem for p in (a.parse_cache / 'train' / 'spline').glob('*.npz'))
        va_ids = sorted(p.stem for p in (a.parse_cache / 'val' / 'spline').glob('*.npz'))
        assert len(tr_ids) == stats['train_total'] and set(va_ids) == set(base['val_ids'])
        doc['datasets']['PARSE-t3-aug'] = dict(
            root=str(a.parse_cache),
            train_ids=tr_ids,
            val_ids=list(base['val_ids']),
            monitor_train=list(base['monitor_train']),
            monitor_val=list(base['monitor_val']),
            max_target_nodes=int(stats['max_target_nodes']),
            full_train_count=len(tr_ids),
            full_val_count=len(va_ids),
            design=(
                'Track A T3 scale-augmented PARSE cache (12 Dec 2026; scripts/t3_aug_data_20261212.py): '
                '57 non-gate training patients at {0.355, 0.500, 0.705} mm (0.71x, 1.0x, 1.41x; 3,226 patches per scale = 9,678, '
                '75% artery / 25% empty; 1.0x reused from PARSE-t2pilot) + 1.0x validation patches (1,024); '
                'guide_radius_mm & node_radius_mm sampled in world mm from native PARSE GT trees.'
            ),
        )
        print('added PARSE-t3-aug:', len(tr_ids), len(va_ids), 'max_target_nodes=', stats['max_target_nodes'], flush=True)

    if a.ixi_cache and 'IXI-t3-aug' not in doc['datasets']:
        base = doc['datasets'][IXI_ISO_ENTRY]
        stats = json.loads((a.work / 'ixi_t3_cache.json').read_text())
        tr_ids = sorted(p.stem for p in (a.ixi_cache / 'train' / 'spline').glob('*.npz'))
        va_ids = sorted(p.stem for p in (a.ixi_cache / 'val' / 'spline').glob('*.npz'))
        assert len(tr_ids) == stats['train_total'] and set(va_ids) == set(base['val_ids'])
        doc['datasets']['IXI-t3-aug'] = dict(
            root=str(a.ixi_cache),
            train_ids=tr_ids,
            val_ids=list(base['val_ids']),
            monitor_train=list(base['monitor_train']),
            monitor_val=list(base['monitor_val']),
            max_target_nodes=int(stats['max_target_nodes']),
            full_train_count=len(tr_ids),
            full_val_count=len(va_ids),
            design=(
                'Track A T3 scale-augmented IXI cache (12 Dec 2026; scripts/t3_aug_data_20261212.py): '
                '123 train patients at {0.3328, 0.46875, 0.6609} mm (0.71x, 1.0x, 1.41x; 4,096 active patches per scale = 12,288; '
                '1.0x reused from IXI-t1-iso0469) + 1.0x validation patches (2,961); '
                'guide_radius_mm & node_radius_mm sampled in world mm from native IXI mask EDT ridge.'
            ),
        )
        print('added IXI-t3-aug:', len(tr_ids), len(va_ids), 'max_target_nodes=', stats['max_target_nodes'], flush=True)

    tmp = PLAN.with_name('plan.json.tmp-t3')
    tmp.write_text(json.dumps(doc, indent=1) + '\n')
    os.replace(tmp, PLAN)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('parse-resample')
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--train-0355', type=Path, required=True)
    p.add_argument('--train-0705', type=Path, required=True)
    p.add_argument('--gate-0355', type=Path, required=True)
    p.add_argument('--gate-0705', type=Path, required=True)
    p.add_argument('--workers-fine', type=int, default=10)
    p.add_argument('--workers-coarse', type=int, default=20)

    p = sub.add_parser('parse-select')
    p.add_argument('--index-dir', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--artery', type=int, default=2600)
    p.add_argument('--empty', type=int, default=808)

    p = sub.add_parser('ixi-resample')
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--train-03328', type=Path, required=True)
    p.add_argument('--train-06609', type=Path, required=True)
    p.add_argument('--tb-0332', type=Path, required=True)
    p.add_argument('--workers', type=int, default=20)

    p = sub.add_parser('ixi-select')
    p.add_argument('--index-dir', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--train-select', type=int, default=4600)

    p = sub.add_parser('active-index')
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--patches', type=Path, required=True)

    p = sub.add_parser('parse-radius')
    p.add_argument('--simp-dir', type=Path, required=True)
    p.add_argument('--sources', type=Path, required=True)
    p.add_argument('--out-cache', type=Path, required=True)
    p.add_argument('--summary', type=Path, default=None)
    p.add_argument('--workers', type=int, default=12)

    p = sub.add_parser('ixi-radius')
    p.add_argument('--simp-dir', type=Path, required=True)
    p.add_argument('--sources', type=Path, required=True)
    p.add_argument('--out-cache', type=Path, required=True)
    p.add_argument('--summary', type=Path, default=None)
    p.add_argument('--workers', type=int, default=20)

    p = sub.add_parser('parse-combine')
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--cache-071', type=Path, required=True)
    p.add_argument('--sel-071', type=Path, required=True)
    p.add_argument('--cache-141', type=Path, required=True)
    p.add_argument('--sel-141', type=Path, required=True)
    p.add_argument('--out-cache', type=Path, required=True)

    p = sub.add_parser('ixi-combine')
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--cache-071', type=Path, required=True)
    p.add_argument('--cache-141', type=Path, required=True)
    p.add_argument('--out-cache', type=Path, required=True)

    p = sub.add_parser('plan')
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--parse-cache', type=Path, default=None)
    p.add_argument('--ixi-cache', type=Path, default=None)

    a = ap.parse_args()
    if hasattr(a, 'work') and a.work:
        a.work.mkdir(parents=True, exist_ok=True)
    {
        'parse-resample': cmd_parse_resample,
        'parse-select': cmd_parse_select,
        'ixi-resample': cmd_ixi_resample,
        'ixi-select': cmd_ixi_select,
        'active-index': cmd_active_index,
        'parse-radius': cmd_parse_radius,
        'ixi-radius': cmd_ixi_radius,
        'parse-combine': cmd_parse_combine,
        'ixi-combine': cmd_ixi_combine,
        'plan': cmd_plan,
    }[a.cmd](a)


if __name__ == '__main__':
    main()
