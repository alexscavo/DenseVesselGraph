#!/usr/bin/env python3
"""T1 isotropic-resampling experiment on IXI (11 Dec 2026): build native & iso0469 caches + plan entries.

Subcommands:
  native         Build IXI-t1-native cache from IXI-simp2-radius, adding node_radius_mm (N,) from native mask EDT ridge.
  resample       Resample all 149 IXI train+val volumes to 0.46875^3 mm (axis-preserving, t4_resample_20261209.target_grid),
                 write provenance.json + patient_split.csv, and verify inside_mask_share > 0.97.
  select-active  Filter index_grid/patch_index.csv to active patches, hash-rank as prepare_transfer_splines.py, write selection CSV.
  active-index   Write active_train_index.csv and active_val_index.csv from materialized patches.
  iso-radius     Build IXI-t1-iso0469 cache from simp2_iso0469, adding guide_radius_mm & node_radius_mm sampled in world mm
                 from the NATIVE mask EDT ridge (avoids NN quantization on 1-voxel vessels).
  plan           Back up plan.json and add IXI-t1-native and IXI-t1-iso0469 entries.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
IXI = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI')
NATIVE_SRC = IXI / 'vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_restored_20261209'
NATIVE_RADIUS_CACHE = IXI / 'radius_cache_20261209'
NATIVE_INDEX = IXI / 'transfer_splines_k8_loops_20261105/patch_index.csv'
BASE_ENTRY = 'IXI-simp2-radius'
SIZE = 64
ISO_VOX = (0.46875, 0.46875, 0.46875)


def rank_row(row):
    return hashlib.sha256(('364505/' + row['split'] + '/' + row['sample_id']).encode()).digest()


def _q(x, ps=(1, 10, 25, 50, 75, 90, 99, 100)):
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}


def _native_patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    patient, items, out = job
    img = nib.load(str(NATIVE_SRC / 'seg' / f'{patient}.nii.gz'))
    vol = np.asarray(img.dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)
    ridge = maximum_filter(edt, size=3)
    shape = np.array(vol.shape)
    min_r = float(min(zooms))
    mismatch, fallback, node_rad = 0, 0, {'train': [], 'val': []}
    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = NATIVE_RADIUS_CACHE / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        start = np.array(start)
        assert (start >= 0).all() and (start + SIZE <= shape).all(), (s, start, shape)
        crop = vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        patch = np.asarray(nib.load(str(NATIVE_RADIUS_CACHE / split / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            mismatch += 1
        d = dict(np.load(NATIVE_RADIUS_CACHE / split / 'spline' / f'{s}.npz', allow_pickle=False))
        assert 'guide_radius_mm' in d, s
        n = d['nodes'].astype(float)
        if len(n):
            idx = np.clip(np.round(start + n * SIZE).astype(int), 0, shape - 1)
            r = ridge[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float32)
            bad = (~np.isfinite(r)) | (r <= 0)
            if bad.any():
                fallback += int(bad.sum())
                r = np.where(bad, min_r, r).astype(np.float32)
            d['node_radius_mm'] = r
            node_rad[split].append(r)
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)
        np.savez(out / split / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    return patient, len(items), mismatch, fallback, {k: cat(v) for k, v in node_rad.items()}


def cmd_native(a):
    plan = json.loads(PLAN.read_text())['datasets'][BASE_ENTRY]
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    index = {r['sample_id']: r for r in csv.DictReader(NATIVE_INDEX.open())}
    by_patient = defaultdict(list)
    for split, ids in (('train', plan['train_ids']), ('val', plan['val_ids'])):
        for s in ids:
            row = index[s]
            assert row['split'] == split, (s, row['split'], split)
            by_patient[row['patient_id']].append((s, split, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for split in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / split / k).mkdir(parents=True)
    jobs = [(p, items, out) for p, items in sorted(by_patient.items())]
    mismatch, fallback, n_patches, nr = 0, 0, 0, {'train': [], 'val': []}
    with Pool(a.workers) as pool:
        for k, (patient, count, mm, fb, rad) in enumerate(pool.imap_unordered(_native_patient_job, jobs)):
            n_patches += count
            mismatch += mm
            fallback += fb
            for sp in nr:
                nr[sp].append(rad[sp])
            if (k + 1) % 25 == 0 or (k + 1) == len(jobs):
                print(f'native {k + 1}/{len(jobs)} ({patient}): patches={n_patches}, mm={mismatch}, fb={fallback}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (NATIVE_RADIUS_CACHE / f).exists():
            shutil.copy(NATIVE_RADIUS_CACHE / f, out / f)
    res = dict(out=str(out), patients=len(jobs), patches=n_patches, crop_mismatches=mismatch, node_fallback_count=fallback)
    for sp in ('train', 'val'):
        x = np.concatenate(nr[sp]) if nr[sp] else np.zeros(0)
        res[f'node_radius_mm_{sp}'] = dict(_q(x), count=int(len(x)), zero_share=float((x <= 0).mean()) if len(x) else None)
    (a.work / 't1_native_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in native cache')


def _resample_one(job):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from t4_resample_20261209 import target_grid
    import vessel_graph_tool as VT
    pid, out = job
    native_scale = None
    for k, order, dt in (('raw', 1, np.float32), ('seg', 0, np.uint8)):
        img = nib.load(str(NATIVE_SRC / k / f'{pid}.nii.gz'))
        if k == 'seg':
            native_scale = float(np.prod(np.linalg.norm(img.affine[:3, :3], axis=0)) ** (1.0 / 3.0))
        x = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine)
        shape, aff = target_grid(img, ISO_VOX)
        r = resample_from_to(x, (shape, aff), order=order)
        y = nib.Nifti1Image(np.asarray(r.dataobj).astype(dt), aff)
        y.header.set_xyzt_units('mm')
        y.set_qform(aff, 1)
        y.set_sform(aff, 1)
        assert nib.aff2axcodes(aff) == nib.aff2axcodes(img.affine), (pid, k)
        nib.save(y, str(out / k / f'{pid}.nii.gz'))
        if k == 'seg':
            seg_data = np.asarray(y.dataobj) > 0
            seg_aff = aff
            out_shape = shape
    link = out / 'graphs' / 'adaptive' / pid
    if not link.exists():
        os.symlink(os.path.realpath(NATIVE_SRC / 'graphs' / 'adaptive' / pid), link)
    # Check inside_mask_share on resampled seg using world-mm GT graph curves
    g = VT.VesselGraph.from_doc(VT.import_source(link, image=out / 'seg' / f'{pid}.nii.gz'))
    pts = [g.curve(i, 0.5) for i in range(len(g.edges))]
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(pts):
        inv = np.linalg.inv(seg_aff)
        vox = np.clip(np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(seg_data.shape) - 1)
        inside = int(seg_data[vox[:, 0], vox[:, 1], vox[:, 2]].sum())
        total = int(len(pts))
    else:
        inside, total = 0, 0
    return pid, out_shape, native_scale, inside, total


def cmd_resample(a):
    plan = json.loads(PLAN.read_text())['datasets'][BASE_ENTRY]
    index = {r['sample_id']: r for r in csv.DictReader(NATIVE_INDEX.open())}
    split_map = {}
    for split, ids in (('train', plan['train_ids']), ('val', plan['val_ids'])):
        for s in ids:
            pid = index[s]['patient_id']
            assert split_map.get(pid, split) == split
            split_map[pid] = split
    pids = sorted(split_map)
    assert len(pids) == 149, f'Expected 149 train+val IXI patients, got {len(pids)}'
    out = a.out_sources
    for k in ('raw', 'seg', 'graphs/adaptive'):
        (out / k).mkdir(parents=True, exist_ok=True)
    # Write exact train/val split CSV (no test!)
    with (out / 'patient_split.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['patient_id', 'split'])
        for pid in pids:
            w.writerow([pid, split_map[pid]])
    native_scales, tot_in, tot_pts, per_share = [], 0, 0, {}
    with Pool(a.workers) as pool:
        for k, (pid, shape, ns, ins, tot) in enumerate(pool.imap_unordered(_resample_one, [(p, out) for p in pids])):
            native_scales.append(ns)
            tot_in += ins
            tot_pts += tot
            per_share[pid] = ins / max(1, tot)
            if (k + 1) % 25 == 0 or (k + 1) == len(pids):
                print(f'resample {k + 1}/{len(pids)} ({pid} -> {shape}): cum inside_mask_share={tot_in / max(1, tot_pts):.4f}', flush=True)
    prov = {
        'resampled_from': str(NATIVE_SRC),
        'target_voxel_mm': list(ISO_VOX),
        'native_voxel_radius_scale_mm': float(np.median(native_scales)),
    }
    (out / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
    (out / 'README.txt').write_text(f'IXI train+val resampled to {ISO_VOX} mm (11 Dec 2026, T1 experiment)\n')
    overall = tot_in / max(1, tot_pts)
    min_pid = min(per_share, key=per_share.get)
    res = dict(out=str(out), patients=len(pids), train=sum(v == 'train' for v in split_map.values()),
               val=sum(v == 'val' for v in split_map.values()), target_voxel_mm=list(ISO_VOX),
               inside_mask_share=overall, min_patient_share=dict(patient=min_pid, share=per_share[min_pid]),
               total_curve_points=tot_pts)
    (a.work / 't1_iso0469_resample.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if overall <= 0.97:
        raise SystemExit(f'inside_mask_share {overall:.4f} <= 0.97!')


def cmd_select_active(a):
    rows = list(csv.DictReader((a.index_dir / 'patch_index.csv').open()))
    by_split = {'train': [], 'val': []}
    for r in rows:
        if r['split'] not in by_split:
            continue
        if int(r['foreground_voxels']) > 0 and int(r['node_count']) > 0 and int(r['edge_count']) > 0:
            by_split[r['split']].append(r)
    chosen = []
    for sp, lim in (('train', a.train_select), ('val', a.val_select)):
        ranked = sorted(by_split[sp], key=rank_row)
        print(f'select-active {sp}: {len(ranked)} active patches -> taking {min(len(ranked), lim)}', flush=True)
        assert len(ranked) >= lim, f'Not enough active {sp} patches: {len(ranked)} < {lim}'
        chosen.extend(ranked[:lim])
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
    for sp in ('train', 'val'):
        sp_rows = [r for r in rows if r['split'] == sp and r['sample_id'] in sel_ids]
        for r in sp_rows:
            sid = r['sample_id']
            assert (a.patches / sp / 'raw' / f'{sid}_data.nii.gz').is_file(), f'missing {sid} raw'
            assert (a.patches / sp / 'seg' / f'{sid}_seg.nii.gz').is_file(), f'missing {sid} seg'
        out_csv = a.patches / f'active_{sp}_index.csv'
        with out_csv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            w.writeheader()
            w.writerows(sp_rows)
        print(f'wrote {len(sp_rows)} rows to {out_csv}', flush=True)


def _iso_radius_patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    patient, items, simp_dir, iso_sources, out = job
    # Native mask EDT ridge (avoids NN resampling quantization on 1-voxel vessels)
    nat_img = nib.load(str(NATIVE_SRC / 'seg' / f'{patient}.nii.gz'))
    nat_vol = np.asarray(nat_img.dataobj) > 0
    nat_zooms = tuple(float(z) for z in nat_img.header.get_zooms()[:3])
    nat_edt = distance_transform_edt(nat_vol, sampling=nat_zooms).astype(np.float32)
    nat_ridge = maximum_filter(nat_edt, size=3)
    nat_aff = nat_img.affine
    nat_inv = np.linalg.inv(nat_aff)
    nat_shape = np.array(nat_vol.shape)
    min_r = float(min(nat_zooms))

    # Resampled seg for crop verification and world-mm transform
    iso_img = nib.load(str(iso_sources / 'seg' / f'{patient}.nii.gz'))
    iso_vol = np.asarray(iso_img.dataobj) > 0
    iso_aff = iso_img.affine
    iso_shape = np.array(iso_vol.shape)

    mismatch, g_fb, n_fb = 0, 0, 0
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}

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
        return r, fb

    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = simp_dir / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        start = np.array(start, dtype=int)
        assert (start >= 0).all() and (start + SIZE <= iso_shape).all(), (s, start, iso_shape)
        crop = iso_vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        patch = np.asarray(nib.load(str(simp_dir / split / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            mismatch += 1
        d = dict(np.load(simp_dir / split / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)
        if len(g):
            r, fb = sample_native_ridge(g.reshape(-1, 3), start)
            g_fb += fb
            d['guide_radius_mm'] = r.reshape(len(g), 64).astype(np.float32)
            g_rad[split].append(r)
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)
        n = d['nodes'].astype(float)
        if len(n):
            r, fb = sample_native_ridge(n, start)
            n_fb += fb
            d['node_radius_mm'] = r.astype(np.float32)
            n_rad[split].append(r)
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)
        np.savez(out / split / 'spline' / f'{s}.npz', **d)

    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    return (patient, len(items), mismatch, g_fb, n_fb,
            {k: cat(v) for k, v in g_rad.items()}, {k: cat(v) for k, v in n_rad.items()})


def cmd_iso_radius(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    simp_manifest = json.loads((a.simp_dir / 'simplify_manifest.json').read_text())
    splines_dir = Path(simp_manifest['source'])
    index = {r['sample_id']: r for r in csv.DictReader((splines_dir / 'patch_index.csv').open())}
    by_patient = defaultdict(list)
    for sp in ('train', 'val'):
        for p in sorted((a.simp_dir / sp / 'spline').glob('*.npz')):
            s = p.stem
            row = index[s]
            assert row['split'] == sp
            by_patient[row['patient_id']].append((s, sp, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)
    jobs = [(p, items, a.simp_dir, a.iso_sources, out) for p, items in sorted(by_patient.items())]
    mismatch, g_fb, n_fb, n_patches = 0, 0, 0, 0
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}
    with Pool(a.workers) as pool:
        for k, (patient, count, mm, gfb, nfb, gr, nr) in enumerate(pool.imap_unordered(_iso_radius_patient_job, jobs)):
            n_patches += count
            mismatch += mm
            g_fb += gfb
            n_fb += nfb
            for sp in ('train', 'val'):
                g_rad[sp].append(gr[sp])
                n_rad[sp].append(nr[sp])
            if (k + 1) % 25 == 0 or (k + 1) == len(jobs):
                print(f'iso-radius {k + 1}/{len(jobs)} ({patient}): patches={n_patches}, mm={mismatch}, g_fb={g_fb}, n_fb={n_fb}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (a.simp_dir / f).exists():
            shutil.copy(a.simp_dir / f, out / f)
    res = dict(out=str(out), patients=len(jobs), patches=n_patches, crop_mismatches=mismatch,
               guide_fallback_count=g_fb, node_fallback_count=n_fb)
    for sp in ('train', 'val'):
        gx = np.concatenate(g_rad[sp]) if g_rad[sp] else np.zeros(0)
        nx = np.concatenate(n_rad[sp]) if n_rad[sp] else np.zeros(0)
        res[f'guide_radius_mm_{sp}'] = dict(_q(gx), points=int(len(gx)), zero_share=float((gx <= 0).mean()) if len(gx) else None)
        res[f'node_radius_mm_{sp}'] = dict(_q(nx), count=int(len(nx)), zero_share=float((nx <= 0).mean()) if len(nx) else None)
    (a.work / 't1_iso0469_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in iso0469 cache')


def cmd_plan(a):
    doc = json.loads(PLAN.read_text())
    bak = a.work / 'plan.json.backup'
    if not bak.exists():
        shutil.copy(PLAN, bak)
    base = doc['datasets'][BASE_ENTRY]

    if 'IXI-t1-native' not in doc['datasets']:
        e_nat = dict(base)
        e_nat.update(
            root=str(a.native_cache),
            design=base['design'] + '; plus node_radius_mm (per node, mm, native mask EDT ridge) for --sigma-radius-scale (11 Dec 2026, T1)',
        )
        doc['datasets']['IXI-t1-native'] = e_nat
        print('added IXI-t1-native:', len(e_nat['train_ids']), len(e_nat['val_ids']), flush=True)

    if 'IXI-t1-iso0469' not in doc['datasets']:
        iso = a.iso_cache
        tr_ids = sorted(p.stem for p in (iso / 'train' / 'spline').glob('*.npz'))
        va_ids = sorted(p.stem for p in (iso / 'val' / 'spline').glob('*.npz'))
        max_n = 0
        for sp, ids in (('train', tr_ids), ('val', va_ids)):
            for s in ids:
                with np.load(iso / sp / 'spline' / f'{s}.npz') as z:
                    max_n = max(max_n, len(z['nodes']))
        rng = random.Random(364505)
        mon_tr = rng.sample(tr_ids, min(len(base['monitor_train']), len(tr_ids)))
        mon_va = rng.sample(va_ids, min(len(base['monitor_val']), len(va_ids)))
        e_iso = dict(
            root=str(iso),
            train_ids=tr_ids,
            val_ids=va_ids,
            monitor_train=mon_tr,
            monitor_val=mon_va,
            max_target_nodes=int(max_n),
            full_train_count=len(tr_ids),
            full_val_count=len(va_ids),
            design='IXI train+val resampled to 0.46875^3 mm (axis-preserving, t4_resample_20261209), 64^3 patches (stride 40, pad 0, legacy_mad_clip_v1), K8 loop-subdivided, simplified at 2.0 mm, plus guide_radius_mm & node_radius_mm sampled in world mm from native mask EDT ridge (11 Dec 2026, T1)',
        )
        doc['datasets']['IXI-t1-iso0469'] = e_iso
        print('added IXI-t1-iso0469:', len(tr_ids), len(va_ids), 'max_target_nodes', max_n, flush=True)

    PLAN.write_text(json.dumps(doc, indent=1) + '\n')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('native')
    p1.add_argument('--work', type=Path, required=True)
    p1.add_argument('--out-cache', type=Path, required=True)
    p1.add_argument('--workers', type=int, default=16)

    p2 = sub.add_parser('resample')
    p2.add_argument('--work', type=Path, required=True)
    p2.add_argument('--out-sources', type=Path, required=True)
    p2.add_argument('--workers', type=int, default=16)

    p3 = sub.add_parser('select-active')
    p3.add_argument('--index-dir', type=Path, required=True)
    p3.add_argument('--selection', type=Path, required=True)
    p3.add_argument('--train-select', type=int, default=4500)
    p3.add_argument('--val-select', type=int, default=3200)

    p4 = sub.add_parser('active-index')
    p4.add_argument('--selection', type=Path, required=True)
    p4.add_argument('--patches', type=Path, required=True)

    p5 = sub.add_parser('iso-radius')
    p5.add_argument('--work', type=Path, required=True)
    p5.add_argument('--simp-dir', type=Path, required=True)
    p5.add_argument('--iso-sources', type=Path, required=True)
    p5.add_argument('--out-cache', type=Path, required=True)
    p5.add_argument('--workers', type=int, default=16)

    p6 = sub.add_parser('plan')
    p6.add_argument('--work', type=Path, required=True)
    p6.add_argument('--native-cache', type=Path, required=True)
    p6.add_argument('--iso-cache', type=Path, required=True)

    a = ap.parse_args()
    if hasattr(a, 'work') and a.work:
        a.work.mkdir(parents=True, exist_ok=True)
    dict(native=cmd_native, resample=cmd_resample, **{'select-active': cmd_select_active, 'active-index': cmd_active_index, 'iso-radius': cmd_iso_radius}, plan=cmd_plan)[a.cmd](a)


if __name__ == '__main__':
    main()
