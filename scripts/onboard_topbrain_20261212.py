#!/usr/bin/env python3
"""CPU onboarding helper for TopBrainCTA-iso0484 and TopBrainMRA-iso0332 (12 Dec 2026).

Subcommands:
  resample       Resample exact train+val patients from plan.json via t4_resample_20261209.py,
                 enforce xyzt_units='mm', write patient_split.csv (train+val only),
                 and verify inside_mask_share > 0.97.
  select-active  Select all active patches (foreground_voxels > 0, node_count > 0, edge_count > 0)
                 from index_dir/patch_index.csv into selection.csv.
  active-index   Verify materialized raw/seg patches and write active_train_index.csv & active_val_index.csv.
  iso-radius     Build final cache from simp_dir, adding guide_radius_mm & node_radius_mm sampled in
                 world mm from the NATIVE mask EDT ridge; verify crop_mismatches == 0 and finite > 0 radii.
  plan-entry     Write a standalone JSON plan entry dict (never touches plan.json).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
SIZE = 64


def rank_row(row):
    return hashlib.sha256(('364505/' + row['split'] + '/' + row['sample_id']).encode()).digest()


def _q(x, ps=(1, 10, 25, 50, 75, 90, 99, 100)):
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}


def _fix_units(path):
    import nibabel as nib
    img = nib.load(str(path))
    if img.header.get_xyzt_units()[0] != 'mm':
        img.header.set_xyzt_units('mm')
        nib.save(img, str(path))
        return 1
    return 0


def _check_inside_one(job):
    import nibabel as nib
    import vessel_graph_tool as VT
    pid, out = job
    seg_path = out / 'seg' / f'{pid}.nii.gz'
    link = out / 'graphs' / 'adaptive' / pid
    img = nib.load(str(seg_path))
    assert img.header.get_xyzt_units()[0] == 'mm', (pid, img.header.get_xyzt_units())
    seg_data = np.asarray(img.dataobj) > 0
    seg_aff = img.affine
    g = VT.VesselGraph.from_doc(VT.import_source(link, image=seg_path))
    pts = [g.curve(i, 0.5) for i in range(len(g.edges))]
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(pts):
        inv = np.linalg.inv(seg_aff)
        vox = np.clip(np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, np.array(seg_data.shape) - 1)
        inside = int(seg_data[vox[:, 0], vox[:, 1], vox[:, 2]].sum())
        total = int(len(pts))
    else:
        inside, total = 0, 0
    return pid, list(seg_data.shape), [round(float(z), 6) for z in img.header.get_zooms()[:3]], inside, total


def cmd_resample(a):
    plan = json.loads(PLAN.read_text())['datasets'][a.base_entry]
    split_map = {}
    for split, key in (('train', 'train_ids'), ('val', 'val_ids')):
        for s in plan[key]:
            pid = s.split('_')[1]
            assert split_map.get(pid, split) == split, (pid, split_map.get(pid), split)
            split_map[pid] = split
    pids = sorted(split_map)
    if a.expected_patients:
        assert len(pids) == a.expected_patients, f'Expected {a.expected_patients} patients, got {len(pids)}'
    for pid in pids:
        assert (a.native_src / 'raw' / f'{pid}.nii.gz').is_file(), f'Missing raw {pid}'
        assert (a.native_src / 'seg' / f'{pid}.nii.gz').is_file(), f'Missing seg {pid}'
        assert (a.native_src / 'graphs' / 'adaptive' / pid / 'graph.vvg').is_file(), f'Missing graph {pid}'

    out = a.out_sources
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, '-u', str(ROOT / 'scripts/t4_resample_20261209.py'),
        str(a.native_src), str(out), *(str(v) for v in a.vox), *pids,
    ]
    print('running:', ' '.join(cmd[:10]), f'... ({len(pids)} pids)', flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)

    nifti_paths = sorted((out / 'raw').glob('*.nii.gz')) + sorted((out / 'seg').glob('*.nii.gz'))
    with Pool(min(a.workers, len(nifti_paths))) as pool:
        fixed = sum(pool.map(_fix_units, nifti_paths))
    print(f'ensured xyzt_units=mm on {len(nifti_paths)} files ({fixed} updated)', flush=True)

    with (out / 'patient_split.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['patient_id', 'split'])
        for pid in pids:
            w.writerow([pid, split_map[pid]])

    tot_in, tot_pts, per_share, shapes, zooms_set = 0, 0, {}, {}, set()
    with Pool(min(a.workers, len(pids))) as pool:
        for pid, shp, zms, ins, tot in pool.imap_unordered(_check_inside_one, [(p, out) for p in pids]):
            tot_in += ins
            tot_pts += tot
            per_share[pid] = ins / max(1, tot)
            shapes[pid] = shp
            zooms_set.add(tuple(zms))
    overall = tot_in / max(1, tot_pts)
    min_pid = min(per_share, key=per_share.get)
    res = dict(
        tag=a.tag,
        base_entry=a.base_entry,
        native_src=str(a.native_src),
        out=str(out),
        patients=len(pids),
        train=sum(v == 'train' for v in split_map.values()),
        val=sum(v == 'val' for v in split_map.values()),
        train_pids=sorted(p for p, v in split_map.items() if v == 'train'),
        val_pids=sorted(p for p, v in split_map.items() if v == 'val'),
        target_voxel_mm=[float(v) for v in a.vox],
        observed_zooms_mm=[list(z) for z in sorted(zooms_set)],
        inside_mask_share=overall,
        min_patient_share=dict(patient=min_pid, share=per_share[min_pid]),
        per_patient_share=per_share,
        total_curve_points=tot_pts,
    )
    (a.work / f'{a.tag}_resample.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'per_patient_share'}, indent=1), flush=True)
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
    for sp, lim in (('train', a.train_limit), ('val', a.val_limit)):
        ranked = sorted(by_split[sp], key=rank_row)
        take = ranked if lim <= 0 else ranked[:lim]
        print(f'select-active {sp}: {len(ranked)} active patches -> taking {len(take)} (limit={lim})', flush=True)
        if lim > 0:
            assert len(ranked) >= lim, f'Not enough active {sp} patches: {len(ranked)} < {lim}'
        chosen.extend(take)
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
    patient, items, native_src, simp_dir, iso_sources, out = job
    nat_img = nib.load(str(native_src / 'seg' / f'{patient}.nii.gz'))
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
    jobs = [(p, items, a.native_src, a.simp_dir, a.iso_sources, out) for p, items in sorted(by_patient.items())]
    mismatch, g_fb, n_fb, n_patches = 0, 0, 0, 0
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}
    with Pool(min(a.workers, len(jobs))) as pool:
        for k, (patient, count, mm, gfb, nfb, gr, nr) in enumerate(pool.imap_unordered(_iso_radius_patient_job, jobs)):
            n_patches += count
            mismatch += mm
            g_fb += gfb
            n_fb += nfb
            for sp in ('train', 'val'):
                g_rad[sp].append(gr[sp])
                n_rad[sp].append(nr[sp])
            print(f'iso-radius {k + 1}/{len(jobs)} ({patient}): patches={count}, mm={mm}, g_fb={gfb}, n_fb={nfb}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (a.simp_dir / f).exists():
            shutil.copy(a.simp_dir / f, out / f)
    res = dict(tag=a.tag, out=str(out), patients=len(jobs), patches=n_patches, crop_mismatches=mismatch,
               guide_fallback_count=g_fb, node_fallback_count=n_fb)
    for sp in ('train', 'val'):
        gx = np.concatenate(g_rad[sp]) if g_rad[sp] else np.zeros(0)
        nx = np.concatenate(n_rad[sp]) if n_rad[sp] else np.zeros(0)
        res[f'guide_radius_mm_{sp}'] = dict(
            _q(gx), points=int(len(gx)),
            zero_share=float((gx <= 0).mean()) if len(gx) else None,
            all_finite=bool(np.isfinite(gx).all()),
        )
        res[f'node_radius_mm_{sp}'] = dict(
            _q(nx), count=int(len(nx)),
            zero_share=float((nx <= 0).mean()) if len(nx) else None,
            all_finite=bool(np.isfinite(nx).all()),
        )
    (a.work / f'{a.tag}_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in {a.tag} cache')
    for sp in ('train', 'val'):
        for key in (f'guide_radius_mm_{sp}', f'node_radius_mm_{sp}'):
            assert res[key]['all_finite'] and res[key]['zero_share'] == 0.0, (key, res[key])


def cmd_plan_entry(a):
    base = json.loads(PLAN.read_text())['datasets'][a.base_entry]
    iso = a.out_cache
    tr_ids = sorted(p.stem for p in (iso / 'train' / 'spline').glob('*.npz'))
    va_ids = sorted(p.stem for p in (iso / 'val' / 'spline').glob('*.npz'))
    max_n = 0
    loops_tr = 0
    loops_va = 0
    for sp, ids in (('train', tr_ids), ('val', va_ids)):
        for s in ids:
            with np.load(iso / sp / 'spline' / f'{s}.npz') as z:
                max_n = max(max_n, len(z['nodes']))
                has_loop = bool('inserted' in z.files and z['inserted'].any())
                if sp == 'train':
                    loops_tr += int(has_loop)
                else:
                    loops_va += int(has_loop)
    rng = random.Random(364505)
    mon_tr = rng.sample(tr_ids, min(len(base['monitor_train']), len(tr_ids)))
    mon_va = rng.sample(va_ids, min(len(base['monitor_val']), len(va_ids)))
    entry = dict(
        root=str(iso),
        train_ids=tr_ids,
        val_ids=va_ids,
        monitor_train=mon_tr,
        monitor_val=mon_va,
        max_target_nodes=int(max_n),
        full_train_count=len(tr_ids),
        full_val_count=len(va_ids),
        loop_training_patches=loops_tr,
        loop_validation_patches=loops_va,
        design=a.design,
    )
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps({a.new_entry: entry}, indent=1) + '\n')
    print(f'wrote {a.out_json}: {a.new_entry} train={len(tr_ids)} val={len(va_ids)} max_target_nodes={max_n}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('resample')
    p1.add_argument('--work', type=Path, required=True)
    p1.add_argument('--tag', required=True)
    p1.add_argument('--base-entry', required=True)
    p1.add_argument('--native-src', type=Path, required=True)
    p1.add_argument('--out-sources', type=Path, required=True)
    p1.add_argument('--vox', type=float, nargs=3, required=True)
    p1.add_argument('--expected-patients', type=int, default=20)
    p1.add_argument('--workers', type=int, default=20)

    p2 = sub.add_parser('select-active')
    p2.add_argument('--index-dir', type=Path, required=True)
    p2.add_argument('--selection', type=Path, required=True)
    p2.add_argument('--train-limit', type=int, default=0)
    p2.add_argument('--val-limit', type=int, default=0)

    p3 = sub.add_parser('active-index')
    p3.add_argument('--selection', type=Path, required=True)
    p3.add_argument('--patches', type=Path, required=True)

    p4 = sub.add_parser('iso-radius')
    p4.add_argument('--work', type=Path, required=True)
    p4.add_argument('--tag', required=True)
    p4.add_argument('--native-src', type=Path, required=True)
    p4.add_argument('--simp-dir', type=Path, required=True)
    p4.add_argument('--iso-sources', type=Path, required=True)
    p4.add_argument('--out-cache', type=Path, required=True)
    p4.add_argument('--workers', type=int, default=20)

    p5 = sub.add_parser('plan-entry')
    p5.add_argument('--base-entry', required=True)
    p5.add_argument('--new-entry', required=True)
    p5.add_argument('--out-cache', type=Path, required=True)
    p5.add_argument('--design', required=True)
    p5.add_argument('--out-json', type=Path, required=True)

    a = ap.parse_args()
    if hasattr(a, 'work') and a.work:
        a.work.mkdir(parents=True, exist_ok=True)
    dict(
        resample=cmd_resample,
        **{'select-active': cmd_select_active, 'active-index': cmd_active_index, 'iso-radius': cmd_iso_radius, 'plan-entry': cmd_plan_entry},
    )[a.cmd](a)


if __name__ == '__main__':
    main()
