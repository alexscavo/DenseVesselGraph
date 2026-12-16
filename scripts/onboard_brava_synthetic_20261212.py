#!/usr/bin/env python3
"""CPU onboarding helper for BRAVA-simp2-radius and SyntheticMRI-simp2-radius (12 Dec 2026).

Subcommands:
  brava-prepare   Build Brava_restored_20261212/sources for the 47 train+val subjects ONLY
                  (from untarred Brava.tar.zst), audit legacy vs nonzero-mad normalization,
                  and re-run radius_distribution_20261209 on BRAVA-simp2 (16 & 39 train subjects).
  brava-radius    Build BRAVA-simp2-radius cache from a base cache + restored SWCs, adding
                  guide_radius_mm & node_radius_mm from native SWC physical radii (mm).
  synth-radius    Build SyntheticMRI-simp2-radius cache from SyntheticMRI-simp2 + $STORE segs,
                  accounting for pad=[5,5,5] / crop_size=[54,54,54], adding guide_radius_mm
                  & node_radius_mm from mask EDT ridge (mm).
  plan-entry      Write a standalone JSON plan entry dict (never touches plan.json).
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
STORE = Path(os.environ.get('STORE', '/lustre/fsstor/projects/rech/vnc/upz25mj'))
SIZE = 64
BRAVA_TRACER_UNITS = 0.62


def _q(x, ps=(1, 10, 25, 50, 75, 90, 99, 100)):
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def _brava_subject_job(job):
    import nibabel as nib
    from scripts.generate_synthetic_mri_dataset import (
        normalize_vessel_image,
        normalize_vessel_image_nonzero,
    )
    from scripts.ixi_vessel_graph import write_source_graph
    from scripts.prepare_brava import (
        TRACER_UNITS_PER_VOXEL,
        canonical,
        compact_graph,
        dense_graph,
        read_swc,
        swc_to_voxel,
    )

    pid, subj, split, orig_root, out_src, old_graph_dir, reflect_x = job
    img_p = orig_root / 'brains' / f'{subj}.nii.gz'
    msk_p = orig_root / 'mask_hull' / f'sub-{subj}_space-MRA_desc-brain_mask.nii.gz'
    assert img_p.is_file() and msk_p.is_file(), (pid, subj, img_p, msk_p)

    # Pick valid primary SWC (same rule as prepare_brava.py: original unless invalid, else colorcoded)
    variants = {}
    for cand in sorted((orig_root / 'swc_files').glob('*.swc')):
        if canonical(cand.name) == subj:
            key = 'colorcoded' if '_ColorCoded' in cand.name else 'original'
            variants[key] = cand
    primary_swc = None
    for key in ('original', 'colorcoded'):
        cand = variants.get(key)
        if cand is not None and cand.is_file():
            try:
                read_swc(cand)
                primary_swc = cand
                break
            except (ValueError, AssertionError):
                continue
    assert primary_swc is not None, f'No valid SWC for {subj} (variants={variants})'

    img = nib.load(str(img_p))
    msk_img = nib.load(str(msk_p))
    assert img.shape == msk_img.shape and np.allclose(img.affine, msk_img.affine, atol=1e-4)
    assert img.header.get_xyzt_units()[0] == 'mm'
    data = np.asarray(img.dataobj)
    mask = np.asarray(msk_img.dataobj) > 0
    stripped = np.where(mask, data, 0)

    out_raw = out_src / 'raw' / f'{pid}.nii.gz'
    out_seg = out_src / 'seg' / f'{pid}.nii.gz'
    out_bm = out_src / 'brain_mask' / f'{pid}.nii.gz'
    out_gr = out_src / 'graphs' / 'adaptive' / pid

    brain = nib.Nifti1Image(stripped, img.affine, img.header.copy())
    brain.header.set_xyzt_units('mm')
    nib.save(brain, str(out_raw))
    if not out_seg.exists():
        out_seg.symlink_to(msk_p.resolve())
    if not out_bm.exists():
        out_bm.symlink_to(msk_p.resolve())

    spacing = [float(z) for z in img.header.get_zooms()[:3]]
    a, edges = read_swc(primary_swc)
    voxels = swc_to_voxel(a[:, 2:5], img.shape, spacing, reflect_x=reflect_x)
    dense = dense_graph(a, edges, voxels, spacing)
    physical_radii = a[:, 5] / TRACER_UNITS_PER_VOXEL * float(np.mean(spacing))
    adaptive = compact_graph(dense, spacing, physical_radii, True)
    write_source_graph(out_gr, adaptive, img.affine, img.shape)
    if (old_graph_dir / 'nodes.csv').is_file() and (old_graph_dir / 'edges.csv').is_file():
        assert (out_gr / 'nodes.csv').read_text() == (old_graph_dir / 'nodes.csv').read_text(), f'nodes.csv mismatch {pid}'
        assert (out_gr / 'edges.csv').read_text() == (old_graph_dir / 'edges.csv').read_text(), f'edges.csv mismatch {pid}'

    # Audit normalization: legacy (may hit P99.5 fallback) vs nonzero-mad
    zero_frac = float((stripped == 0).mean())
    from scipy.stats import median_abs_deviation
    int_img = np.array(stripped, dtype=np.int32)
    mad_thr = float(median_abs_deviation(int_img.reshape(-1), scale='normal') * 4.0 + np.median(int_img))
    norm_leg, thr_leg = normalize_vessel_image(stripped)
    norm_nz, thr_nz = normalize_vessel_image_nonzero(stripped)
    nz_mask = stripped > 0
    audit = dict(
        patient_id=pid,
        subject=subj,
        split=split,
        shape=list(img.shape),
        zooms=[round(float(z), 5) for z in img.header.get_zooms()[:3]],
        raw_dtype=str(img.get_data_dtype()),
        zero_frac=zero_frac,
        used_p995_fallback=bool(mad_thr <= 0.0),
        thr_legacy=float(thr_leg),
        thr_nonzero_mad=float(thr_nz),
        thr_ratio_nz_over_leg=float(thr_nz / max(1e-8, thr_leg)),
        legacy_nz_median=float(np.median(norm_leg[nz_mask])),
        legacy_nz_mean=float(norm_leg[nz_mask].mean()),
        legacy_clip_frac=float((norm_leg[nz_mask] >= 0.9999).mean()),
        nonzero_nz_median=float(np.median(norm_nz[nz_mask])),
        nonzero_nz_mean=float(norm_nz[nz_mask].mean()),
        nonzero_clip_frac=float((norm_nz[nz_mask] >= 0.9999).mean()),
    )
    meta = dict(
        patient_id=pid,
        subject=subj,
        split=split,
        primary_swc=str(primary_swc),
        reflect_x=bool(reflect_x),
        spacing=[float(z) for z in img.header.get_zooms()[:3]],
    )
    return meta, audit


def cmd_brava_prepare(a):
    plan_doc = json.loads(PLAN.read_text())
    brava_base = plan_doc['datasets']['BRAVA']
    brava_simp2 = plan_doc['datasets']['BRAVA-simp2']
    subj_map = brava_base['subjects']
    split_map = {}
    for sp, key in (('train', 'train_ids'), ('val', 'val_ids')):
        for s in brava_simp2[key]:
            pid = s.split('_')[1]
            assert split_map.get(pid, sp) == sp
            split_map[pid] = sp
    assert len(split_map) == 47, f'Expected 47 BRAVA train+val patients, got {len(split_map)}'

    orig = a.orig_dir
    if (orig / 'Brava').is_dir():
        orig = orig / 'Brava'
    corr_doc = json.loads((ROOT / 'docs/research/evidence/brava_preparation/orientation-corrections.json').read_text())
    corrections = corr_doc['corrections']

    # Verify sha256 on orientation-corrected train+val subjects
    for pid, sp in sorted(split_map.items()):
        subj = subj_map[pid]
        if subj in corrections:
            for orig_path_str, expected_sha in corrections[subj]['input_sha256'].items():
                rel = Path(orig_path_str).relative_to('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava')
                actual = _sha256(orig / rel)
                assert actual == expected_sha, f'SHA256 mismatch for {subj} {rel}: {actual} != {expected_sha}'
    print('Verified orientation-correction sha256s for train+val subjects', flush=True)

    out_src = a.out_sources
    for d in ('raw', 'seg', 'brain_mask', 'graphs/adaptive'):
        (out_src / d).mkdir(parents=True, exist_ok=True)

    old_graphs = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/Brava/prepared_swc_20261020-132057/sources/graphs/adaptive')
    jobs = [
        (pid, subj_map[pid], split_map[pid], orig, out_src, old_graphs / pid,
         bool(corrections.get(subj_map[pid], {}).get('reflect_x', False)))
        for pid in sorted(split_map)
    ]
    metas, audits = [], []
    with Pool(min(a.workers, len(jobs))) as pool:
        for k, (m, au) in enumerate(pool.imap_unordered(_brava_subject_job, jobs)):
            metas.append(m)
            audits.append(au)
            if (k + 1) % 10 == 0 or (k + 1) == len(jobs):
                print(f'brava-prepare {k + 1}/{len(jobs)}', flush=True)
    metas.sort(key=lambda x: x['patient_id'])
    audits.sort(key=lambda x: x['patient_id'])

    with (out_src / 'patient_split.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['patient_id', 'split'])
        for m in metas:
            w.writerow([m['patient_id'], m['split']])
    (out_src / 'source_manifest.json').write_text(json.dumps(dict(subjects=metas), indent=2) + '\n')

    # Summary of normalization audit
    p995_cnt = sum(x['used_p995_fallback'] for x in audits)
    ratios = np.array([x['thr_ratio_nz_over_leg'] for x in audits])
    leg_med = np.array([x['legacy_nz_median'] for x in audits])
    nz_med = np.array([x['nonzero_nz_median'] for x in audits])
    leg_clip = np.array([x['legacy_clip_frac'] for x in audits])
    nz_clip = np.array([x['nonzero_clip_frac'] for x in audits])
    norm_summary = dict(
        patients=len(audits),
        used_p995_fallback_count=p995_cnt,
        thr_ratio_nz_over_leg=_q(ratios, (0, 10, 25, 50, 75, 90, 100)),
        legacy_nz_median=_q(leg_med, (0, 10, 50, 90, 100)),
        nonzero_nz_median=_q(nz_med, (0, 10, 50, 90, 100)),
        legacy_clip_frac=_q(leg_clip, (0, 50, 90, 100)),
        nonzero_clip_frac=_q(nz_clip, (0, 50, 90, 100)),
        per_patient=audits,
    )
    (a.work / 'brava_norm_audit.json').write_text(json.dumps(norm_summary, indent=1) + '\n')
    print('BRAVA norm audit:', json.dumps({k: v for k, v in norm_summary.items() if k != 'per_patient'}, indent=1), flush=True)

    # Re-run radius_distribution_20261209 on 16 train subjects (exact sampling as script) AND all 39 train subjects
    import radius_distribution_20261209 as RD
    import vessel_graph_tool as VT
    RD.DATASETS['BRAVA-simp2'] = (str(out_src), 'voxel')
    train_pids = sorted(m['patient_id'] for m in metas if m['split'] == 'train')
    step16 = max(1, len(train_pids) // 16)
    pids16 = train_pids[::step16][:16]

    def run_rd(pids):
        rows = []
        with Pool(min(a.workers, len(pids))) as pool:
            for _, pid, r, err in pool.imap_unordered(RD.patient_job, [('BRAVA-simp2', str(out_src), 'voxel', p) for p in pids]):
                assert err is None, (pid, err)
                rows.append(r)
        return RD.summarise('BRAVA-simp2', rows, 'voxel')

    rd_16 = run_rd(pids16)
    rd_39 = run_rd(train_pids)

    # Also measure full SWC 0.5mm-sampled native radii across all 39 train subjects
    meta_by_pid = {m['patient_id']: m for m in metas}
    swc_r = []
    for pid in train_pids:
        m = meta_by_pid[pid]
        g = VT.VesselGraph.from_doc(VT.import_swc(m['primary_swc'], frame='brava', image=out_src / 'seg' / f'{pid}.nii.gz'))
        for i in range(len(g.edges)):
            rr = g.curve_radii(i, 0.5)
            if rr is not None:
                swc_r.append(rr)
    swc_all = np.concatenate(swc_r)
    ok = np.isfinite(swc_all) & (swc_all > 0)
    swc_all = swc_all[ok]
    rd_out = dict(
        patients_16=pids16,
        adaptive_graph_16=rd_16,
        adaptive_graph_39=rd_39,
        full_swc_39=dict(
            points=int(len(swc_all)),
            length_mm=float(len(swc_all) * 0.5),
            **{f'p{p}': round(float(np.percentile(swc_all, p)), 4) for p in (10, 25, 50, 75, 90, 99, 100)},
        ),
    )
    (a.work / 'brava_radius_distribution.json').write_text(json.dumps(rd_out, indent=1) + '\n')
    print('BRAVA radius_dist 16 adaptive:', json.dumps(rd_16.get('rule_k2'), indent=1), flush=True)
    print('BRAVA full SWC 39 percentiles:', json.dumps(rd_out['full_swc_39'], indent=1), flush=True)


def _brava_radius_patient_job(job):
    import nibabel as nib
    from scipy.spatial import cKDTree
    import vessel_graph_tool as VT

    pid, items, base_cache, sources_dir, swc_path, pad, crop_size, out = job
    seg_path = sources_dir / 'seg' / f'{pid}.nii.gz'
    seg_img = nib.load(str(seg_path))
    vol = np.asarray(seg_img.dataobj) > 0
    aff = seg_img.affine
    shape = np.array(vol.shape)

    g = VT.VesselGraph.from_doc(VT.import_swc(swc_path, frame='brava', image=seg_path))
    q_list, r_list = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        rr = g.curve_radii(i, 0.5)
        if rr is not None and len(c):
            ok = np.isfinite(rr) & (rr > 0)
            if ok.any():
                q_list.append(c[ok])
                r_list.append(rr[ok])
    q_world = np.concatenate(q_list)
    r_mm = np.concatenate(r_list)
    assert len(q_world) > 0 and np.isfinite(r_mm).all() and (r_mm > 0).all(), pid
    tree = cKDTree(q_world)

    pad_arr = np.array(pad, dtype=int)
    crop_arr = np.array(crop_size, dtype=int)
    mismatch = 0
    g_dists, n_dists = [], []
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}

    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = base_cache / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        start = np.array(start, dtype=int)
        assert (start >= 0).all() and (start + crop_arr <= shape).all(), (s, start, crop_arr, shape)
        sub = vol[start[0]:start[0] + crop_arr[0], start[1]:start[1] + crop_arr[1], start[2]:start[2] + crop_arr[2]]
        crop = np.pad(sub, tuple((int(p), int(p)) for p in pad_arr)) if pad_arr.any() else sub
        patch = np.asarray(nib.load(str(base_cache / split / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            mismatch += 1

        d = dict(np.load(base_cache / split / 'spline' / f'{s}.npz', allow_pickle=False))
        g_pts = d['guides'].astype(float)
        if len(g_pts):
            vox = (start - pad_arr)[None, :] + g_pts.reshape(-1, 3) * SIZE
            world = vox @ aff[:3, :3].T + aff[:3, 3]
            dist, j = tree.query(world)
            rad = r_mm[j].astype(np.float32)
            d['guide_radius_mm'] = rad.reshape(len(g_pts), 64)
            g_dists.append(dist)
            g_rad[split].append(rad)
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)

        n_pts = d['nodes'].astype(float)
        if len(n_pts):
            vox = (start - pad_arr)[None, :] + n_pts * SIZE
            world = vox @ aff[:3, :3].T + aff[:3, 3]
            dist, j = tree.query(world)
            rad = r_mm[j].astype(np.float32)
            d['node_radius_mm'] = rad
            n_dists.append(dist)
            n_rad[split].append(rad)
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)

        np.savez(out / split / 'spline' / f'{s}.npz', **d)

    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    return (pid, len(items), mismatch, cat(g_dists), cat(n_dists),
            {k: cat(v) for k, v in g_rad.items()}, {k: cat(v) for k, v in n_rad.items()})


def cmd_brava_radius(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    gen_cfg = json.loads((a.base_cache / 'generation_config.json').read_text())
    pad = gen_cfg['pad']
    crop_size = gen_cfg['crop_size']
    src_manifest = json.loads((a.sources_dir / 'source_manifest.json').read_text())
    swc_by_pid = {m['patient_id']: Path(m['primary_swc']) for m in src_manifest['subjects']}

    index = {r['sample_id']: r for r in csv.DictReader(a.patch_index.open())}
    if a.from_plan:
        e = json.loads(PLAN.read_text())['datasets'][a.from_plan]
        id_lists = (('train', e['train_ids']), ('val', e['val_ids']))
    else:
        id_lists = tuple(
            (sp, sorted(p.stem for p in (a.base_cache / sp / 'spline').glob('*.npz')))
            for sp in ('train', 'val')
        )

    by_patient = defaultdict(list)
    for sp, ids in id_lists:
        for s in ids:
            row = index[s]
            assert row['split'] == sp, (s, row['split'], sp)
            by_patient[row['patient_id']].append((s, sp, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))

    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)

    jobs = [
        (p, items, a.base_cache, a.sources_dir, swc_by_pid[p], pad, crop_size, out)
        for p, items in sorted(by_patient.items())
    ]
    mismatch, n_patches = 0, 0
    g_dists, n_dists = [], []
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}
    with Pool(min(a.workers, len(jobs))) as pool:
        for k, (pid, count, mm, gd, nd, gr, nr) in enumerate(pool.imap_unordered(_brava_radius_patient_job, jobs)):
            n_patches += count
            mismatch += mm
            g_dists.append(gd)
            n_dists.append(nd)
            for sp in ('train', 'val'):
                g_rad[sp].append(gr[sp])
                n_rad[sp].append(nr[sp])
            print(f'brava-radius {k + 1}/{len(jobs)} ({pid}): patches={count}, mm={mm}, g_max_d={gd.max() if len(gd) else 0:.3f}', flush=True)

    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json', 'brava_semantics.json'):
        if (a.base_cache / f).exists():
            shutil.copy(a.base_cache / f, out / f)

    gd_all = np.concatenate(g_dists)
    nd_all = np.concatenate(n_dists)
    res = dict(
        out=str(out),
        base_cache=str(a.base_cache),
        normalization=gen_cfg.get('normalization'),
        patients=len(jobs),
        patches=n_patches,
        crop_mismatches=mismatch,
        guide_to_swc_mm=_q(gd_all, (50, 90, 99, 99.9, 100)),
        node_to_swc_mm=_q(nd_all, (50, 90, 99, 99.9, 100)),
    )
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
    (a.work / 'brava_radius_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in BRAVA cache')
    for sp in ('train', 'val'):
        for key in (f'guide_radius_mm_{sp}', f'node_radius_mm_{sp}'):
            assert res[key]['all_finite'] and res[key]['zero_share'] == 0.0, (key, res[key])


def _synth_radius_patient_job(job):
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter

    pid_token, items, base_cache, store_src, pad, crop_size, out = job
    seg_name = str(int(pid_token))
    seg_p = store_src / 'seg' / f'{seg_name}.nii.gz'
    assert seg_p.is_file(), f'Missing SyntheticMRI seg {seg_p}'
    img = nib.load(str(seg_p))
    vol = np.asarray(img.dataobj) > 0
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    edt = distance_transform_edt(vol, sampling=zooms).astype(np.float32)
    ridge = maximum_filter(edt, size=3)
    shape = np.array(vol.shape)
    min_r = float(min(zooms))

    pad_arr = np.array(pad, dtype=int)
    crop_arr = np.array(crop_size, dtype=int)
    mismatch, g_fb, n_fb = 0, 0, 0
    inside = []
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}

    def sample_ridge(pts_norm, start):
        vox = (start - pad_arr)[None, :] + pts_norm * SIZE
        idx = np.clip(np.round(vox).astype(int), 0, shape - 1)
        r = ridge[idx[:, 0], idx[:, 1], idx[:, 2]].astype(np.float32)
        bad = (~np.isfinite(r)) | (r <= 0)
        fb = int(bad.sum())
        if fb:
            r = np.where(bad, min_r, r).astype(np.float32)
        return r, fb, vol[idx[:, 0], idx[:, 1], idx[:, 2]]

    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = base_cache / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        start = np.array(start, dtype=int)
        assert (start >= 0).all() and (start + crop_arr <= shape).all(), (s, start, crop_arr, shape)
        sub = vol[start[0]:start[0] + crop_arr[0], start[1]:start[1] + crop_arr[1], start[2]:start[2] + crop_arr[2]]
        crop = np.pad(sub, tuple((int(p), int(p)) for p in pad_arr)) if pad_arr.any() else sub
        patch = np.asarray(nib.load(str(base_cache / split / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0
        if not np.array_equal(crop, patch):
            mismatch += 1

        d = dict(np.load(base_cache / split / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)
        if len(g):
            r, fb, ins = sample_ridge(g.reshape(-1, 3), start)
            g_fb += fb
            inside.append(ins)
            d['guide_radius_mm'] = r.reshape(len(g), 64).astype(np.float32)
            g_rad[split].append(r)
        else:
            d['guide_radius_mm'] = np.zeros((0, 64), np.float32)

        n = d['nodes'].astype(float)
        if len(n):
            r, fb, _ = sample_ridge(n, start)
            n_fb += fb
            d['node_radius_mm'] = r.astype(np.float32)
            n_rad[split].append(r)
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)

        np.savez(out / split / 'spline' / f'{s}.npz', **d)

    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    cat_b = lambda x: np.concatenate(x) if x else np.zeros(0, bool)
    return (pid_token, len(items), zooms, mismatch, g_fb, n_fb, cat_b(inside),
            {k: cat(v) for k, v in g_rad.items()}, {k: cat(v) for k, v in n_rad.items()})


def cmd_synth_radius(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    e = json.loads(PLAN.read_text())['datasets']['SyntheticMRI-simp2']
    base_cache = Path(e['root'])
    gen_cfg = json.loads((base_cache / 'generation_config.json').read_text())
    pad = gen_cfg['pad']
    crop_size = gen_cfg['crop_size']

    index = {r['sample_id']: r for r in csv.DictReader(a.patch_index.open())}
    by_patient = defaultdict(list)
    for sp, key in (('train', 'train_ids'), ('val', 'val_ids')):
        for s in e[key]:
            row = index[s]
            assert row['split'] == sp, (s, row['split'], sp)
            pid_token = f"{int(row['patient_id']):06d}"
            by_patient[pid_token].append((s, sp, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))

    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)

    jobs = [(p, items, base_cache, a.store_src, pad, crop_size, out) for p, items in sorted(by_patient.items())]
    mismatch, g_fb, n_fb, n_patches = 0, 0, 0, 0
    zooms_set, inside = set(), []
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}
    with Pool(min(a.workers, len(jobs))) as pool:
        for k, (pid, count, zms, mm, gfb, nfb, ins, gr, nr) in enumerate(pool.imap_unordered(_synth_radius_patient_job, jobs)):
            n_patches += count
            mismatch += mm
            g_fb += gfb
            n_fb += nfb
            zooms_set.add(zms)
            inside.append(ins)
            for sp in ('train', 'val'):
                g_rad[sp].append(gr[sp])
                n_rad[sp].append(nr[sp])
            if (k + 1) % 15 == 0 or (k + 1) == len(jobs):
                print(f'synth-radius {k + 1}/{len(jobs)} ({pid}): patches={n_patches}, mm={mismatch}, g_fb={g_fb}, n_fb={n_fb}', flush=True)

    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (base_cache / f).exists():
            shutil.copy(base_cache / f, out / f)

    ins_all = np.concatenate(inside)
    res = dict(
        out=str(out),
        base_cache=str(base_cache),
        store_src=str(a.store_src),
        pad=pad,
        crop_size=crop_size,
        spacings_mm=[list(z) for z in sorted(zooms_set)],
        patients=len(jobs),
        patches=n_patches,
        crop_mismatches=mismatch,
        guide_points=int(len(ins_all)),
        guide_voxel_inside_mask=float(ins_all.mean()),
        guide_fallback_count=g_fb,
        node_fallback_count=n_fb,
    )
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
    (a.work / 'synthetic_radius_cache.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches in SyntheticMRI cache')
    for sp in ('train', 'val'):
        for key in (f'guide_radius_mm_{sp}', f'node_radius_mm_{sp}'):
            assert res[key]['all_finite'] and res[key]['zero_share'] == 0.0, (key, res[key])


def cmd_plan_entry(a):
    base = json.loads(PLAN.read_text())['datasets'][a.base_entry]
    iso = a.out_cache
    if a.keep_base_ids:
        tr_ids = list(base['train_ids'])
        va_ids = list(base['val_ids'])
        mon_tr = list(base['monitor_train'])
        mon_va = list(base['monitor_val'])
        entry = dict(base)
        entry.update(root=str(iso), design=a.design)
    else:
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
        if 'subjects' in base:
            entry['subjects'] = base['subjects']
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps({a.new_entry: entry}, indent=1) + '\n')
    print(f'wrote {a.out_json}: {a.new_entry} train={len(tr_ids)} val={len(va_ids)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    p1 = sub.add_parser('brava-prepare')
    p1.add_argument('--work', type=Path, required=True)
    p1.add_argument('--orig-dir', type=Path, required=True)
    p1.add_argument('--out-sources', type=Path, required=True)
    p1.add_argument('--workers', type=int, default=16)

    p2 = sub.add_parser('brava-radius')
    p2.add_argument('--work', type=Path, required=True)
    p2.add_argument('--base-cache', type=Path, required=True)
    p2.add_argument('--sources-dir', type=Path, required=True)
    p2.add_argument('--patch-index', type=Path, required=True)
    p2.add_argument('--out-cache', type=Path, required=True)
    p2.add_argument('--from-plan', default=None)
    p2.add_argument('--workers', type=int, default=16)

    p3 = sub.add_parser('synth-radius')
    p3.add_argument('--work', type=Path, required=True)
    p3.add_argument('--store-src', type=Path, default=STORE / 'datasets/syntheticMRI')
    p3.add_argument('--patch-index', type=Path, required=True)
    p3.add_argument('--out-cache', type=Path, required=True)
    p3.add_argument('--workers', type=int, default=16)

    p4 = sub.add_parser('plan-entry')
    p4.add_argument('--base-entry', required=True)
    p4.add_argument('--new-entry', required=True)
    p4.add_argument('--out-cache', type=Path, required=True)
    p4.add_argument('--design', required=True)
    p4.add_argument('--keep-base-ids', action='store_true')
    p4.add_argument('--out-json', type=Path, required=True)

    a = ap.parse_args()
    if hasattr(a, 'work') and a.work:
        a.work.mkdir(parents=True, exist_ok=True)
    dict(**{
        'brava-prepare': cmd_brava_prepare,
        'brava-radius': cmd_brava_radius,
        'synth-radius': cmd_synth_radius,
        'plan-entry': cmd_plan_entry,
    })[a.cmd](a)


if __name__ == '__main__':
    main()
