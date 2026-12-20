#!/usr/bin/env python3
"""TubeTK (Skwerer trees) at 0.513393 mm isotropic: entry TubeTK-iso0513 (18 Dec 2026).

Spec and decisions: docs/research/tubetk_preparation_20261216.md (D1 keep Skwerer, D2 keep the 14 tall-grid subjects,
evaluation GT = tree as delivered; user, 17-18 Dec). Source: the restored TubeTK folder (read only). Every output goes
under --base on SCRATCH. Steps (each skipped by the launcher when its output is complete):

  import         Per subject, the 5 Nov import unchanged (prepare_tubetk_skwerer_20261105.process: skull-stripped MRA,
                 rasterized-tree seg, Skwerer graph contracted / deduped (008, 014) / clipped to desc-brain_mask, adaptive
                 representation, alignment and Bullitt coverage QC) into <base>/import/volumes/<subject>/, plus
                 eval_tree.npz = the evaluation tree: as delivered, only clipped to the mask (008 / 014: contracted
                 before the duplicate removal, which needs it); its scorer view equals the training graph's on all 97
                 subjects (check job 2087323, experiments/tubetk_prep_20261217/check_eval_gt_all97.json).
  stage          <base>/sources: symlinks raw / seg / brain_mask / graphs/adaptive per patient id; family-safe split
                 70/15/15 seed 42 (5 Nov helper); test subjects built, never used for a choice.
  resample       <base>/sources_iso0513: raw linear (float32), seg and brain_mask nearest, axis-preserving grid
                 (t4_resample_20261209.target_grid); graphs (world mm) symlinked; GT-in-mask share recorded.
  select-active  every train / val grid patch with vessel voxels, >= 1 node and >= 1 edge (no cap; user, 16 Dec).
  active-index   active_{train,val}_index.csv of the materialized patches (11 Dec helper).
  radius         cache = 2 mm simplified K8 cache + guide_radius_mm (n, 64) / node_radius_mm (n,) from the tree's own
                 radii (nearest of the 0.25 mm densified training tree, radius interpolated along each edge).
  plan           plan.json entry TubeTK-iso0513 (backup first).
"""
import argparse
import csv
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
import scripts.prepare_tubetk_skwerer_20261105 as P  # noqa: E402

RESTORED = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TubeTK_restored_20261216/TubeTK')
P.SOURCE, P.PRE = RESTORED, RESTORED / 'TubeTK_preprocessed'
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
ENTRY = 'TubeTK-iso0513'
ISO = 0.513393  # = the in-plane spacing of all 109 MRAs (230 mm / 448); only the 0.8 mm slice axis is resampled
SIZE = 64


def _q(x, ps=(1, 10, 25, 50, 75, 90, 99, 100)):
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + '\n')


# ---------------------------------------------------------------- import

def eval_tree(subject):
    """The evaluation tree: Skwerer as delivered, clipped to desc-brain_mask (edge kept iff both endpoints inside,
    as the training graph); Normal-008 / 014 contracted then deduped (the duplicate rule needs unique positions)."""
    import nibabel as nib
    p = P.paths(subject)
    m = nib.load(p['mask'])
    mask = np.asanyarray(m.dataobj) > 0
    xyz, r, e, _ = P.load_tree(p['skwerer'])
    info = dict(raw_nodes=len(xyz), raw_zero_length_edges=int((P.edge_lengths(xyz, e) < 1e-9).sum()))
    if subject in P.DEDUPE_SUBJECTS:
        xyz, r, e, info['contracted_for_dedupe'] = P.contract_zero_length(xyz, r, e)
        xyz, r, e, d = P.dedupe(xyz, r, e)
        info['dedupe_removed_nodes'] = d['removed_nodes']
    inside = P.inside_mask(P.world_to_voxel(xyz, m.affine), mask)
    kept = e[inside[e].all(1)]
    used = np.zeros(len(xyz), bool); used[kept.ravel()] = True
    cxyz, cr, ce = P._relabel(xyz, r, kept, used)
    info.update(nodes=len(cxyz), edges=len(ce), length_mm=float(P.edge_lengths(cxyz, ce).sum()),
                zero_length_edges=int((P.edge_lengths(cxyz, ce) < 1e-9).sum()))
    return cxyz, cr, ce, info


def _import_one(job):
    subject, out = job
    marker = P.process(subject, out)
    d = out / 'volumes' / subject
    if not (d / 'eval_tree.npz').exists():
        xyz, r, e, info = eval_tree(subject)
        np.savez_compressed(d / 'eval_tree.npz', world_mm=xyz, radius_mm=r, edges=e)
        _save(d / 'eval_tree.json', info)
    return subject, marker['clipping']['kept_length_fraction'], marker['representations']['adaptive']


def cmd_import(a):
    subjects = a.only or [r['subject'] for r in P.inventory()]
    failures = {}
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_safe_import, [(s, a.base / 'import') for s in subjects])):
            if isinstance(res, dict):
                failures.update(res)
                print('FAILED', res, flush=True)
            else:
                print(f'import {k + 1}/{len(subjects)} {res[0]} kept {res[1]:.4f} adaptive {res[2]}', flush=True)
    _save(a.base / 'logs' / f'import_failures_{len(subjects)}.json', failures)
    if failures:
        raise SystemExit(f'{len(failures)} subjects failed')


def _safe_import(job):
    try:
        return _import_one(job)
    except Exception as error:  # record every failure, do not hide later ones
        return {job[0]: repr(error)}


# ---------------------------------------------------------------- stage

def cmd_stage(a):
    if a.smoke:
        P.stage(a.base / 'import', P.SMOKE_PATCH_SUBJECTS, a.base, smoke_assignment=['train', 'val', 'test'])
    else:
        P.stage(a.base / 'import', base=a.base)
    split = list(csv.DictReader((a.base / 'sources' / 'patient_split.csv').open()))
    print('split', {s: sum(r['split'] == s for r in split) for s in ('train', 'val', 'test')}, flush=True)


# ---------------------------------------------------------------- resample

def _resample_one(job):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from t4_resample_20261209 import target_grid
    pid, src, out, dense = job
    shapes = {}
    for k, order, dt in (('raw', 1, np.float32), ('seg', 0, np.uint8), ('brain_mask', 0, np.uint8)):
        img = nib.load(str(src / k / f'{pid}.nii.gz'))
        zooms = np.asarray(img.header.get_zooms()[:3], float)
        assert abs(zooms.min() - ISO) < 1e-5, (pid, zooms)
        x = nib.Nifti1Image(np.asarray(img.dataobj, dtype=np.float32), img.affine)
        shape, aff = target_grid(img, (ISO, ISO, ISO))
        y = nib.Nifti1Image(np.asarray(resample_from_to(x, (shape, aff), order=order).dataobj).astype(dt), aff)
        y.header.set_xyzt_units('mm'); y.set_qform(aff, 1); y.set_sform(aff, 1)
        assert nib.aff2axcodes(aff) == nib.aff2axcodes(img.affine), (pid, k)
        nib.save(y, str(out / k / f'{pid}.nii.gz'))
        shapes[k] = (list(img.shape), list(shape))
        if k in ('seg', 'brain_mask'):
            vol = np.asarray(y.dataobj) > 0
            z = np.load(dense)
            pts = P.densify(z['world_mm'], z['edges'])
            v = np.rint(P.world_to_voxel(pts, aff)).astype(int)
            ok = ((v >= 0) & (v < np.asarray(vol.shape))).all(1)
            shapes[f'gt_in_{k}'] = float(vol[tuple(v[ok].T)].sum() / max(len(v), 1))
    link = out / 'graphs' / 'adaptive' / pid
    if not link.exists():
        os.symlink(os.path.realpath(src / 'graphs' / 'adaptive' / pid), link)
    return pid, shapes


def cmd_resample(a):
    src, out = a.base / 'sources', a.base / 'sources_iso0513'
    rows = list(csv.DictReader((src / 'source_manifest.csv').open()))
    for k in ('raw', 'seg', 'brain_mask', 'graphs/adaptive'):
        (out / k).mkdir(parents=True, exist_ok=True)
    shutil.copy(src / 'patient_split.csv', out / 'patient_split.csv')
    jobs = [(r['patient_id'], src, out, a.base / 'import' / 'volumes' / r['subject'] / 'dense_graph.npz') for r in rows]
    per = {}
    with Pool(a.workers) as pool:
        for k, (pid, info) in enumerate(pool.imap_unordered(_resample_one, jobs)):
            per[pid] = info
            print(f'resample {k + 1}/{len(jobs)} {pid} {info["raw"]} seg {info["gt_in_seg"]:.4f} mask {info["gt_in_brain_mask"]:.4f}', flush=True)
    seg = [v['gt_in_seg'] for v in per.values()]
    mask = [v['gt_in_brain_mask'] for v in per.values()]
    prov = dict(created='2026-12-18', script='scripts/prepare_tubetk_iso0513_20261218.py', source=str(src), iso_mm=ISO,
                rule='s_fine = max(finest native axis 0.513393, p50 radius 0.55 / 2) = 0.513393 mm; only the 0.8 mm slice axis '
                     'is resampled (upsampling); raw linear float32, seg / brain_mask nearest; axis-preserving target_grid',
                gt_samples_in_seg=dict(_q(seg), min_patient=min(per, key=lambda p: per[p]['gt_in_seg'])),
                gt_samples_in_brain_mask=dict(_q(mask), min_patient=min(per, key=lambda p: per[p]['gt_in_brain_mask'])),
                per_patient=per)
    _save(out / 'provenance.json', prov)
    print(json.dumps({k: v for k, v in prov.items() if k != 'per_patient'}, indent=1), flush=True)


# ---------------------------------------------------------------- patches

def cmd_select_active(a):
    rows = list(csv.DictReader((a.index_dir / 'patch_index.csv').open()))
    chosen = [r for r in rows if r['split'] in ('train', 'val') and int(r['foreground_voxels']) > 0
              and int(r['node_count']) > 0 and int(r['edge_count']) > 0]
    counts = {s: (sum(r['split'] == s for r in rows), sum(r['split'] == s for r in chosen)) for s in ('train', 'val', 'test')}
    print('grid / active patches per split:', counts, flush=True)
    a.selection.parent.mkdir(parents=True, exist_ok=True)
    with a.selection.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
        w.writeheader(); w.writerows(chosen)
    print(f'wrote {len(chosen)} rows to {a.selection}', flush=True)


def cmd_active_index(a):
    import t1_ixi_data_20261211 as T1
    T1.cmd_active_index(a)


# ---------------------------------------------------------------- radius

def _tree_samples(dense):
    """0.25 mm samples of the training tree (world mm) with radii interpolated linearly along each edge."""
    z = np.load(dense)
    xyz, r, e = z['world_mm'], z['radius_mm'], z['edges']
    pts, rad = [xyz], [r]
    a, b = xyz[e[:, 0]], xyz[e[:, 1]]
    length = np.linalg.norm(b - a, axis=1)
    for i in np.flatnonzero(length > 0.25):
        t = np.linspace(0, 1, int(np.ceil(length[i] / 0.25)) + 1)[1:-1]
        pts.append(a[i] + (b[i] - a[i]) * t[:, None])
        rad.append(r[e[i, 0]] + (r[e[i, 1]] - r[e[i, 0]]) * t)
    return np.concatenate(pts), np.concatenate(rad)


def _radius_patient_job(job):
    import nibabel as nib
    from scipy.spatial import cKDTree
    patient, items, simp_dir, iso_sources, dense, out = job
    q, rq = _tree_samples(dense)
    assert np.isfinite(rq).all() and (rq > 0).all(), (patient, 'non-positive tree radius')
    tree = cKDTree(q)
    img = nib.load(str(iso_sources / 'seg' / f'{patient}.nii.gz'))
    vol = np.asarray(img.dataobj) > 0
    aff = img.affine
    shape = np.array(vol.shape)
    mismatch, dists = 0, []
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}

    def lookup(pts_norm, start):
        world = (start[None, :] + pts_norm * SIZE) @ aff[:3, :3].T + aff[:3, 3]
        d, j = tree.query(world)
        dists.append(d)
        return rq[j].astype(np.float32)

    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = simp_dir / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        start = np.array(start, dtype=int)
        assert (start >= 0).all() and (start + SIZE <= shape).all(), (s, start, shape)
        crop = vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        if not np.array_equal(crop, np.asarray(nib.load(str(simp_dir / split / 'seg' / f'{s}_seg.nii.gz')).dataobj) > 0):
            mismatch += 1
        d = dict(np.load(simp_dir / split / 'spline' / f'{s}.npz', allow_pickle=False))
        g = d['guides'].astype(float)
        d['guide_radius_mm'] = lookup(g.reshape(-1, 3), start).reshape(len(g), 64) if len(g) else np.zeros((0, 64), np.float32)
        n = d['nodes'].astype(float)
        d['node_radius_mm'] = lookup(n, start) if len(n) else np.zeros(0, np.float32)
        g_rad[split].append(d['guide_radius_mm'].ravel()); n_rad[split].append(d['node_radius_mm'])
        np.savez(out / split / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0, np.float32)
    return patient, len(items), mismatch, cat(dists), {k: cat(v) for k, v in g_rad.items()}, {k: cat(v) for k, v in n_rad.items()}


def cmd_radius(a):
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    splines_dir = Path(json.loads((a.simp_dir / 'simplify_manifest.json').read_text())['source'])
    index = {r['sample_id']: r for r in csv.DictReader((splines_dir / 'patch_index.csv').open())}
    subject_of = {r['patient_id']: r['subject'] for r in csv.DictReader((a.base / 'sources' / 'source_manifest.csv').open())}
    by_patient = defaultdict(list)
    for sp in ('train', 'val'):
        for p in sorted((a.simp_dir / sp / 'spline').glob('*.npz')):
            row = index[p.stem]; assert row['split'] == sp
            by_patient[row['patient_id']].append((p.stem, sp, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)
    iso = a.base / 'sources_iso0513'
    jobs = [(p, items, a.simp_dir, iso, a.base / 'import' / 'volumes' / subject_of[p] / 'dense_graph.npz', out)
            for p, items in sorted(by_patient.items())]
    mismatch, n_patches, dists = 0, 0, []
    g_rad, n_rad = {'train': [], 'val': []}, {'train': [], 'val': []}
    with Pool(a.workers) as pool:
        for k, (patient, count, mm, dd, gr, nr) in enumerate(pool.imap_unordered(_radius_patient_job, jobs)):
            n_patches += count; mismatch += mm; dists.append(dd)
            for sp in g_rad:
                g_rad[sp].append(gr[sp]); n_rad[sp].append(nr[sp])
            print(f'radius {k + 1}/{len(jobs)} {patient}: patches {n_patches}, crop mismatches {mismatch}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (a.simp_dir / f).exists():
            shutil.copy(a.simp_dir / f, out / f)
    res = dict(out=str(out), patients=len(jobs), patches=n_patches, crop_mismatches=mismatch,
               radius_source='Skwerer tree radii (mm), nearest 0.25 mm sample of the training tree, interpolated along edges',
               lookup_distance_mm=_q(np.concatenate(dists)))
    for sp in ('train', 'val'):
        res[f'guide_radius_mm_{sp}'] = _q(np.concatenate(g_rad[sp]))
        res[f'node_radius_mm_{sp}'] = _q(np.concatenate(n_rad[sp]))
    _save(a.base / 'radius_cache.json', res)
    print(json.dumps(res, indent=1), flush=True)
    if mismatch:
        raise SystemExit(f'{mismatch} crop mismatches')


# ---------------------------------------------------------------- plan

def cmd_plan(a):
    doc = json.loads(PLAN.read_text())
    bak = a.base / 'plan.json.backup'
    if not bak.exists():
        shutil.copy(PLAN, bak)
    if ENTRY in doc['datasets']:
        raise SystemExit(f'{ENTRY} already in plan.json; not overwriting')
    cache = a.cache
    tr = sorted(p.stem for p in (cache / 'train' / 'spline').glob('*.npz'))
    va = sorted(p.stem for p in (cache / 'val' / 'spline').glob('*.npz'))
    max_n = 0
    for sp, ids in (('train', tr), ('val', va)):
        for s in ids:
            with np.load(cache / sp / 'spline' / f'{s}.npz') as z:
                max_n = max(max_n, len(z['nodes']))
    rng = random.Random(364505)
    subjects = {r['patient_id']: r['subject'] for r in csv.DictReader((a.base / 'sources' / 'source_manifest.csv').open())}
    doc['datasets'][ENTRY] = dict(
        root=str(cache), train_ids=tr, val_ids=va, monitor_train=rng.sample(tr, min(256, len(tr))),
        monitor_val=rng.sample(va, min(128, len(va))), max_target_nodes=int(max_n), full_train_count=len(tr), full_val_count=len(va),
        subjects=subjects,
        design='TubeTK Skwerer trees (97 subjects, family-safe 70/15/15 split; restored 16 Dec), skull-stripped MRA resampled to '
               '0.513393^3 mm (slice axis only; axis-preserving), 64^3 patches (stride 40, pad 0, legacy_mad_clip_v1_nonzero), '
               'all graph-positive train / val patches, K8 loop-subdivided, simplified at 2.0 mm, guide_radius_mm & node_radius_mm '
               'from the tree radii (18 Dec 2026; docs/research/tubetk_preparation_20261216.md)')
    PLAN.write_text(json.dumps(doc, indent=1) + '\n')
    print(f'added {ENTRY}: train {len(tr)} val {len(va)} max_target_nodes {max_n}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['import', 'stage', 'resample', 'select-active', 'active-index', 'radius', 'plan'])
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--index-dir', type=Path)
    ap.add_argument('--selection', type=Path)
    ap.add_argument('--patches', type=Path)
    ap.add_argument('--simp-dir', type=Path)
    ap.add_argument('--out-cache', type=Path)
    ap.add_argument('--cache', type=Path)
    a = ap.parse_args()
    dict(**{'import': cmd_import, 'stage': cmd_stage, 'resample': cmd_resample, 'select-active': cmd_select_active,
            'active-index': cmd_active_index, 'radius': cmd_radius, 'plan': cmd_plan})[a.cmd](a)


if __name__ == '__main__':
    main()
