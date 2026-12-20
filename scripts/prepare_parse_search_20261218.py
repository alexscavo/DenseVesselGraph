#!/usr/bin/env python3
"""PARSE entry for the tuning search: PARSE-search57 (18 Dec 2026; docs/research/hyperparameters_inventory_20261210.md).

Split (user, 18 Dec): the published Trexplorer Super split 72 / 8 / 20 stays for the final runs and the test set. For
the search, the 15 gate patients (experiments/thick_pilot_20261207/select.json, held out of training since 7 Dec) join
the 8 validation patients: 57 train / 23 validation / 20 test (test untouched, no patch files). Data (user, 16 Dec:
all data): every artery patch of the 57 training patients, plus empty patches up to 25% of the training patches (as
every PARSE run); 1,024 validation patches (768 artery + 256 empty) for the training monitor only (the search scores
whole validation volumes). Same generator settings as 28 Nov (64^3, stride 40, no pad, window [-1000, 700] HU), K8
loop-subdivided targets, 2 mm simplification, guide_radius_mm / node_radius_mm = radius of the nearest GT sample
(thick_pilot_data_20261207.gt_samples, as 8 Dec). Nothing existing is modified; everything is written under --out.

  sources   <out>/sources: symlinks to the 28 Nov sources (raw, seg, graphs) + patient_split.csv 57 / 23 / 20
  index     <out>/index/patch_index.csv = the 28 Nov grid index with the split column of the new split
  select    <out>/selection.csv (all train artery + 25% empty; 768 + 256 val), fixed hash rank
  radius    cache = 2 mm simplified cache + guide_radius_mm / node_radius_mm
  plan      plan.json entry PARSE-search57 (backup first)
--smoke: 2 training + 1 validation patient, 64 + 64 patches, separate folder, no plan entry.
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from parse_dvg_selection_20261123 import kind, rank  # noqa: E402

BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
GATE = ROOT / 'experiments/thick_pilot_20261207/select.json'
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
ENTRY, SIZE = 'PARSE-search57', 64
SMOKE_PATIENTS = dict(train=['000016', '000024'], val=['000005'])  # 000005: a gate patient (moved to val)


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + '\n')


def _q(x, ps=(1, 10, 25, 50, 75, 90, 99, 100)):
    return {f'p{p}': float(np.percentile(x, p)) for p in ps} if len(x) else {}


def new_split(smoke):
    old = {r['patient_id']: r['split'] for r in csv.DictReader((BASE / 'sources' / 'patient_split.csv').open())}
    gate = set(json.loads(GATE.read_text())['gate_patients'])
    assert len(gate) == 15 and all(old[p] == 'train' for p in gate), 'gate patients must be 15 published-training patients'
    split = {p: ('val' if p in gate else s) for p, s in old.items()}
    if smoke:
        keep = {p: s for s, ps in SMOKE_PATIENTS.items() for p in ps}
        assert all(split[p] == s for p, s in keep.items())
        split = keep
    return split


def cmd_sources(a):
    split = new_split(a.smoke)
    src = a.out / 'sources'
    src.mkdir(parents=True, exist_ok=False)
    for p in sorted(split):  # per patient, so that a smoke folder holds only its own patients
        for k, name in (('raw', f'{p}.nii.gz'), ('seg', f'{p}.nii.gz'), ('graphs/adaptive', p)):
            (src / k).mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.realpath(BASE / 'sources' / k / name), src / k / name)
    with (src / 'patient_split.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['patient_id', 'split'])
        w.writerows(sorted(split.items()))
    counts = Counter(split.values())
    _save(src / 'provenance.json', dict(created='2026-12-18', script='scripts/prepare_parse_search_20261218.py', base=str(BASE / 'sources'),
                                        split_counts=counts, gate_patients_to_val=sorted(json.loads(GATE.read_text())['gate_patients']),
                                        note='published split 72/8/20 (Trexplorer Super) with the 15 gate patients moved to val for the search'))
    print('split', dict(counts), flush=True)


def cmd_index(a):
    split = {r['patient_id']: r['split'] for r in csv.DictReader((a.out / 'sources' / 'patient_split.csv').open())}
    rows = [r for r in csv.DictReader((BASE / 'index_grid' / 'patch_index.csv').open()) if r['patient_id'] in split]
    for r in rows:
        r['split'] = split[r['patient_id']]
    out = a.out / 'index'; out.mkdir(parents=True, exist_ok=True)
    with (out / 'patch_index.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
    print('index rows', len(rows), dict(Counter((r['split'], kind(r)) for r in rows)), flush=True)


def cmd_select(a):
    rows = list(csv.DictReader((a.out / 'index' / 'patch_index.csv').open()))
    pools = defaultdict(list)
    for r in rows:
        pools[(r['split'], kind(r))].append(r)
    for v in pools.values():
        v.sort(key=lambda r: rank(r['sample_id']))
    n_art = 64 if a.smoke else len(pools[('train', 'artery')])
    want = {('train', 'artery'): n_art, ('train', 'empty'): round(n_art / 3) if not a.smoke else 21,
            ('val', 'artery'): 48 if a.smoke else 768, ('val', 'empty'): 16 if a.smoke else 256}
    chosen = []
    for key, n in want.items():
        assert len(pools[key]) >= n, (key, len(pools[key]), n)
        chosen += pools[key][:n]
    with (a.out / 'selection.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(chosen)
    val_patients = {r['patient_id'] for r in chosen if r['split'] == 'val'}
    all_val = {r['patient_id'] for r in rows if r['split'] == 'val'}
    assert val_patients == all_val, ('validation patches miss patients', sorted(all_val - val_patients))
    rep = dict(selected={f'{s}/{k}': n for (s, k), n in want.items()}, available={f'{s}/{k}': len(v) for (s, k), v in pools.items()},
               empty_share_train=want[('train', 'empty')] / (want[('train', 'empty')] + n_art), val_patients=len(val_patients))
    _save(a.out / 'selection.json', rep)
    print(json.dumps(rep, indent=1), flush=True)


def _radius_job(job):
    from scipy.spatial import cKDTree
    from thick_pilot_data_20261207 import gt_samples
    patient, items, simp, out = job
    q, r, aff = gt_samples(patient)
    tree = cKDTree(q)
    dists, g_rad, n_rad = [], {'train': [], 'val': []}, {'train': [], 'val': []}
    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            src = simp / split / k / name
            if k != 'vtp' or src.exists():
                (out / split / k / name).symlink_to(src.resolve())
        d = dict(np.load(simp / split / 'spline' / f'{s}.npz', allow_pickle=False))
        for key, pts, shape in (('guide_radius_mm', d['guides'].astype(float), None), ('node_radius_mm', d['nodes'].astype(float), None)):
            if len(pts):
                world = (np.asarray(start, float) + pts.reshape(-1, 3) * SIZE) @ aff[:3, :3].T + aff[:3, 3]
                dist, j = tree.query(world)
                rr = r[j].astype(np.float32)
                d[key] = rr.reshape(len(pts), 64) if key == 'guide_radius_mm' else rr
                dists.append(dist)
                (g_rad if key == 'guide_radius_mm' else n_rad)[split].append(rr)
            else:
                d[key] = np.zeros((0, 64) if key == 'guide_radius_mm' else (0,), np.float32)
        np.savez(out / split / 'spline' / f'{s}.npz', **d)
    cat = lambda x: np.concatenate(x) if x else np.zeros(0)
    return patient, len(items), cat(dists), {k: cat(v) for k, v in g_rad.items()}, {k: cat(v) for k, v in n_rad.items()}


def cmd_radius(a):
    out, simp = a.out / 'cache', a.out / 'simp2'
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    index = {r['sample_id']: r for r in csv.DictReader((a.out / 'splines' / 'patch_index.csv').open())}
    by_patient = defaultdict(list)
    for sp in ('train', 'val'):
        for p in sorted((simp / sp / 'spline').glob('*.npz')):
            row = index[p.stem]; assert row['split'] == sp
            by_patient[row['patient_id']].append((p.stem, sp, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for sp in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / sp / k).mkdir(parents=True)
    dists, g_rad, n_rad, n = [], {'train': [], 'val': []}, {'train': [], 'val': []}, 0
    with Pool(a.workers) as pool:
        for k, (patient, count, dd, gr, nr) in enumerate(pool.imap_unordered(_radius_job, [(p, it, simp, out) for p, it in sorted(by_patient.items())])):
            n += count; dists.append(dd)
            for sp in g_rad:
                g_rad[sp].append(gr[sp]); n_rad[sp].append(nr[sp])
            print(f'radius {k + 1}/{len(by_patient)} {patient}: patches {n}', flush=True)
    for f in ('generation_config.json', 'source_manifest.json', 'simplify_manifest.json'):
        if (simp / f).exists():
            shutil.copy(simp / f, out / f)
    res = dict(out=str(out), patients=len(by_patient), patches=n, radius_source='nearest GT sample (thick_pilot_data_20261207.gt_samples, 0.5 mm)',
               lookup_distance_mm=_q(np.concatenate(dists)))
    for sp in ('train', 'val'):
        res[f'guide_radius_mm_{sp}'] = _q(np.concatenate(g_rad[sp])); res[f'node_radius_mm_{sp}'] = _q(np.concatenate(n_rad[sp]))
    _save(a.out / 'radius_cache.json', res)
    print(json.dumps(res, indent=1), flush=True)


def cmd_plan(a):
    doc = json.loads(PLAN.read_text())
    if ENTRY in doc['datasets']:
        raise SystemExit(f'{ENTRY} already in plan.json')
    shutil.copy(PLAN, a.out / 'plan.json.backup')
    cache = a.out / 'cache'
    tr = sorted(p.stem for p in (cache / 'train' / 'spline').glob('*.npz'))
    va = sorted(p.stem for p in (cache / 'val' / 'spline').glob('*.npz'))
    max_n, empty = 0, Counter()
    for sp, ids in (('train', tr), ('val', va)):
        for s in ids:
            with np.load(cache / sp / 'spline' / f'{s}.npz') as z:
                max_n = max(max_n, len(z['nodes'])); empty[sp] += int(len(z['nodes']) == 0)
    rng = random.Random(364505)
    doc['datasets'][ENTRY] = dict(
        root=str(cache), train_ids=tr, val_ids=va, monitor_train=rng.sample(tr, 256), monitor_val=rng.sample(va, 128),
        max_target_nodes=int(max_n), full_train_count=len(tr), full_val_count=len(va),
        empty_training_patches=empty['train'], empty_validation_patches=empty['val'],
        design='PARSE 2022 (Trexplorer Super data and GT; 0.5 mm; window [-1000, 700] HU) for the tuning search (18 Dec 2026, '
               'scripts/prepare_parse_search_20261218.py): published 72/8/20 split with the 15 gate patients moved to val '
               '(57 / 23 / 20); every artery patch of the 57 training patients + 25% empty patches; 768 + 256 validation '
               'patches (monitor); 64^3 stride 40 pad 0; K8 loop-subdivided; simplified at 2.0 mm; guide_radius_mm / '
               'node_radius_mm from the nearest GT sample')
    PLAN.write_text(json.dumps(doc, indent=1) + '\n')
    print(f'added {ENTRY}: train {len(tr)} (empty {empty["train"]}) val {len(va)} max_target_nodes {max_n}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['sources', 'index', 'select', 'radius', 'plan'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    dict(sources=cmd_sources, index=cmd_index, select=cmd_select, radius=cmd_radius, plan=cmd_plan)[a.cmd](a)


if __name__ == '__main__':
    main()
