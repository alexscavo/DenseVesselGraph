#!/usr/bin/env python3
"""Thick-vessel pilot data (7 Dec 2026; user: "let's try that with the recommendation"). Training data only.

Pilot (pre-registered in docs/research/parse_dvg_20261128.md, "Thick vessels"): fine-tune the frozen PARSE model in
three matched arms -- ctl (same patches), thick (+ grid patches containing thick vessels, oversampled), thick+sigma
(same + node-heatmap sigma scaled with the GT radius) -- and gate on held-out TRAINING volumes.

select   gate volumes = every 5th PARSE training patient (sorted; held out of every arm's fine-tune data).
         Extra patches: grid positions of the original exhaustive index (patches/patch_index.csv: 64^3 at stride 40)
         of the other training patients, not in the current selection, holding >= MIN_THICK_MM of raw GT centreline
         with radius >= THICK_MM (Trexplorer centrelines, per-point radius, sampled every 0.5 mm); at most PER_PATIENT
         per patient and TOTAL overall, drawn at random (seed SEED). Writes the selection CSV (sample_id, split, kind,
         patient_id) for scripts/generate_synthetic_mri_dataset.py --selection, and select.json.
combine  The pilot cache (new folder): train = base training patches of non-gate patients + the extra patches; val =
         the base validation patches (only used by the trainer's own end-of-run report). raw / seg / vtp are symlinks;
         spline/<id>.npz = the cached targets plus node_radius_mm (per node: radius of the nearest raw GT sample, in mm;
         patch voxel = start + 64 * normalised node) -- read only with --sigma-radius-scale > 0. Checks: every extra
         sample's start in the new index equals the original index. Writes combine.json.
plan     Adds plan entries PARSE-thickpilot-ctl (base non-gate ids) and PARSE-thickpilot-thick (+ extra ids, listed
         OVERSAMPLE times), root = the pilot cache; val / monitor from PARSE-simp2 (monitor filtered to non-gate);
         a backup of plan.json is written first.
usage: thick_pilot_data_20261207.py select|combine|plan --work DIR [--patches-new DIR --cache-new DIR --out-cache DIR]
"""
import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
SRC = BASE / 'sources'
INDEX = BASE / 'patches/patch_index.csv'
SELECTION = BASE / 'selection_4096_1024_e25.csv'
BASE_CACHE = BASE / 'transfer_splines_k8_loops_simp2mm_20261128'
SIZE = 64
THICK_MM, MIN_THICK_MM, PER_PATIENT, TOTAL, SEED, OVERSAMPLE = 5.0, 5.0, 40, 800, 261207, 2


def gt_samples(pid):
    import vessel_graph_tool as VT
    import nibabel as nib
    seg = SRC / 'seg' / f'{pid}.nii.gz'
    g = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / pid, image=seg))
    q, r = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        rr = g.curve_radii(i, 0.5)
        q.append(c)
        r.append(np.full(len(c), np.nan) if rr is None else rr)
    q, r = np.concatenate(q), np.concatenate(r)
    ok = np.isfinite(r)
    return q[ok], r[ok], nib.load(str(seg)).affine


def plan_ids():
    p = json.loads(PLAN.read_text())['datasets']['PARSE-simp2']
    pid = lambda s: s.split('_')[1]  # sample_<patient>_<index>
    return p, pid


def select(a):
    p, pid = plan_ids()
    train_patients = sorted({pid(s) for s in p['train_ids']})
    gate = train_patients[::5]
    chosen = {r['sample_id'] for r in csv.DictReader(SELECTION.open())}
    rows = defaultdict(list)
    for r in csv.DictReader(INDEX.open()):
        if r['split'] == 'train' and r['patient_id'] in train_patients and r['patient_id'] not in gate and r['sample_id'] not in chosen:
            rows[r['patient_id']].append(r)
    rng = np.random.default_rng(SEED)
    cand = []
    for n, (patient, rs) in enumerate(sorted(rows.items())):
        q, r, aff = gt_samples(patient)
        v = q[r >= THICK_MM] @ np.linalg.inv(aff)[:3, :3].T + np.linalg.inv(aff)[:3, 3]
        starts = np.array([[int(x['start_d']), int(x['start_h']), int(x['start_w'])] for x in rs])
        if len(v):
            inside = np.all((v[None] >= starts[:, None] - 0.5) & (v[None] < starts[:, None] + SIZE - 0.5), axis=2)
            mm = inside.sum(1) * 0.5
        else:
            mm = np.zeros(len(rs))
        ok = np.nonzero(mm >= MIN_THICK_MM)[0]
        if len(ok) > PER_PATIENT:
            ok = np.sort(rng.choice(ok, PER_PATIENT, replace=False))
        cand += [(rs[i]['sample_id'], patient, float(mm[i])) for i in ok]
        print(f'{n + 1}/{len(rows)} {patient}: {len(rs)} unselected grid positions, {int((mm >= MIN_THICK_MM).sum())} with thick GT, kept {len(ok)}', flush=True)
    if len(cand) > TOTAL:
        cand = [cand[i] for i in sorted(rng.choice(len(cand), TOTAL, replace=False))]
    a.work.mkdir(parents=True, exist_ok=True)
    with (a.work / 'extra_selection.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['sample_id', 'split', 'kind', 'patient_id'])
        w.writerows([(s, 'train', 'thick', p_) for s, p_, _ in cand])
    base_ids = [s for s in p['train_ids'] if pid(s) not in gate]
    out = dict(definition=__doc__, gate_patients=gate, train_patients=len(train_patients), base_ids=len(base_ids),
               base_ids_removed_for_gate=len(p['train_ids']) - len(base_ids), extra=len(cand),
               extra_patients=sorted({c[1] for c in cand}), extra_thick_mm=dict(median=float(np.median([c[2] for c in cand])) if cand else 0,
                                                                              total=float(sum(c[2] for c in cand))),
               rule=dict(thick_mm=THICK_MM, min_thick_mm=MIN_THICK_MM, per_patient=PER_PATIENT, total=TOTAL, seed=SEED, oversample=OVERSAMPLE))
    (a.work / 'select.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'definition'}, indent=1))


def radius_npz(src_npz, dst_npz, start, q_tree, r, aff):
    d = dict(np.load(src_npz, allow_pickle=False))
    vox = np.asarray(start, float) + d['nodes'].astype(float) * SIZE
    world = vox @ aff[:3, :3].T + aff[:3, 3]
    dist, j = q_tree.query(world)
    d['node_radius_mm'] = r[j].astype(np.float32)
    np.savez(dst_npz, **d)
    return float(dist.max()) if len(dist) else 0.0


def combine(a):
    from scipy.spatial import cKDTree
    p, pid = plan_ids()
    sel = json.loads((a.work / 'select.json').read_text())
    gate = set(sel['gate_patients'])
    chosen = [r['sample_id'] for r in csv.DictReader((a.work / 'extra_selection.csv').open())]
    extra = [s for s in chosen if (a.cache_new / 'train' / 'spline' / f'{s}.npz').is_file()]  # the spline / 2 mm steps may reject a few
    (a.work / 'extra_final.txt').write_text('\n'.join(extra) + '\n')
    print(f'extra: {len(extra)} of {len(chosen)} chosen patches reached the cache', flush=True)
    base = [s for s in p['train_ids'] if pid(s) not in gate]
    old_index = {r['sample_id']: r for r in csv.DictReader(INDEX.open()) if r['split'] == 'train'}
    new_index = {r['sample_id']: r for r in csv.DictReader((a.patches_new / 'patch_index.csv').open())}
    keys = ('patient_id', 'start_d', 'start_h', 'start_w')
    mism = [s for s in extra if any(new_index[s][k] != old_index[s][k] for k in keys)]
    assert not mism, f'extra samples whose index differs from the original grid: {mism[:5]}'
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    for split in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline'):
            (out / split / k).mkdir(parents=True)
    by_patient = defaultdict(list)
    for s in base:
        by_patient[pid(s)].append((s, BASE_CACHE))
    for s in extra:
        by_patient[pid(s)].append((s, a.cache_new))
    worst = 0.0
    for n, (patient, items) in enumerate(sorted(by_patient.items())):
        q, r, aff = gt_samples(patient)
        tree = cKDTree(q)
        for s, cache in items:
            for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
                (out / 'train' / k / name).symlink_to((cache / 'train' / k / name).resolve())
            st = old_index[s]
            worst = max(worst, radius_npz(cache / 'train' / 'spline' / f'{s}.npz', out / 'train' / 'spline' / f'{s}.npz',
                                          (int(st['start_d']), int(st['start_h']), int(st['start_w'])), tree, r, aff))
        print(f'{n + 1}/{len(by_patient)} {patient}: {len(items)} patches', flush=True)
    for s in p['val_ids']:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp'), ('spline', f'{s}.npz')):
            (out / 'val' / k / name).symlink_to((BASE_CACHE / 'val' / k / name).resolve())
    for f in ('generation_config.json', 'source_manifest.json'):
        if (BASE_CACHE / f).exists():
            shutil.copy(BASE_CACHE / f, out / f)
    res = dict(definition=__doc__, base=len(base), extra=len(extra), extra_chosen=len(chosen), val=len(p['val_ids']), node_to_gt_max_mm=worst, out=str(out))
    (a.work / 'combine.json').write_text(json.dumps(res, indent=1) + '\n')
    print({k: v for k, v in res.items() if k != 'definition'})


def plan(a):
    p, pid = plan_ids()
    sel = json.loads((a.work / 'select.json').read_text())
    gate = set(sel['gate_patients'])
    extra = (a.work / 'extra_final.txt').read_text().split()
    base = [s for s in p['train_ids'] if pid(s) not in gate]
    doc = json.loads(PLAN.read_text())
    shutil.copy(PLAN, a.work / 'plan.json.backup')
    common = {k: v for k, v in p.items() if k not in ('root', 'train_ids', 'monitor_train', 'full_train_count', 'design')}
    monitor = [s for s in p['monitor_train'] if pid(s) not in gate]
    for name, ids, design in (('PARSE-thickpilot-ctl', base, 'thick-vessel pilot control: PARSE-simp2 training patches of non-gate patients'),
                              ('PARSE-thickpilot-thick', base + extra * OVERSAMPLE,
                               f'thick-vessel pilot: control ids + {len(extra)} grid patches with >= {MIN_THICK_MM} mm of GT radius >= {THICK_MM} mm, each listed {OVERSAMPLE}x')):
        if name in doc['datasets']:
            raise SystemExit(f'{name} already in the plan')
        doc['datasets'][name] = dict(common, root=str(a.out_cache), train_ids=ids, monitor_train=monitor, full_train_count=len(ids),
                                     design=design + f' (7 Dec 2026; gate patients held out: {sorted(gate)})')
    PLAN.write_text(json.dumps(doc, indent=1) + '\n')
    print('plan entries added', len(base), len(base) + len(extra) * OVERSAMPLE)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('select', 'combine', 'plan'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--patches-new', type=Path)
    ap.add_argument('--cache-new', type=Path)
    ap.add_argument('--out-cache', type=Path)
    a = ap.parse_args()
    dict(select=select, combine=combine, plan=plan)[a.cmd](a)
