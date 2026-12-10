#!/usr/bin/env python3
"""T2 context stream + radius-scaled node target, 2 x 2 pilot: shared context helpers and the pilot cache (10 Dec 2026;
docs/research/scale_normalisation_20261209.md, "T2 + thick-vessel follow-up: 2 x 2 pilot").

Context crop (one rule for training caches and whole-volume decoding, so both see identical values):
  for a fine 64^3 window starting at voxel s (per axis), the context crop is the 256^3 fine-voxel block starting at
  s - 96 (centred on the fine window; the fine window is its central 64^3), padded with the normalised background 0.0
  (window -1000..700 HU -> -1000 HU) outside the volume, then block-averaged 4 x 4 x 4 (anti-aliased downsampling) to
  64^3 voxels of 4x the spacing (PARSE: 2 mm voxels, 128 mm field), rounded through float16 (the cache's storage type).
  The fine window is exactly the central 16^3 of the context grid (context voxels 24..39). Patch starts are not
  multiples of 4 (endpoint-distributed grid), so the block phase follows each window (computed per window, not from one
  downsampled volume); values equal a once-downsampled volume wherever the phases coincide.
Context target: the raw GT centreline (Trexplorer trees, sources/graphs/adaptive/<patient>, every edge sampled every
  0.5 mm, world -> voxel with the inverse affine of the segmentation) rasterised on the same context grid: a context voxel
  is 1 when a GT sample falls in its 4^3 fine-voxel cell. No dilation (the context voxel is 2 mm wide).

build  New cache (nothing existing is modified): for the plan entry's ids (PARSE-thickpilot-ctl training ids = PARSE-simp2
       training patches of the 57 non-gate patients; PARSE-simp2 validation ids):
         <split>/{raw,seg,vtp}/   symlinks to the radius cache's files (resolved: the PARSE-simp2 patches);
         <split>/spline/<id>.npz  the radius cache npz (PARSE-simp2 targets + guide_radius_mm, radius head labels) plus
                                  node_radius_mm (per node: radius of the nearest raw GT sample, mm; as
                                  thick_pilot_data_20261207.radius_npz) for --sigma-radius-scale;
         <split>/context/<id>.npz image (64^3 float16, normalised [0, 1] like the patch) and line (64^3 uint8).
       Checks per patch (the build stops on failure): the stored fine patch equals the crop of the normalised volume at
       its start (< 1e-5, as predict_volume_grid's check 1); the central 16^3 of the context crop equals the 4^3 block
       average of the stored fine patch (<= 1e-3: float16 rounding); node_radius_mm equals the thick pilot cache's value
       where that cache has the sample. Recorded: the share of the patch's own GT guide points whose context voxel has a
       line voxel within one context voxel (expected ~1; the patch GT is simplified at 2 mm).
plan   Plan entry PARSE-t2pilot: PARSE-thickpilot-ctl's training ids and monitor_train (non-gate), PARSE-simp2's
       validation ids and monitor_val, root = the new cache; plan.json backed up first.
usage: context_stream_20261210.py build|plan --work DIR --out-cache DIR [--workers N] [--limit N]
"""
import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
SRC = BASE / 'sources'
INDEX = BASE / 'patches/patch_index.csv'
RADIUS_CACHE = BASE / 'radius_cache_20261208'
THICK_CACHE = BASE / 'thickpilot_cache_20261207'
SIMP_CACHE = BASE / 'transfer_splines_k8_loops_simp2mm_20261128'
TRAIN_ENTRY, VAL_ENTRY, NEW_ENTRY = 'PARSE-thickpilot-ctl', 'PARSE-simp2', 'PARSE-t2pilot'
SIZE, FACTOR = 64, 4
MARGIN = (SIZE * FACTOR - SIZE) // 2  # 96 fine voxels on each side of the fine window
CENTRE = slice(MARGIN // FACTOR, (MARGIN + SIZE) // FACTOR)  # context voxels 24..39 = the fine window
PAD = 0.0  # normalised background (window -1000..700 HU: -1000 HU -> 0)


def context_crop(volume, start, pad=PAD):
    """(64, 64, 64) float32 context crop of a normalised volume (D, H, W) for the fine window at `start`, rounded through
    float16 (module docstring)."""
    span = SIZE * FACTOR
    lo = [int(s) - MARGIN for s in start]
    block = np.full((span,) * 3, pad, np.float32)
    src = tuple(slice(max(a, 0), min(a + span, n)) for a, n in zip(lo, volume.shape))
    dst = tuple(slice(s.start - a, s.stop - a) for s, a in zip(src, lo))
    block[dst] = volume[src]
    c = block.reshape(SIZE, FACTOR, SIZE, FACTOR, SIZE, FACTOR).mean(axis=(1, 3, 5), dtype=np.float32)
    return c.astype(np.float16).astype(np.float32)


def coarse_line(points_vox, start):
    """(64, 64, 64) uint8: context voxels holding at least one GT centreline point (fine voxel coordinates, volume frame)."""
    lo = np.asarray(start, float) - MARGIN
    k = np.floor((points_vox - lo + 0.5) / FACTOR).astype(np.int64)
    ok = np.all((k >= 0) & (k < SIZE), axis=1)
    line = np.zeros((SIZE,) * 3, np.uint8)
    line[tuple(k[ok].T)] = 1
    return line


def gt_centreline(patient):
    """Raw GT tree of a PARSE patient: (all samples every 0.5 mm in fine voxel coordinates, samples with a finite radius in
    world mm, their radii in mm, seg affine)."""
    import nibabel as nib
    import vessel_graph_tool as VT
    seg = SRC / 'seg' / f'{patient}.nii.gz'
    aff = nib.load(str(seg)).affine
    g = VT.VesselGraph.from_doc(VT.import_source(SRC / 'graphs' / 'adaptive' / patient, image=seg))
    q, r = [], []
    for i in range(len(g.edges)):
        c = g.curve(i, 0.5)
        rr = g.curve_radii(i, 0.5)
        q.append(c)
        r.append(np.full(len(c), np.nan) if rr is None else rr)
    q, r = np.concatenate(q), np.concatenate(r)
    inv = np.linalg.inv(aff)
    vox = q @ inv[:3, :3].T + inv[:3, 3]
    ok = np.isfinite(r)
    return vox, q[ok], r[ok], aff


def entry_ids():
    doc = json.loads(PLAN.read_text())['datasets']
    tr, va = doc[TRAIN_ENTRY], doc[VAL_ENTRY]
    sel = json.loads((ROOT / 'experiments/thick_pilot_20261207/select.json').read_text())
    gate = set(sel['gate_patients'])
    expect = [s for s in va['train_ids'] if s.split('_')[1] not in gate]
    assert tr['train_ids'] == expect, f'{TRAIN_ENTRY} train_ids are not the non-gate PARSE-simp2 training ids'
    assert not gate & {s.split('_')[1] for s in tr['train_ids'] + tr['monitor_train']}, 'a gate patient in the training data'
    return tr, va, sorted(gate)


def patient_job(job):
    import nibabel as nib
    from scipy.spatial import cKDTree
    import predict_volume_grid_20261112 as P
    patient, items, out, normalization = job
    raw = nib.load(str(SRC / 'raw' / f'{patient}.nii.gz'))
    vol = P.normalise(raw, normalization)
    vox, q, r, aff = gt_centreline(patient)
    assert np.allclose(raw.affine, aff, atol=1e-4), (patient, 'raw / seg affine differ')
    tree = cKDTree(q)
    st = dict(patches=0, fine_max_diff=0.0, centre_max_diff=0.0, node_to_gt_max_mm=0.0, line_voxels=[], guide_hit=[0, 0],
              node_radius_vs_thick=[0, 0], context_pad_fraction=[], radius_nodes=[])
    for s, split, start in items:
        for k, name in (('raw', f'{s}_data.nii.gz'), ('seg', f'{s}_seg.nii.gz'), ('vtp', f'{s}_graph.vtp')):
            (out / split / k / name).symlink_to((RADIUS_CACHE / split / k / name).resolve())
        d = dict(np.load(RADIUS_CACHE / split / 'spline' / f'{s}.npz', allow_pickle=False))
        assert 'guide_radius_mm' in d, s
        nv = np.asarray(start, float) + d['nodes'].astype(float) * SIZE
        world = nv @ aff[:3, :3].T + aff[:3, 3]
        if len(world):
            dist, j = tree.query(world)
            d['node_radius_mm'] = r[j].astype(np.float32)
            st['node_to_gt_max_mm'] = max(st['node_to_gt_max_mm'], float(dist.max()))
            st['radius_nodes'] += d['node_radius_mm'].tolist()
        else:
            d['node_radius_mm'] = np.zeros(0, np.float32)
        thick = THICK_CACHE / split / 'spline' / f'{s}.npz'
        if thick.exists():
            with np.load(thick) as z:  # its validation npz are plain PARSE-simp2 links (no node_radius_mm)
                same = None if 'node_radius_mm' not in z.files else bool(
                    np.array_equal(z['node_radius_mm'], d['node_radius_mm']) and np.array_equal(z['nodes'], d['nodes']))
            if same is not None:
                st['node_radius_vs_thick'][0] += int(same)
                st['node_radius_vs_thick'][1] += 1
                assert same, f'{s}: node_radius_mm differs from the thick pilot cache'
        np.savez(out / split / 'spline' / f'{s}.npz', **d)
        fine = np.asanyarray(nib.load(str(RADIUS_CACHE / split / 'raw' / f'{s}_data.nii.gz')).dataobj).astype(np.float32)
        crop = vol[start[0]:start[0] + SIZE, start[1]:start[1] + SIZE, start[2]:start[2] + SIZE]
        dfine = float(np.abs(crop.astype(np.float64) - fine).max())
        assert dfine < 1e-5, f'{s}: stored patch != volume crop at {start} ({dfine})'
        ctx = context_crop(vol, start)
        blk = fine.reshape(16, 4, 16, 4, 16, 4).mean(axis=(1, 3, 5), dtype=np.float64)
        dc = float(np.abs(ctx[CENTRE, CENTRE, CENTRE] - blk).max())
        assert dc <= 1e-3, f'{s}: context centre != block average of the patch ({dc})'
        line = coarse_line(vox, start)
        g = d['guides'].reshape(-1, 3).astype(float) * SIZE + np.asarray(start, float)  # patch GT guides, volume voxels
        if len(g):
            k = np.floor((g - (np.asarray(start, float) - MARGIN) + 0.5) / FACTOR).astype(int)
            near = np.zeros(len(k), bool)
            for o in np.ndindex(3, 3, 3):
                kk = np.clip(k + np.asarray(o) - 1, 0, SIZE - 1)
                near |= line[tuple(kk.T)] > 0
            st['guide_hit'][0] += int(near.sum())
            st['guide_hit'][1] += len(near)
        lo = np.asarray(start) - MARGIN
        inside = np.prod([min(a + SIZE * FACTOR, n) - max(a, 0) for a, n in zip(lo, vol.shape)]) / float((SIZE * FACTOR) ** 3)
        st['context_pad_fraction'].append(1.0 - float(inside))
        np.savez_compressed(out / split / 'context' / f'{s}.npz', image=ctx.astype(np.float16), line=line)
        st['patches'] += 1
        st['fine_max_diff'] = max(st['fine_max_diff'], dfine)
        st['centre_max_diff'] = max(st['centre_max_diff'], dc)
        st['line_voxels'].append(int(line.sum()))
    return patient, st


def build(a):
    tr, va, gate = entry_ids()
    out = a.out_cache
    if out.exists():
        raise SystemExit(f'{out} exists; not overwriting')
    gen = json.loads((RADIUS_CACHE / 'generation_config.json').read_text())
    assert gen['normalization'] == 'window_-1000_700_v1' and list(gen['crop_size']) == [SIZE] * 3, gen
    index = {r['sample_id']: r for r in csv.DictReader(INDEX.open())}
    by_patient = defaultdict(list)
    for split, ids in (('train', tr['train_ids']), ('val', va['val_ids'])):
        for s in ids:
            row = index[s]
            assert row['split'] == split, (s, row['split'], split)
            by_patient[row['patient_id']].append((s, split, (int(row['start_d']), int(row['start_h']), int(row['start_w']))))
    for split in ('train', 'val'):
        for k in ('raw', 'seg', 'vtp', 'spline', 'context'):
            (out / split / k).mkdir(parents=True)
    for f in ('generation_config.json', 'source_manifest.json'):
        shutil.copy(RADIUS_CACHE / f, out / f)
    shutil.copy(SIMP_CACHE / 'simplify_manifest.json', out / 'simplify_manifest.json')  # tools find the generator folder
    jobs = [(p, items, out, gen['normalization']) for p, items in sorted(by_patient.items())]
    if a.limit:
        jobs = jobs[:a.limit]
    stats = {}
    with Pool(a.workers) as pool:
        for n, (patient, st) in enumerate(pool.imap_unordered(patient_job, jobs)):
            stats[patient] = st
            print(f'{n + 1}/{len(jobs)} {patient}: {st["patches"]} patches, fine diff {st["fine_max_diff"]:.2g}, context centre diff '
                  f'{st["centre_max_diff"]:.2g}, guide points near the context line {st["guide_hit"][0]}/{st["guide_hit"][1]}', flush=True)
    t = lambda k: sum(s[k] for s in stats.values())
    cat = lambda k: np.concatenate([np.asarray(s[k], float) for s in stats.values()] or [np.zeros(0)])
    lv, pad, rn = cat('line_voxels'), cat('context_pad_fraction'), cat('radius_nodes')
    res = dict(definition=__doc__, out=str(out), entry=NEW_ENTRY, gate_patients=gate, patients=len(stats), patches=t('patches'),
               train=len(tr['train_ids']), val=len(va['val_ids']), limit=a.limit,
               fine_patch_max_abs_diff=max(s['fine_max_diff'] for s in stats.values()),
               context_centre_vs_block_average_max_abs_diff=max(s['centre_max_diff'] for s in stats.values()),
               node_to_gt_max_mm=max(s['node_to_gt_max_mm'] for s in stats.values()),
               node_radius_equal_to_thick_pilot=[sum(s['node_radius_vs_thick'][0] for s in stats.values()),
                                                 sum(s['node_radius_vs_thick'][1] for s in stats.values())],
               patch_guide_points_near_context_line=[sum(s['guide_hit'][0] for s in stats.values()), sum(s['guide_hit'][1] for s in stats.values())],
               context_line_voxels_per_patch=dict(median=float(np.median(lv)), p90=float(np.percentile(lv, 90)), zero=int((lv == 0).sum())),
               context_pad_fraction=dict(median=float(np.median(pad)), p90=float(np.percentile(pad, 90)), max=float(pad.max())),
               node_radius_mm=dict(p50=float(np.median(rn)), p90=float(np.percentile(rn, 90)), p99=float(np.percentile(rn, 99)),
                                   max=float(rn.max()), ge5=int((rn >= 5).sum()), n=int(len(rn))) if len(rn) else {})
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / ('cache_build_smoke.json' if a.limit else 'cache_build.json')).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'definition'}, indent=1))


def add_plan(a):
    tr, va, gate = entry_ids()
    doc = json.loads(PLAN.read_text())
    if NEW_ENTRY in doc['datasets']:
        raise SystemExit(f'{NEW_ENTRY} already in the plan')
    for split, ids in (('train', tr['train_ids']), ('val', va['val_ids'])):
        missing = [s for s in ids if not (a.out_cache / split / 'context' / f'{s}.npz').is_file()]
        assert not missing, f'{len(missing)} {split} ids without a context file, e.g. {missing[:3]}'
    a.work.mkdir(parents=True, exist_ok=True)
    shutil.copy(PLAN, a.work / 'plan.json.backup')
    e = {k: v for k, v in va.items() if k not in ('root', 'train_ids', 'monitor_train', 'full_train_count', 'design')}
    e.update(root=str(a.out_cache), train_ids=tr['train_ids'], monitor_train=tr['monitor_train'], full_train_count=len(tr['train_ids']),
             design=(f'T2 + thick-vessel 2 x 2 pilot (10 Dec 2026; scripts/context_stream_20261210.py): PARSE-simp2 training patches of '
                     f'the non-gate patients (gate patients held out: {gate}) + PARSE-simp2 validation patches; spline npz carry '
                     f'guide_radius_mm (radius head) and node_radius_mm (--sigma-radius-scale); context/<id>.npz = 4x context crop '
                     f'+ coarse GT centreline (--context-stream)'))
    doc['datasets'][NEW_ENTRY] = e
    PLAN.write_text(json.dumps(doc, indent=1) + '\n')
    print('plan entry added', NEW_ENTRY, len(e['train_ids']), len(e['val_ids']), len(e['monitor_train']), len(e.get('monitor_val', [])))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('build', 'plan'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out-cache', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='smoke: first N patients only (separate output folder)')
    a = ap.parse_args()
    dict(build=build, plan=add_plan)[a.cmd](a)
