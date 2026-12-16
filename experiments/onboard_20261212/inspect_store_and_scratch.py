#!/usr/bin/env python3
"""Inspect $STORE backups and SCRATCH cache integrity for Track B onboarding."""
import json
import os
from pathlib import Path
import nibabel as nib
import numpy as np

STORE = Path(os.environ.get('STORE', '/lustre/fsstor/projects/rech/vnc/upz25mj'))
DS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
PLAN = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/experiments/multidataset_continuous/plan.json')

out = {'store': {}, 'scratch': {}}

for sub in ('', 'datasets-originals-20261105', 'datasets-derived-20261105', 'backup-20261209', 'datasets-recovered-20261209', 'datasets', 'datasets/syntheticMRI'):
    p = STORE / sub if sub else STORE
    if p.exists():
        entries = []
        for x in sorted(p.iterdir()):
            try:
                sz = x.stat().st_size if x.is_file() else None
            except OSError:
                sz = None
            entries.append({'name': x.name, 'is_dir': x.is_dir(), 'size': sz})
        out['store'][sub or '.'] = entries
    else:
        out['store'][sub or '.'] = None

# Check $STORE/datasets/syntheticMRI details
sm_store = STORE / 'datasets/syntheticMRI'
if sm_store.exists():
    sm_info = {}
    for sub in ('raw', 'seg', 'graphs'):
        sp = sm_store / sub
        if sp.exists():
            items = sorted(p.name for p in sp.iterdir())
            sm_info[sub] = {'count': len(items), 'sample': items[:5]}
        else:
            sm_info[sub] = None
    out['store']['syntheticMRI_details'] = sm_info

plan = json.loads(PLAN.read_text())['datasets']

def check_cache(entry_name):
    e = plan[entry_name]
    root = Path(e['root'])
    res = {'root': str(root), 'exists': root.exists(), 'splits': {}}
    if not root.exists():
        return res
    for sp, key in (('train', 'train_ids'), ('val', 'val_ids')):
        ids = e[key]
        sp_res = {'expected': len(ids)}
        for sub, ext in (('raw', '_data.nii.gz'), ('seg', '_seg.nii.gz'), ('vtp', '_graph.vtp'), ('spline', '.npz')):
            ok = 0
            broken = 0
            missing = 0
            for sid in ids:
                f = root / sp / sub / f'{sid}{ext}'
                if f.exists():
                    ok += 1
                elif f.is_symlink():
                    broken += 1
                else:
                    missing += 1
            sp_res[sub] = {'ok': ok, 'broken': broken, 'missing': missing}
        res['splits'][sp] = sp_res
    return res

for entry in ('TopBrainCTA-simp2', 'TopBrainMRA-simp2', 'BRAVA-simp2', 'SyntheticMRI-simp2'):
    out['scratch'][entry] = check_cache(entry)

# Check BRAVA-simp2 patch intensity characteristics per patient (1 patch per patient)
bp_cache = Path(plan['BRAVA-simp2']['root'])
if bp_cache.exists():
    by_pid = {}
    for sp, key in (('train', 'train_ids'), ('val', 'val_ids')):
        for sid in plan['BRAVA-simp2'][key]:
            pid = sid.split('_')[1]
            if pid not in by_pid:
                by_pid[pid] = (sp, sid)
    brava_stats = {}
    for pid, (sp, sid) in sorted(by_pid.items()):
        p = bp_cache / sp / 'raw' / f'{sid}_data.nii.gz'
        if p.exists():
            arr = np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)
            nz = arr[arr > 0]
            brava_stats[pid] = {
                'split': sp,
                'sample_id': sid,
                'zero_frac': float((arr == 0).mean()),
                'max': float(arr.max()),
                'mean': float(arr.mean()),
                'nz_median': float(np.median(nz)) if nz.size else 0.0,
                'nz_p99': float(np.percentile(nz, 99)) if nz.size else 0.0,
                'frac_eq_1': float((arr >= 0.9999).mean()),
            }
    out['scratch']['BRAVA_patch_intensity_sample'] = brava_stats

# Check TopBrain restored sources (train + val patients only)
tb_res = DS / 'TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original'
for entry, mod in (('TopBrainCTA-simp2', 'ct'), ('TopBrainMRA-simp2', 'mr')):
    pids = sorted({sid.split('_')[1] for sp in ('train_ids', 'val_ids') for sid in plan[entry][sp]})
    tb_info = {}
    for pid in pids:
        raw_p = tb_res / mod / 'raw' / f'{pid}.nii.gz'
        seg_p = tb_res / mod / 'seg' / f'{pid}.nii.gz'
        g_p = tb_res / mod / 'graphs/adaptive' / pid
        img = nib.load(str(raw_p))
        seg = nib.load(str(seg_p))
        raw_arr = np.asarray(img.dataobj)
        tb_info[pid] = {
            'shape': list(img.shape),
            'zooms': [round(float(z), 5) for z in img.header.get_zooms()[:3]],
            'axcodes': list(nib.aff2axcodes(img.affine)),
            'units': str(img.header.get_xyzt_units()[0]),
            'seg_same_shape': list(seg.shape) == list(img.shape),
            'graph_exists': (g_p / 'graph.vvg').is_file(),
            'raw_min': float(raw_arr.min()),
            'raw_max': float(raw_arr.max()),
            'zero_frac': float((raw_arr == 0).mean()),
        }
    out['scratch'][f'TopBrain_{mod}_sources'] = tb_info

out_path = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/experiments/onboard_20261212/store_scratch_inventory.json')
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(out, indent=2) + '\n')
print('Wrote', out_path)
