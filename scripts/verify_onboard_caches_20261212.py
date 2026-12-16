#!/usr/bin/env python3
"""Verify all 4 Track B onboarded caches, test SyntheticMRIDataset loading/augmentation/targets,
and write experiments/onboard_20261212/{plan_entries.json,onboard_summary.json}.
Never modifies experiments/multidataset_continuous/plan.json.
"""
import json
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from data.loaders.discovery import discover_synthetic_mri  # noqa: E402
from data.loaders.synthetic_mri import SyntheticMRIDataset  # noqa: E402
import node_heatmap_probe_20261030 as NH  # noqa: E402

W = ROOT / 'experiments/onboard_20261212'
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'

ENTRIES = [
    ('TopBrainCTA-iso0484', 'TopBrainCTA-simp2'),
    ('TopBrainMRA-iso0332', 'TopBrainMRA-simp2'),
    ('BRAVA-simp2-radius', 'BRAVA-simp2'),
    ('SyntheticMRI-simp2-radius', 'SyntheticMRI-simp2'),
]


def _check_npz_one(job):
    root_str, split, sid = job
    root = Path(root_str)
    for folder, suffix in (
        ('raw', f'{sid}_data.nii.gz'),
        ('seg', f'{sid}_seg.nii.gz'),
        ('vtp', f'{sid}_graph.vtp'),
        ('spline', f'{sid}.npz'),
    ):
        p = root / split / folder / suffix
        if not p.is_file():
            return sid, f'missing_or_broken:{p}'
    npz_p = root / split / 'spline' / f'{sid}.npz'
    with np.load(npz_p, allow_pickle=False) as z:
        for req in ('nodes', 'edges', 'controls', 'curves', 'guides', 'metric', 'guide_radius_mm', 'node_radius_mm'):
            if req not in z.files:
                return sid, f'missing_key:{req}'
        nodes = z['nodes']
        edges = z['edges']
        n_nodes = len(nodes)
        n_edges = len(edges)
        gr = z['guide_radius_mm']
        nr = z['node_radius_mm']
        if gr.shape != (n_edges, 64) or gr.dtype != np.float32:
            return sid, f'bad_guide_radius_shape_or_dtype:{gr.shape}:{gr.dtype}:{n_edges}'
        if nr.shape != (n_nodes,) or nr.dtype != np.float32:
            return sid, f'bad_node_radius_shape_or_dtype:{nr.shape}:{nr.dtype}:{n_nodes}'
        if not np.isfinite(gr).all() or (gr <= 0).any():
            return sid, f'invalid_guide_radius_values'
        if not np.isfinite(nr).all() or (nr <= 0).any():
            return sid, f'invalid_node_radius_values'
        if z['controls'].shape != (n_edges, 8, 3) or z['guides'].shape != (n_edges, 64, 3):
            return sid, f'bad_spline_shape'
        for k in ('nodes', 'controls', 'curves', 'guides', 'metric'):
            if not np.isfinite(z[k]).all():
                return sid, f'non_finite:{k}'
    return sid, None


def main():
    plan_doc = json.loads(PLAN.read_text())['datasets']
    merged = {}
    verif = {}

    NH.RADIUS_SIGMA = 0.5
    device = torch.device('cpu')

    for new_name, base_name in ENTRIES:
        pfile = W / f'plan_entry_{new_name}.json'
        assert pfile.is_file(), f'Missing {pfile}'
        part = json.loads(pfile.read_text())
        assert list(part.keys()) == [new_name], (pfile, list(part.keys()))
        entry = part[new_name]
        base = plan_doc[base_name]
        root = Path(entry['root'])
        assert root.is_dir(), root
        assert not (root / 'test').exists(), f'Unexpected test dir under {root}!'

        base_tr_pids = sorted({s.split('_')[1] for s in base['train_ids']})
        base_va_pids = sorted({s.split('_')[1] for s in base['val_ids']})
        new_tr_pids = sorted({s.split('_')[1] for s in entry['train_ids']})
        new_va_pids = sorted({s.split('_')[1] for s in entry['val_ids']})
        assert base_tr_pids == new_tr_pids, (new_name, 'train_pids mismatch', base_tr_pids, new_tr_pids)
        assert base_va_pids == new_va_pids, (new_name, 'val_pids mismatch', base_va_pids, new_va_pids)
        assert not (set(new_tr_pids) & set(new_va_pids)), (new_name, 'train/val overlap')

        jobs = (
            [(str(root), 'train', s) for s in entry['train_ids']]
            + [(str(root), 'val', s) for s in entry['val_ids']]
        )
        errors = []
        with Pool(min(32, os.cpu_count() or 8)) as pool:
            for sid, err in pool.imap_unordered(_check_npz_one, jobs):
                if err is not None:
                    errors.append((sid, err))
        assert not errors, (new_name, len(errors), errors[:5])

        # Verify SyntheticMRIDataset loading + augmentation + sigma-radius targets
        by_id = {}
        for split in ('train', 'val'):
            for r in discover_synthetic_mri(root, split):
                by_id[r.sample_id] = r
        tr_sample = [by_id[s] for s in entry['monitor_train'][:8]]
        va_sample = [by_id[s] for s in entry['monitor_val'][:8]]
        ds_tr = SyntheticMRIDataset(
            tr_sample, augment=True, rotate_90=True, flip=True, zoom_range=None,
            spline_controls=8, foreground_mean=0.33335259556770325,
            rng=random.Random(364505),
        )
        ds_va = SyntheticMRIDataset(
            va_sample, augment=False, zoom_range=None,
            spline_controls=8, foreground_mean=0.33335259556770325,
        )
        imgs_t, nodes_t, edges_t, geom_t = NH.collate([ds_tr[i] for i in range(len(ds_tr))])
        heat_t, off_t, peak_t, line_t = NH.targets(nodes_t, geom_t, device, sigma=1.5)
        imgs_v, nodes_v, edges_v, geom_v = NH.collate([ds_va[i] for i in range(len(ds_va))])
        heat_v, off_v, peak_v, line_v = NH.targets(nodes_v, geom_v, device, sigma=1.5)
        for g_list, n_list, e_list in ((geom_t, nodes_t, edges_t), (geom_v, nodes_v, edges_v)):
            for g, n, e in zip(g_list, n_list, e_list):
                assert tuple(g['guide_radius_mm'].shape) == (len(e), 64)
                assert tuple(g['node_radius_mm'].shape) == (len(n),)
                assert torch.isfinite(g['guide_radius_mm']).all() and (g['guide_radius_mm'] > 0).all()
                assert torch.isfinite(g['node_radius_mm']).all() and (g['node_radius_mm'] > 0).all()
        assert imgs_t.shape == (len(ds_tr), 1, 64, 64, 64) and torch.isfinite(imgs_t).all()
        assert torch.isfinite(heat_t).all() and torch.isfinite(heat_v).all()

        gen_cfg = json.loads((root / 'generation_config.json').read_text()) if (root / 'generation_config.json').is_file() else {}
        verif[new_name] = dict(
            root=str(root),
            base_entry=base_name,
            train_patients=len(new_tr_pids),
            val_patients=len(new_va_pids),
            train_patches=len(entry['train_ids']),
            val_patches=len(entry['val_ids']),
            max_target_nodes=entry['max_target_nodes'],
            loop_training_patches=entry.get('loop_training_patches'),
            loop_validation_patches=entry.get('loop_validation_patches'),
            normalization=gen_cfg.get('normalization'),
            patch_size=gen_cfg.get('patch_size'),
            pad=gen_cfg.get('pad'),
            crop_size=gen_cfg.get('crop_size'),
            maximum_stride=gen_cfg.get('maximum_stride'),
            checked_files_and_npz=len(jobs),
            all_files_ok=True,
            loader_smoke_train_batch=list(imgs_t.shape),
            loader_smoke_val_batch=list(imgs_v.shape),
            exact_base_patch_ids_match=(
                entry['train_ids'] == base['train_ids'] and entry['val_ids'] == base['val_ids']
            ),
        )
        merged[new_name] = entry
        print(f'VERIFIED {new_name}: {len(jobs)} patches, loader+aug+targets OK ({gen_cfg.get("normalization")})', flush=True)

    (W / 'plan_entries.json').write_text(json.dumps(merged, indent=1) + '\n')
    print(f'wrote {W / "plan_entries.json"} with {list(merged.keys())}', flush=True)

    summary = dict(
        status='complete_with_notes',
        plan_json_modified=False,
        plan_entries_path=str(W / 'plan_entries.json'),
        verification=verif,
        artifacts={
            'TopBrainCTA-iso0484': {
                'resample': json.loads((W / 'topbrain_ct_iso0484_resample.json').read_text()),
                'cache': json.loads((W / 'topbrain_ct_iso0484_cache.json').read_text()),
                'inside_mask_share_note': (
                    'Exact t4_resample_20261209.py (order=0 NN on seg) gave inside_mask_share=0.966368 (below 0.97) '
                    'over 97,436 curve points across 20 CT volumes (native=0.99832), because 10/20 scans coarsen from '
                    '0.398-0.461 mm to 0.484375 mm on 1-voxel thin distal branches; 99.983% of points lie within 1 '
                    'isotropic voxel (3x3x3=0.99983, outside p50=0.353 mm, p95=0.464 mm). Spline crops use world-mm '
                    'GT graphs directly, and radii come from native CT mask EDT ridge.'
                ),
            },
            'TopBrainMRA-iso0332': {
                'resample': json.loads((W / 'topbrain_mr_iso0332_resample.json').read_text()),
                'cache': json.loads((W / 'topbrain_mr_iso0332_cache.json').read_text()),
            },
            'BRAVA-simp2-radius': {
                'norm_audit': {k: v for k, v in json.loads((W / 'brava_norm_audit.json').read_text()).items() if k != 'per_patient'},
                'radius_distribution': json.loads((W / 'brava_radius_distribution.json').read_text()),
                'cache': json.loads((W / 'brava_radius_cache.json').read_text()),
                'normalization_note': (
                    'Audited all 47 train+val BRAVA volumes: 47/47 (100%) hit P99.5 fallback under legacy_mad_clip_v1 '
                    '(thr_ratio_nz_over_leg median=1.263, legacy nonzero median=0.658 vs nonzero-mad median=0.525, '
                    'clipping 1.47% vs 0.30% of brain voxels). Regenerated BRAVA-simp2-radius patches with --nonzero-mad '
                    '(legacy_mad_clip_v1_nonzero) and native SWC physical radii.'
                ),
            },
            'SyntheticMRI-simp2-radius': {
                'cache': json.loads((W / 'synthetic_radius_cache.json').read_text()),
            },
        },
    )
    (W / 'onboard_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(f'wrote {W / "onboard_summary.json"}', flush=True)


if __name__ == '__main__':
    main()
