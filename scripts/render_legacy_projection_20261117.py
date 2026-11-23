#!/usr/bin/env python3
"""The OLD 2D -> 3D projection of the plant source, written as caches, for the old-vs-new projection arm (17 Nov 2026).

Why. The 3D pilot's plant source is drawn by the new renderer (scripts/render_graph_sources_20261116.py: graph only,
one universal brush width, 5-voxel slab, bending, texture). Until 16 Nov the plants were projected the MICCAI / Berger
way (data/loaders/plants.PlantsDataset without source augmentation; = Image-to-Graph-Vessel 3d/data/
dataset_road_network._project_image_3d with rotation on): the source's own 128 px binary drawing (the plants' own line
widths) is area-resized to 54 x 54, copied into a 5-slice slab at the volume centre (z = 0.5), and padded by 5 voxels
of background to 64^3; graph coordinates (n * 54 + 5) / 64, z = 0.5; no bending, no texture. This script reproduces
that projection exactly (same resize, slab, padding, segmentation occupancy pooling at threshold 0.3), so that the
two arms differ ONLY in the projection:
  same 12,500 plant patches and ids as plan entry Plants3D (12,260 train + the same 240 seeded hold-out as val),
  same GT graphs (combined-k8 plant splines: nodes, edges, full paths), same cache format, same virtual voxel
  (0.6 mm), same 2 mm simplification afterwards, same pretraining and fine-tuning recipe.
Image values in [0, 1] (background 0, as the renderer's output; the loader subtracts its foreground mean). Random
rotations / flips are the training loader's, as for every source.

usage (CPU job): RUN_SCRIPT=scripts/render_legacy_projection_20261117.py sbatch ... simplify_caches_cpu.slurm [--limit N]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from data.spline_targets import fit_spline, resample  # noqa: E402

DATA = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
COMBINED = DATA / 'biological_mixture_20261015/combined-k8/train'
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
OUT = DATA / 'rendered_sources_20261116/plants_legacy'
SIZE, PAD, DEPTH = 64, 5, 5
INNER = SIZE - 2 * PAD
VOXEL_MM, CONTROLS, SAMPLES = 0.6, 8, 64   # as the new renderer
CONSTANTS = dict(SIZE=SIZE, PAD=PAD, INNER=INNER, DEPTH=DEPTH, Z=0.5, VOXEL_MM=VOXEL_MM, CONTROLS=CONTROLS, SAMPLES=SAMPLES,
                 resize='area (MONAI Resize default) for the image; occupancy max-pool of (seg/255 >= 0.3) for the mask')


def project(sample_id):
    """sample_id 'train_plants_sample_XXXXXX' -> image (64^3, [0, 1]), segmentation, cache, stats."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    stem = sample_id[len('train_'):]
    img = torch.from_numpy(np.asarray(Image.open(COMBINED / 'raw' / f'{stem}_data.png').convert('L'), np.float32) / 255.)
    seg = torch.from_numpy((np.asarray(Image.open(COMBINED / 'seg' / f'{stem}_seg.png').convert('L'), np.float32) / 255. >= .3).astype(np.float32))
    img = F.interpolate(img[None, None], size=(INNER, INNER), mode='area')[0, 0].numpy()
    seg = F.adaptive_max_pool2d(seg[None, None], (INNER, INNER))[0, 0].numpy()
    centre = round(.5 * INNER)
    image = np.zeros((SIZE,) * 3, np.float32)
    segmentation = np.zeros((SIZE,) * 3, np.uint8)
    for dz in range(-(DEPTH // 2), DEPTH // 2 + 1):
        image[PAD:PAD + INNER, PAD:PAD + INNER, PAD + centre + dz] = img
        segmentation[PAD:PAD + INNER, PAD:PAD + INNER, PAD + centre + dz] = seg > 0
    with np.load(COMBINED / 'spline' / f'{stem}.npz') as z:
        nodes2, edges = z['nodes'][:, :2].astype(float), z['edges'].astype(int).reshape(-1, 2)
        off = z['path_offsets']
        paths2 = [z['full_paths'][off[i]:off[i + 1], :2].astype(float) for i in range(len(off) - 1)]
        boundary = z['boundary'] if 'boundary' in z.files else np.zeros(len(nodes2), bool)
    lift = lambda yx: np.column_stack([(yx * INNER + PAD) / SIZE, np.full(len(yx), .5)])
    nodes3, paths3 = lift(nodes2), [lift(p) for p in paths2]
    for k, (i, j) in enumerate(edges):
        paths3[k][0], paths3[k][-1] = nodes3[i], nodes3[j]
    metric = np.eye(3) * SIZE * VOXEL_MM
    inv = np.linalg.inv(metric)
    controls, curves, guides = [], [], []
    for p in paths3:
        mm = p @ metric.T
        fitted, curve = fit_spline(mm, CONTROLS, SAMPLES)
        controls.append(fitted @ inv.T); curves.append(curve @ inv.T); guides.append(resample(mm, SAMPLES) @ inv.T)
    cache = dict(nodes=nodes3.astype('float32'), edges=edges.astype('int64'),
                 controls=np.asarray(controls, 'float32').reshape(len(edges), CONTROLS, 3),
                 curves=np.asarray(curves, 'float32').reshape(len(edges), SAMPLES, 3),
                 guides=np.asarray(guides, 'float32').reshape(len(edges), SAMPLES, 3),
                 metric=metric.astype('float32'),
                 full_paths=(np.concatenate(paths3) if paths3 else np.zeros((0, 3))).astype('float32'),
                 path_offsets=np.r_[0, np.cumsum([len(p) for p in paths3])].astype('int64'),
                 boundary=np.asarray(boundary, bool), family=np.array('bspline'))
    stats = dict(nodes=len(nodes3), edges=len(edges), foreground_voxels=int(segmentation.sum()))
    return image, segmentation, cache, stats


def job(args):
    sample_id, leaf = args
    import nibabel as nib
    from simplify_graph_caches_20261110 import write_vtp
    try:
        image, seg, cache, stats = project(sample_id)
        nib.save(nib.Nifti1Image(image, np.eye(4)), str(leaf / 'raw' / f'{sample_id}_data.nii.gz'))
        nib.save(nib.Nifti1Image(seg, np.eye(4)), str(leaf / 'seg' / f'{sample_id}_seg.nii.gz'))
        np.savez_compressed(leaf / 'spline' / f'{sample_id}.npz', **cache)
        write_vtp(leaf / 'vtp' / f'{sample_id}_graph.vtp', cache['nodes'], cache['edges'])
        return dict(sample_id=sample_id, **stats)
    except Exception as error:  # recorded, never silent
        return dict(sample_id=sample_id, error=repr(error))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = p.parse_args()
    out = OUT.parent / (OUT.name + '_smoke') if a.limit else OUT
    if (out / 'generation_config.json').exists():
        raise SystemExit(f'{out} exists: refusing to overwrite')
    entry = json.loads(PLAN.read_text())['datasets']['Plants3D']
    started = time.time()
    summary = dict(script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), ids_from='plan entry Plants3D',
                   constants=CONSTANTS, splits={})
    for split, ids in (('train', entry['train_ids']), ('val', entry['val_ids'])):
        ids = ids[:a.limit] if a.limit else ids
        leaf = out / split
        for folder in ('raw', 'seg', 'spline', 'vtp'):
            (leaf / folder).mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(job, [(i, leaf) for i in ids], chunksize=16))
        with (out / f'render_{split}.jsonl').open('w') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows)
        ok = [r for r in rows if 'error' not in r]
        summary['splits'][split] = dict(inputs=len(ids), written=len(ok), errors=len(rows) - len(ok),
                                        mean_nodes=float(np.mean([r['nodes'] for r in ok])) if ok else 0.,
                                        mean_foreground_voxels=float(np.mean([r['foreground_voxels'] for r in ok])) if ok else 0.)
        print(split, json.dumps(summary['splits'][split]), flush=True)
        errs = [r for r in rows if 'error' in r][:3]
        if errs:
            print('first errors', errs, flush=True)
    summary['seconds'] = time.time() - started
    (out / 'generation_config.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
