#!/usr/bin/env python3
"""Render 2D source graphs (plants, leaves, roads, procedural trees) into 3D training patches, identically for every
source (16 Nov 2026; pretraining pilot E4-pilot of docs/research/journal_plan_20261104.md).

Decisions (user, 16 Nov 2026): every source is drawn from its GT graph only (node positions, edges, dense edge paths);
no per-source or per-target attribute is used (the sources' own drawing widths are discarded, target radii are not
used). One line profile and one width rule for all. Then the MICCAI slab, the 17 Oct bending and the 17 Oct texture.

Per patch (one deterministic random draw per sample, seeded by --seed, the source name and the sample id):
  1. Drawing (64 x 64): each edge gets a radius r ~ U(R_MIN, R_MAX) voxels, constant along the edge; a pixel's value is
     the max over the edge's densified path points of sigmoid((r - d) / SOFT): an anti-aliased disk brush. Junctions
     blend by the max.
  2. Slab: the drawing is extruded over SLAB voxels in depth, centred at a random depth z0 (MICCAI: 5-voxel slab).
  3. Bending: the smooth height field of data/source_augmentation.py (same constants: node shifts N(0, 5) voxels, RBF
     exp(-d^2 / 200), ridge 0.05, scaled so |h| <= clearance (10 voxels) and slope <= 1). The slab is evaluated at depth
     z - z0 - h(y, x) instead of being resampled, so it stays sharp; nodes and paths get z = z0 + h(y, x), the same field.
  4. Texture: the textured_soft compositing of data/source_augmentation.py (same constants), alpha = the slab blurred by
     sigma ~ U(0.5, 0.8). Written in [0, 1] like the target patches (the loader subtracts its foreground mean).
  5. GT cache in the target format: nodes (index / 64), edges, full_paths + path_offsets, guides (64 points), K8
     controls / curves (data.spline_targets.fit_spline), metric = diag(64 * VOXEL_MM), boundary flags kept from the
     source. Segmentation = slab value >= 0.5.
The 2 mm GT simplification is applied afterwards with scripts/simplify_graph_caches_20261110.py, as for the targets.

Input: a folder of source npz files with keys nodes (N, >=2; normalised y, x in [0, 1]), edges (E, 2), full_paths +
path_offsets (normalised y, x), boundary (N,) — the format of biological_mixture_20261015/combined-k8/<split>/spline
(coordinate_system source_png_normalized_yxz). --prefix selects one source of a mixed folder (e.g. plants_, leaves_).

usage: render_graph_sources_20261116.py --input <dir with train/ val/ .../spline> --prefix plants_ --name plants
                                        --output <root> [--limit N] [--workers K]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from data.spline_targets import fit_spline, resample  # noqa: E402

SIZE = 64
# Renderer constants: set once before the pilot runs, identical for every source (user decision, 16 Nov 2026).
R_MIN, R_MAX = 0.8, 2.5   # edge radius range, voxels
SOFT = 0.35               # anti-aliasing width of the brush edge, voxels
STEP = 0.25               # densification step of the edge paths, voxels
SLAB = 5                  # slab thickness, voxels (MICCAI)
CLEARANCE = 10.0          # max |height| of the bending field, voxels (data/source_augmentation.py)
VOXEL_MM = 0.6            # virtual voxel size, mm: one constant for all sources (sets the 2 mm matching scale)
CONTROLS, SAMPLES = 8, 64  # K8 cache controls and 64-point curves / guides, as the target caches
CONSTANTS = dict(R_MIN=R_MIN, R_MAX=R_MAX, SOFT=SOFT, STEP=STEP, SLAB=SLAB, CLEARANCE=CLEARANCE, VOXEL_MM=VOXEL_MM,
                 CONTROLS=CONTROLS, SAMPLES=SAMPLES, SIZE=SIZE)


def sample_rng(seed, name, sample_id):
    digest = hashlib.sha256(f'{seed}:{name}:{sample_id}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'little'))


def densify(path_vox):
    """Polyline (k, 2) in voxels -> points at most STEP apart."""
    out = [path_vox[:1]]
    for a, b in zip(path_vox[:-1], path_vox[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.concatenate(out)


def draw_2d(paths_vox, radii):
    """Anti-aliased disk brush along every edge path; max over edges. Returns (64, 64) in [0, 1]."""
    points = np.concatenate([densify(p) for p in paths_vox])
    point_r = np.concatenate([np.full(len(densify(p)), r) for p, r in zip(paths_vox, radii)])
    grid = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing='ij'), -1).reshape(-1, 2).astype(float)
    image = np.zeros(SIZE * SIZE)
    tree = cKDTree(points)
    reach = R_MAX + 4 * SOFT
    for i, near in enumerate(tree.query_ball_point(grid, reach)):
        if near:
            d = np.linalg.norm(points[near] - grid[i], axis=1)
            image[i] = (1 / (1 + np.exp(-(point_r[near] - d) / SOFT))).max()
    return image.reshape(SIZE, SIZE)


def height_field(nodes_yx_vox, rng):
    """Bending field of data/source_augmentation.py (same constants), on the 64 x 64 grid, scaled to CLEARANCE."""
    if len(nodes_yx_vox) == 0:
        return np.zeros((SIZE, SIZE))
    shifts = rng.normal(0, 5, len(nodes_yx_vox))
    shifts -= shifts.mean()
    kernel = np.exp(-cdist(nodes_yx_vox, nodes_yx_vox, 'sqeuclidean') / 200.)
    weights = np.linalg.solve(kernel + .05 * np.eye(len(nodes_yx_vox)), shifts)
    grid = np.stack(np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing='ij'), -1)
    height = (np.exp(-cdist(grid.reshape(-1, 2), nodes_yx_vox, 'sqeuclidean') / 200.) @ weights).reshape(SIZE, SIZE)
    slope = np.sqrt(sum(g * g for g in np.gradient(height))).max()
    return height * min(1., CLEARANCE / max(abs(height).max(), 1e-8), 1. / max(slope, 1e-8))


def bilinear(field, yx):
    """Bilinear interpolation of a (64, 64) field at (k, 2) voxel positions (clamped to the grid)."""
    y = np.clip(yx[:, 0], 0, SIZE - 1)
    x = np.clip(yx[:, 1], 0, SIZE - 1)
    y0, x0 = np.minimum(np.floor(y).astype(int), SIZE - 2), np.minimum(np.floor(x).astype(int), SIZE - 2)
    fy, fx = y - y0, x - x0
    return ((1 - fy) * (1 - fx) * field[y0, x0] + fy * (1 - fx) * field[y0 + 1, x0]
            + (1 - fy) * fx * field[y0, x0 + 1] + fy * fx * field[y0 + 1, x0 + 1])


def texture(volume, rng):
    """textured_soft of data/source_augmentation.py (same constants); volume in [0, 1] -> image in [0, 1]."""
    def noise(sigma):
        x = gaussian_filter(rng.normal(size=volume.shape), sigma)
        return (x - x.mean()) / max(x.std(), 1e-8)
    slow, tex, fine = noise(8), noise(1.2), rng.normal(size=volume.shape)
    strength = rng.uniform(.75, 1.25)
    background = np.clip(rng.uniform(.18, .26) + strength * (.045 * slow + .035 * tex + .015 * fine), 0, 1)
    foreground = np.clip(rng.uniform(.62, .82) + strength * (.04 * slow + .025 * tex + .015 * fine), 0, 1)
    alpha = gaussian_filter(np.clip(volume, 0, 1), rng.uniform(.5, .8))
    return ((1 - alpha) * background + alpha * foreground).astype('float32')


def render(source, rng):
    """source: dict(nodes (N, 2) normalised yx, edges (E, 2), paths: list of (k, 2) normalised yx, boundary (N,))."""
    nodes = np.asarray(source['nodes'], float)[:, :2] * SIZE
    edges = np.asarray(source['edges'], int).reshape(-1, 2)
    paths = [np.asarray(p, float)[:, :2] * SIZE for p in source['paths']]
    radii = rng.uniform(R_MIN, R_MAX, len(edges))
    image2d = draw_2d(paths, radii)
    height = height_field(nodes, rng)
    z0 = rng.uniform(CLEARANCE + SLAB / 2, SIZE - 1 - CLEARANCE - SLAB / 2)
    depth = np.arange(SIZE)[None, None, :] - z0 - height[:, :, None]
    slab = np.clip(SLAB / 2 + .5 - np.abs(depth), 0, 1)            # 1 inside the slab, linear 1-voxel edge
    volume = image2d[:, :, None] * slab
    segmentation = (volume >= .5).astype('uint8')
    image = texture(volume, rng)

    def lift(yx):
        return np.column_stack([yx, z0 + bilinear(height, yx)]) / SIZE
    nodes3 = lift(nodes)
    paths3 = [lift(p) for p in paths]
    for k, (i, j) in enumerate(edges):                            # pin path ends to the exact node positions
        paths3[k][0], paths3[k][-1] = nodes3[i], nodes3[j]
    metric = np.eye(3) * SIZE * VOXEL_MM
    guides, controls, curves = [], [], []
    for p in paths3:
        mm = p @ metric.T
        fitted, curve = fit_spline(mm, CONTROLS, SAMPLES)
        inv = np.linalg.inv(metric)
        controls.append(fitted @ inv.T); curves.append(curve @ inv.T); guides.append(resample(mm, SAMPLES) @ inv.T)
    offsets = np.r_[0, np.cumsum([len(p) for p in paths3])]
    cache = dict(nodes=nodes3.astype('float32'), edges=edges.astype('int64'),
                 controls=np.asarray(controls, 'float32').reshape(len(edges), CONTROLS, 3),
                 curves=np.asarray(curves, 'float32').reshape(len(edges), SAMPLES, 3),
                 guides=np.asarray(guides, 'float32').reshape(len(edges), SAMPLES, 3),
                 metric=metric.astype('float32'),
                 full_paths=(np.concatenate(paths3) if paths3 else np.zeros((0, 3))).astype('float32'),
                 path_offsets=offsets.astype('int64'), boundary=np.asarray(source['boundary'], bool),
                 family=np.array('bspline'))
    stats = dict(nodes=len(nodes3), edges=len(edges), z0=float(z0), max_height=float(abs(height).max()),
                 foreground_voxels=int(segmentation.sum()), mean_radius=float(radii.mean()) if len(radii) else 0.)
    return image, segmentation, cache, stats


def read_source(path):
    with np.load(path) as z:
        off = z['path_offsets']
        paths = [z['full_paths'][off[i]:off[i + 1]] for i in range(len(off) - 1)]
        return dict(nodes=z['nodes'], edges=z['edges'], paths=paths,
                    boundary=z['boundary'] if 'boundary' in z.files else np.zeros(len(z['nodes']), bool))


def write_vtp(path, nodes, edges):
    from simplify_graph_caches_20261110 import write_vtp as w
    w(path, nodes, edges)


def job(args):
    src, out_leaf, name, seed, sample_id = args
    import nibabel as nib
    try:
        source = read_source(src)
        if len(source['edges']) == 0:
            return dict(sample_id=sample_id, skipped='no edges')
        image, seg, cache, stats = render(source, sample_rng(seed, name, sample_id))
        affine = np.eye(4)
        nib.save(nib.Nifti1Image(image, affine), str(out_leaf / 'raw' / f'{sample_id}_data.nii.gz'))
        nib.save(nib.Nifti1Image(seg, affine), str(out_leaf / 'seg' / f'{sample_id}_seg.nii.gz'))
        np.savez_compressed(out_leaf / 'spline' / f'{sample_id}.npz', **cache)
        write_vtp(out_leaf / 'vtp' / f'{sample_id}_graph.vtp', cache['nodes'], cache['edges'])
        return dict(sample_id=sample_id, **stats)
    except Exception as error:  # recorded, never silent
        return dict(sample_id=sample_id, error=repr(error))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True, help='Folder with <split>/spline/*.npz source graphs')
    p.add_argument('--prefix', default='', help='Only files whose name starts with this (e.g. plants_, leaves_)')
    p.add_argument('--name', required=True, help='Source name (seeds the random draws; recorded)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--splits', nargs='+', default=['train', 'val'])
    p.add_argument('--limit', type=int, default=0, help='At most N patches per split (0 = all)')
    p.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = p.parse_args()
    start = time.time()
    summary = dict(script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), input=str(a.input),
                   prefix=a.prefix, name=a.name, seed=a.seed, constants=CONSTANTS, splits={})
    for split in a.splits:
        files = sorted(f for f in (a.input / split / 'spline').glob(f'{a.prefix}*.npz'))
        if a.limit:
            files = files[:a.limit]
        leaf = a.output / split
        for folder in ('raw', 'seg', 'spline', 'vtp'):
            (leaf / folder).mkdir(parents=True, exist_ok=True)
        # Output ids carry the split: the source folders number train and val separately (combined-k8 has 232 plant ids
        # in both, different files), and the loader indexes both splits of a root by id.
        tasks = [(f, leaf, a.name, a.seed, f'{split}_{f.stem}') for f in files]
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(job, tasks, chunksize=16))
        with (a.output / f'render_{split}.jsonl').open('w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        ok = [r for r in rows if 'error' not in r and 'skipped' not in r]
        summary['splits'][split] = dict(inputs=len(files), written=len(ok),
                                        skipped=sum('skipped' in r for r in rows),
                                        errors=sum('error' in r for r in rows),
                                        mean_nodes=float(np.mean([r['nodes'] for r in ok])) if ok else 0.,
                                        mean_edges=float(np.mean([r['edges'] for r in ok])) if ok else 0.,
                                        mean_foreground_voxels=float(np.mean([r['foreground_voxels'] for r in ok])) if ok else 0.)
        print(split, json.dumps(summary['splits'][split]), flush=True)
    summary['seconds'] = time.time() - start
    (a.output / 'generation_config.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
