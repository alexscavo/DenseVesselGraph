#!/usr/bin/env python3
"""HALVS leaves as a 2D pretraining source, and the 3D renderer input of the leaves source (17 Nov 2026).

Why. The pretraining comparison (2D twin and 3D E4-pilot) needs the leaves arm. The earlier leaf build (Oct 2026,
graph-extraction/halvs-leaf-veins: own pruning / merging / RDP, 640 -> 128 crops) lost its graphs and validation split
to the SCRATCH purge, and it does not follow the current graph construction. Rebuilt here from the original HALVS
annotations with the construction of every other 2D set (RETA, REAVER, AV-WIDE):
  whole leaf mask -> 8-connected skeleton -> dense graph -> degree-2 contraction (native2d.targets.from_mask; no spur
  removal) -> coordinates scaled by 1/5 with the image (skeleton traced at full resolution, so thin veins are not lost
  to a premature downscale; 1/5 = the settled leaf scale, 640 px of leaf per 128 px crop) -> 128 px crops, per-crop
  clipping with boundary nodes and crop re-contraction (avwide_crop) -> encoding + uniform-K8 refit (avwide_encode).
The 2-unit GT simplification follows in scripts/native2d_graph_caches_20261116.py, as for every 2D set.

Veins: 1st + 2nd order (pure red + pure green of the HALVS masks), the settled leaf configuration; 3rd-order veins
(blue) are not traced. Split: the HALVS release split (annotation/train 144 leaves -> train, annotation/val 6 ->
validation); no test. Leaf identity = image id.
Crops: a source is not evaluated, and 144 leaves at 1/5 scale give only ~2k non-overlapping tiles, so the crop grid uses
the largest stride in (64, 48, 40, 32, 24, 16) px that gives >= 25,000 non-empty training crops (about the 2D plant and
road source sizes; the stride is recorded). Empty crops are dropped (sources have none).
3D: a seeded 12,500 training / 240 validation subset of the non-empty crops is exported in the renderer input format
(scripts/render_inputs_20261117.to_render_input), as for the 3D plant and road sources.

Outputs (originals untouched): experiments/native2d_leaves_20261117/leaves/{targets.zip, manifest.json, audit.json,
overlay-*.jpg}; tiles in /lustre/fsn1/.../datasets/native2d_leaves_20261117/leaves/tiles; renderer input in
/lustre/fsn1/.../datasets/render_inputs_20261117/leaves/{train,val}/spline.
usage (CPU job): RUN_SCRIPT=scripts/prepare_native2d_leaves_20261117.py sbatch ... simplify_caches_cpu.slurm [--limit-images N]
"""
import argparse
import dataclasses
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from native2d.targets import from_mask  # noqa: E402
from scripts.prepare_native2d_recontracted_20261105 import avwide_crop, avwide_encode, npz_bytes  # noqa: E402
from render_inputs_20261117 import N_TRAIN, N_VAL, pick, write_split  # noqa: E402

DATA = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
HALVS = DATA / 'HALVS_DATASET/annotation'
OUT = ROOT / 'experiments/native2d_leaves_20261117'
TILES = DATA / 'native2d_leaves_20261117'
RENDER = DATA / 'render_inputs_20261117'
SCALE, STRIDES, TARGET = 5, (64, 48, 40, 32, 24, 16), 25000


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def positions(h, w, stride):
    ys = sorted({*range(0, h - 127, stride), h - 128})
    xs = sorted({*range(0, w - 127, stride), w - 128})
    return [(x, y) for y in ys for x in xs]


def leaf(split, name):
    mask_rgb = np.asarray(Image.open(HALVS / split / 'mask' / name).convert('RGB'))
    r, g, b = (mask_rgb[..., i] > 127 for i in range(3))
    veins = (r & ~g & ~b) | (g & ~r & ~b)
    graph = from_mask(veins, provenance=dict(dataset='HALVS', source=str(HALVS / split / 'mask' / name), veins='red+green',
                                             source_sha256=hashlib.sha256((HALVS / split / 'mask' / name).read_bytes()).hexdigest()))
    graph = dataclasses.replace(graph, nodes=graph.nodes / SCALE, paths=[p / SCALE for p in graph.paths],
                                provenance=dict(graph.provenance, scale=f'1/{SCALE} after tracing'))
    image = Image.open(HALVS / split / 'img' / name).convert('RGB')
    w, h = image.size
    image = np.asarray(image.resize((round(w / SCALE), round(h / SCALE)), Image.BOX))
    bounds = np.array([[p.min(0), p.max(0)] for p in graph.paths]).reshape(-1, 2, 2)
    return graph, bounds, image, dict(mask_fraction=float(veins.mean()), full_shape=[h, w], shape=list(image.shape[:2]),
                                      contracted_nodes=len(graph.nodes), contracted_edges=len(graph.edges))


def nonempty(bounds, x, y):
    return bool(np.any(np.all(bounds[:, 1] >= [x, y], axis=1) & np.all(bounds[:, 0] <= [x + 127, y + 127], axis=1)))


def overlay(path, image, graph, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 10))
    ax.imshow(image)
    for p in graph.paths:
        ax.plot(*p.T, color='cyan', lw=.5)
    ax.scatter(*graph.nodes.T, s=2, c='magenta')
    ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def crop_leaf(args):
    """All non-empty crops of one leaf -> (manifest rows, audit, [(sample id, encoded target)], {sample id: crop graph})."""
    tag, name, graph, bounds, image, audit, stride, tiles = args
    leaf_id = name[:-4]
    audit = dict(audit, leaf=leaf_id, split=tag, crops=0, empty=0)
    rows, packed, patches = [], [], {}
    for x, y in positions(*image.shape[:2], stride):
        row = dict(crop_start_xy=[x, y])
        patch = avwide_crop((graph, bounds), row, True)
        if len(patch.edges) == 0:
            audit['empty'] += 1
            continue
        assert np.isfinite(patch.nodes).all() and ((patch.nodes >= -1e-7) & (patch.nodes <= 127 + 1e-7)).all()
        target = avwide_encode(patch, row)
        sid = f'leaves_{leaf_id}_x{x}_y{y}'
        packed.append((sid, npz_bytes(target)))
        Image.fromarray(image[y:y + 128, x:x + 128]).save(Path(tiles) / f'{sid}.png')
        rows.append(dict(sample_id=sid, subject_id=f'leaves_{leaf_id}', split=tag, image=str(Path(tiles) / f'{sid}.png'),
                         target=f'{sid}.npz', target_archive='targets.zip', crop_start_xy=[x, y], units='pixel',
                         nodes=int(len(target['nodes'])), edges=int(len(target['edges'])),
                         inserted_nodes=int(target['inserted'].sum()) if 'inserted' in target else 0))
        patches[sid] = patch
        audit['crops'] += 1
    return rows, audit, packed, patches


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit-images', type=int, default=0, help='smoke: first N leaves per split, under smoke/')
    a = p.parse_args()
    out, tiles, render = (OUT / 'smoke', TILES / 'smoke', RENDER / 'smoke') if a.limit_images else (OUT, TILES, RENDER)
    out, tiles, render = out / 'leaves', tiles / 'leaves' / 'tiles', render / 'leaves'
    if (out / 'manifest.json').exists():
        raise SystemExit(f'{out}/manifest.json exists: refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    tiles.mkdir(parents=True, exist_ok=True)
    started = time.time()
    leaves = {}
    for split, tag in (('train', 'train'), ('val', 'validation')):
        names = sorted(f.name for f in (HALVS / split / 'mask').glob('*.png'))
        names = names[:a.limit_images] if a.limit_images else names
        for name in names:
            leaves[(tag, name)] = leaf(split, name)
            print('traced', tag, name, json.dumps(leaves[(tag, name)][3]), flush=True)
    # stride: the largest that gives >= TARGET non-empty training crops (bounding-box test; exact count reported below)
    stride = STRIDES[-1]
    for s in STRIDES:
        n = sum(nonempty(bd, x, y) for (tag, _), (g, bd, im, _) in leaves.items() if tag == 'train'
                for x, y in positions(*im.shape[:2], s))
        print('stride', s, 'non-empty training crops (bbox test)', n, flush=True)
        if n >= (TARGET if not a.limit_images else 0):
            stride = s
            break
    # crops, one worker per leaf (serial cropping ran at ~6 crops/s: job 324060 timed out at 29k of ~43k crops)
    work = [(tag, name, graph, bounds, image, audit, stride, str(tiles)) for (tag, name), (graph, bounds, image, audit) in leaves.items()]
    rows, audits, graphs, overlays = [], [], {}, 0
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))) as pool, \
            ZipFile(out / 'targets.zip.tmp', 'w', ZIP_STORED) as packed:
        for (tag, name, graph, _, image, _, _, _), (leaf_rows, audit, packed_targets, patches) in zip(work, pool.map(crop_leaf, work)):
            for sid, data in packed_targets:
                packed.writestr(f'{sid}.npz', data)
            rows += leaf_rows
            graphs.update(patches)
            audits.append(audit)
            if overlays < 3:
                overlay(out / f'overlay-{name[:-4]}.jpg', image, graph, f'HALVS {name[:-4]} ({tag}), 1/{SCALE} scale, red+green veins')
                overlays += 1
    (out / 'targets.zip.tmp').rename(out / 'targets.zip')
    crops = {s: sum(r['split'] == s for r in rows) for s in ('train', 'validation')}
    counts = np.array([r['nodes'] for r in rows if r['split'] == 'train'])
    write(out / 'manifest.json', dict(
        dataset='leaves', units='pixel', samples=rows, no_test=True,
        split_scope='HALVS release split (annotation/train -> train, annotation/val -> validation); leaf = image id',
        geometry_provenance=f'HALVS red+green vein mask skeleton (from_mask) at full resolution, coordinates x 1/{SCALE}, '
                            f'{stride} px crop stride, crop re-contraction, uniform-K8 refit (pixel); empty crops dropped',
        target_revision='native2d_leaves_20261117 (format of native2d_recontracted_20261105)'))
    # 3D renderer input: seeded subset, same crop graphs (before the 2-unit rule)
    chosen = dict(train=pick([r['sample_id'] for r in rows if r['split'] == 'train'], N_TRAIN if not a.limit_images else 50, 'leaves3d-train'),
                  val=pick([r['sample_id'] for r in rows if r['split'] == 'validation'], N_VAL if not a.limit_images else 20, 'leaves3d-val'))
    exported = {s: write_split(render, s, ((sid, graphs[sid]) for sid in ids)) for s, ids in chosen.items()}
    write(render / 'export.json', dict(script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), source=str(out),
                                       splits={s: len(v) for s, v in exported.items()}))
    write(out / 'audit.json', dict(
        passed=True, script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), seconds=time.time() - started,
        scale=f'1/{SCALE}', stride=stride, veins='red+green', leaves=audits, crops=crops,
        render_input=dict(root=str(render), train=len(exported['train']), val=len(exported['val'])),
        training_node_quantiles=dict(zip(['min', 'p50', 'p90', 'p99', 'max'], np.quantile(counts, [0, .5, .9, .99, 1]).tolist()))))
    print('done', crops, 'stride', stride, f'{time.time() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
