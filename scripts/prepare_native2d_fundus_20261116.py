#!/usr/bin/env python3
"""Two more real 2D fundus targets for the 2D twin, built exactly like the existing 2D targets (16 Nov 2026).

Why. AV-WIDE (17 training images) and REAVER (4) are the only real 2D targets; both are too small to rank methods or to
test pretraining. Two more fundus sets are added with the SAME graph construction as the 2D and 3D targets:
  whole image -> dense centreline graph -> degree-2 contraction (native2d.targets.from_dense_graph)
  -> fixed 128 px grid (last row / column shifted to cover the image; ALL tiles kept, including empty ones; as AV-WIDE)
  -> per-crop clipping with flagged boundary nodes and crop re-contraction (crop_graph(recontract=True); 5 Nov rule)
  -> encoding + uniform-K8 refit in pixel units (avwide_encode of prepare_native2d_recontracted_20261105).
The 2-unit GT simplification is applied afterwards by scripts/native2d_graph_caches_20261116.py, as for every 2D set.

  avdrive  AV-DRIVE graphs (Estrada et al., TMI 2015; same G.V / G.A format and conversion as AV-WIDE: XY, MATLAB 1-based
           minus 1, upper triangle of the symmetric adjacency) on the DRIVE images. The DRIVE images are not
           redistributed with the graphs; they come from the PaddleSeg mirror of DRIVE (datasets/DRIVE_paddleseg_mirror_
           20261116, PNG, 565 x 584), checked against the graphs: 98-100% of graph vertices lie within 1 px of the DRIVE
           manual vessel mask in the same mirror (images 01, 21; every image is re-checked here, gate median <= 1 px).
           Images with an asymmetric adjacency or a self-loop are excluded and recorded (AV-WIDE rule, image 07).
  reta     RETA benchmark (Lyu et al.; IDRiD fundus images, 1024 x 1024 JPG, binary vessel masks). Only the 54 training
           images have masks (the 27 test masks are withheld). No graph is supplied: the graph is the 8-connected
           skeleton of the whole mask (native2d.targets.from_mask: skimage skeletonize, no spur removal, no component
           filtering, adjacent junction pixels kept and flagged), i.e. the 2D mask path already used for REAVER; the
           2-unit rule then removes sub-tolerance spurs and fragments, as for the skeleton-derived 3D sets (IXI, TopBrain).

Splits (image level, seeded, fixed before any outcome; patient identity unknown for both):
  avdrive  DRIVE training images 21-40 -> 15 train / 5 validation; DRIVE test images 01-20 -> test.
  reta     54 masked images -> 36 train / 9 validation / 9 test.
  Test images: headers only. No crop, no target, no evaluation is produced for them here (AV-WIDE test policy).

Outputs (originals untouched):
  experiments/native2d_fundus_20261116/<dataset>/{manifest.json, targets.zip, audit.json, splits.json, overlay-*.jpg}
  /lustre/fsn1/.../datasets/native2d_fundus_20261116/<dataset>/tiles/<sample_id>.png   (crop images; WORK inode quota)
usage (CPU job, module environment): RUN_SCRIPT=scripts/prepare_native2d_fundus_20261116.py sbatch ...
       cluster/jean_zay/simplify_caches_cpu.slurm avdrive reta [--limit-images N]
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.io import loadmat  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

from native2d.targets import from_dense_graph, from_mask  # noqa: E402
from scripts.prepare_native2d_recontracted_20261105 import avwide_crop, avwide_encode, npz_bytes  # noqa: E402

DATA = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
AV = DATA / 'AV Paper Online Files/AV-DRIVE'
DRIVE = DATA / 'DRIVE_paddleseg_mirror_20261116/extracted'
RETA = DATA / 'RETA_extracted_20261116/images'
OUT = ROOT / 'experiments/native2d_fundus_20261116'
TILES = DATA / 'native2d_fundus_20261116'
SEED = 20261116


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seeded_split(ids, sizes, tag):
    order = sorted(ids)
    random.Random(f'{SEED}-{tag}').shuffle(order)
    out, i = {}, 0
    for name, n in sizes:
        out[name] = sorted(order[i:i + n])
        i += n
    assert i == len(order)
    return out


def grid(h, w):
    ys = sorted({*range(0, h - 127, 128), h - 128})
    xs = sorted({*range(0, w - 127, 128), w - 128})
    return [(x, y) for y in ys for x in xs]


def mask_of(path):
    m = np.asarray(Image.open(path))
    return (m.max(-1) if m.ndim == 3 else m) > (127 if m.max() > 1 else 0)


# ---------------------------------------------------------------- sources

def avdrive_sources():
    files = {int(f.name[:2]): f for f in sorted(AV.glob('*/*_manual1.mat'))}
    assert sorted(files) == list(range(1, 41)), sorted(files)
    split = seeded_split(range(21, 41), [('train', 15), ('validation', 5)], 'avdrive')
    split['test'] = list(range(1, 21))
    out = []
    for n, f in sorted(files.items()):
        s = next(k for k, v in split.items() if n in v)
        sub = 'training' if n >= 21 else 'validation'  # mirror folder names: DRIVE test images are under 'validation'
        out.append(dict(subject=f'drive{n:02d}', split=s, graph=f, image=DRIVE / 'images' / sub / f'{n:02d}.png',
                        mask=DRIVE / 'annotations' / sub / f'{n:02d}_manual1.png'))
    return out, split


def avdrive_graph(src, audit):
    g = loadmat(src['graph'], simplify_cells=True)['G']
    nodes = np.asarray(g['V'], float) - 1
    a = sparse.csr_matrix(g['A'])
    if (a != a.T).nnz or a.diagonal().any():
        return None, 'asymmetric adjacency or diagonal self-loop (AV-WIDE exclusion rule)'
    rows, cols = sparse.triu(a, k=1).nonzero()
    edges = np.stack((rows, cols), 1)
    mask = mask_of(src['mask'])
    dt = distance_transform_edt(~mask)
    xy = np.clip(np.rint(nodes).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
    d = dt[xy[:, 1], xy[:, 0]]
    audit.update(vertex_to_manual_mask_px=dict(median=float(np.median(d)), mean=float(d.mean()), within_1px=float((d <= 1).mean())),
                 dense_nodes=len(nodes), dense_edges=len(edges))
    if np.median(d) > 1:
        return None, f'graph does not align with the DRIVE manual mask (median {np.median(d):.2f} px)'
    graph = from_dense_graph(nodes, edges, provenance=dict(dataset='AV-DRIVE', source=str(src['graph']), source_sha256=sha(src['graph']),
                                                           image=str(src['image']), conversion='G.V XY MATLAB 1-based minus 1'))
    return graph, None


def reta_sources():
    names = sorted(p.name[:-len('.jpg')] for p in (RETA / 'train/img').glob('*.jpg'))
    assert len(names) == 54, len(names)
    split = seeded_split(names, [('train', 36), ('validation', 9), ('test', 9)], 'reta')
    out = [dict(subject=f'reta_{n}', split=next(k for k, v in split.items() if n in v), image=RETA / 'train/img' / f'{n}.jpg',
                mask=RETA / 'train/vessel' / f'{n}_vessel.png') for n in names]
    return out, split


def reta_graph(src, audit):
    mask = mask_of(src['mask'])
    graph = from_mask(mask, provenance=dict(dataset='RETA', source=str(src['mask']), source_sha256=sha(src['mask']), image=str(src['image'])))
    p = graph.provenance
    audit.update(mask_fraction=float(mask.mean()), skeleton_pixels=p.get('skeleton_pixels'), junction_pixels=p.get('junction_pixels'),
                 adjacent_junction_clusters=p.get('adjacent_junction_clusters'), ambiguous_degree4plus_pixels=p.get('ambiguous_degree4plus_pixels'),
                 isolated_skeleton_pixels=p.get('isolated_skeleton_pixels'))
    return graph, None


DATASETS = dict(avdrive=(avdrive_sources, avdrive_graph), reta=(reta_sources, reta_graph))


# ---------------------------------------------------------------- main

def overlay(path, image, graph, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(image)
    for p in graph.paths:
        ax.plot(*p.T, color='cyan', lw=.5, alpha=.85)
    ax.scatter(*graph.nodes.T, s=3, c='magenta')
    ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def build(name, limit):
    sources_of, graph_of = DATASETS[name]
    out = OUT / name
    if (out / 'manifest.json').exists():
        raise SystemExit(f'{out}/manifest.json exists: refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    tiles = TILES / name / 'tiles'
    tiles.mkdir(parents=True, exist_ok=True)
    sources, split = sources_of()
    write(out / 'splits.json', dict(images=split, seed=SEED, policy='image level, seeded, fixed before outcomes; test: headers only'))
    started = time.time()
    rows, audits, overlays = [], [], 0
    dev = [s for s in sources if s['split'] != 'test']
    if limit:
        dev = dev[:limit]
    with ZipFile(out / 'targets.zip.tmp', 'w', ZIP_STORED) as packed:
        for src in dev:
            audit = dict(subject=src['subject'], split=src['split'], image=str(src['image']), image_sha256=sha(src['image']))
            graph, excluded = graph_of(src, audit)
            if excluded:
                audits.append(dict(audit, excluded=excluded))
                print('EXCLUDED', src['subject'], excluded, flush=True)
                continue
            image = np.asarray(Image.open(src['image']).convert('RGB'))
            h, w = image.shape[:2]
            bounds = np.array([[p.min(0), p.max(0)] for p in graph.paths]).reshape(-1, 2, 2)
            lengths = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in graph.paths])
            degree = np.bincount(graph.edges.ravel(), minlength=len(graph.nodes))
            audit.update(image_shape=[h, w], contracted_nodes=len(graph.nodes), contracted_edges=len(graph.edges),
                         edges_shorter_than_2px=int((lengths < 2).sum()), terminal_edges_shorter_than_5px=int(
                             sum(l < 5 and min(degree[a], degree[b]) == 1 for l, (a, b) in zip(lengths, graph.edges))),
                         degree4plus=int((degree >= 4).sum()), tiles=0, tile_nodes=[])
            for x, y in grid(h, w):
                sid = f'{name}_{src["subject"].split("_")[-1]}_x{x}_y{y}'
                row = dict(crop_start_xy=[x, y])
                patch = avwide_crop((graph, bounds), row, True)
                assert np.isfinite(patch.nodes).all() and ((patch.nodes >= -1e-7) & (patch.nodes <= 127 + 1e-7)).all()
                target = avwide_encode(patch, row)
                entry = f'{sid}.npz'
                packed.writestr(entry, npz_bytes(target))
                tile = tiles / f'{sid}.png'
                Image.fromarray(image[y:y + 128, x:x + 128]).save(tile)
                rows.append(dict(sample_id=sid, subject_id=src['subject'], split=src['split'], image=str(tile), target=entry,
                                 target_archive='targets.zip', crop_start_xy=[x, y], units='pixel', nodes=int(len(target['nodes'])),
                                 edges=int(len(target['edges'])), inserted_nodes=int(target['inserted'].sum()) if 'inserted' in target else 0))
                audit['tiles'] += 1
                audit['tile_nodes'].append(int(len(target['nodes'])))
            audits.append(audit)
            if overlays < 3:
                overlay(out / f'overlay-{src["subject"]}.jpg', image, graph, f'{name} {src["subject"]} ({src["split"]})')
                overlays += 1
            print(json.dumps({k: v for k, v in audit.items() if k != 'tile_nodes'}), flush=True)
    (out / 'targets.zip.tmp').rename(out / 'targets.zip')
    counts = np.array([r['nodes'] for r in rows if r['split'] == 'train'])
    write(out / 'manifest.json', dict(
        dataset=name, units='pixel', samples=rows, no_test=True,
        split_scope='image level, seeded (splits.json); patient identity unknown; test images not cropped',
        geometry_provenance=('AV-DRIVE supplied dense graph' if name == 'avdrive' else 'RETA mask skeleton (from_mask)')
        + ' -> degree-2 contraction -> 128 grid crops, crop re-contraction, uniform-K8 refit (pixel)',
        target_revision='native2d_fundus_20261116 (format of native2d_recontracted_20261105)'))
    write(out / 'audit.json', dict(
        passed=not any('excluded' in a for a in audits) or name == 'avdrive', script=Path(__file__).name,
        created=time.strftime('%Y-%m-%d %H:%M'), seconds=time.time() - started, images=audits,
        crops={s: sum(r['split'] == s for r in rows) for s in ('train', 'validation')},
        empty_crops=sum(r['nodes'] == 0 for r in rows),
        training_node_quantiles=dict(zip(['min', 'p50', 'p90', 'p99', 'max'], np.quantile(counts, [0, .5, .9, .99, 1]).tolist())) if len(counts) else None))
    print(name, 'done', len(rows), 'crops', f'{time.time() - started:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('datasets', nargs='+', choices=sorted(DATASETS))
    p.add_argument('--limit-images', type=int, default=0, help='smoke: first N development images, under <out>/smoke')
    a = p.parse_args()
    global OUT, TILES
    if a.limit_images:
        OUT, TILES = OUT / 'smoke', TILES / 'smoke'
    for name in a.datasets:
        build(name, a.limit_images)


if __name__ == '__main__':
    main()
