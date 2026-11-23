#!/usr/bin/env python3
"""2D road crops (20 US Cities) as a pretraining source for the 2D twin, in the 5 Nov re-contracted target format (16 Nov 2026).

Why. The 2D pretraining test (cluster/jean_zay/submit_dense_graph_2d_20261116.sh 'pre') compares sources for the scarce
real 2D targets (AV-WIDE, REAVER): OCTA-Synth (synthetic vessels), 2D plants, and roads, the standard RelationFormer /
Berger et al. (WACV 2025) source. Roads were never prepared for the native 2D pipeline.

How. The road patches of datasets/20cities/patches_2d (128 x 128 satellite RGB + per-patch VTP graph, region-level
train / val / test split of splits.csv) are encoded exactly like the 2D plants (prepare_native2d_long.plants, then
prepare_native2d_recontracted_20261105.plant_graph / plant_crop with recontract=True):
  per-patch graph -> unique undirected edges -> from_dense_graph (degree-2 contraction) -> crop_graph(recontract=True)
  -> encode (copy of prepare_native2d_long.encode: uniform-64 K8 fit, pixel units).
The graph is read from the per-patch *_gt_graph.pickle (adjacency dict, pixel coordinates; same graph as the VTP) because
pyvista is no longer importable: the fsn1 venv is being purged by SCRATCH (pyvista/_plot.py gone, job 303045).
Coordinate order (XY or YX) is decided on the first 200 non-empty training patches against the road mask (*_gt.png):
the mean distance from nodes to the mask must be < 2 px for the chosen order (as the plant QC), else the run stops.
Subset (pretraining needs ~60k updates x batch 8, not 99k crops): whole regions drawn with seed 20261116 until
>= 25,000 training / 6,000 validation crops, i.e. about the 2D plant source size. Region-disjoint by construction; the
test regions are not read. Crops with a zero-length branch / self-loop are quarantined (recorded); > 5% stops the run.

Outputs (originals untouched): experiments/native2d_roads_20261116/roads/{targets.zip, manifest.json, audit.json,
quarantine.json}, in the manifest format of experiments/native2d_recontracted_20261105/<dataset>/ (read by
scripts/native2d_graph_caches_20261116.py --datasets roads).

usage (CPU job): RUN_SCRIPT=scripts/prepare_native2d_roads_20261116.py sbatch ... \
       cluster/jean_zay/simplify_caches_cpu.slurm [--limit N]
"""
import argparse
import hashlib
import io
import json
import pickle
import random
import re
import sys
import time
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

from native2d.targets import crop_graph, from_dense_graph, save_target  # noqa: E402

DATA = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/20cities')
PATCHES = DATA / 'patches_2d'
OUT = ROOT / 'experiments/native2d_roads_20261116'
SEED, TARGET = 20261116, dict(train=25000, val=6000)


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def region(stem):
    return re.sub(r'_\d+$', '', stem)


def encode(graph):
    """Copy of scripts/prepare_native2d_long.encode (that module imports pyvista at load time)."""
    assert np.isfinite(graph.nodes).all() and ((graph.nodes >= -1e-7) & (graph.nodes <= 127 + 1e-7)).all()
    stream = io.BytesIO()
    save_target(stream, graph, [128, 128])
    data = stream.getvalue()
    with np.load(io.BytesIO(data)) as z:
        assert np.isfinite(z['controls']).all()
        if len(z['controls']):
            assert np.abs(z['controls'] @ z['metric'].T).max() < 1024
            np.testing.assert_allclose(z['controls'][:, [0, -1]], z['nodes'][z['edges']], atol=1e-7)
    return data


def read_graph(stem, split):
    """Adjacency pickle {node: [neighbours]} (pixel coordinates) -> points (N, 2) in stored order, unique undirected edges."""
    with open(PATCHES / split / 'vtp' / f'{stem}_gt_graph.pickle', 'rb') as fh:
        adjacency = pickle.load(fh)
    keys = sorted({tuple(map(float, k)) for k in adjacency} | {tuple(map(float, n)) for v in adjacency.values() for n in v})
    index = {k: i for i, k in enumerate(keys)}
    raw = [(index[tuple(map(float, a))], index[tuple(map(float, b))]) for a, v in adjacency.items() for b in v]
    points = np.asarray(keys, float).reshape(-1, 2)
    assert np.isfinite(points).all()
    edges = np.unique(np.sort(np.asarray(raw, int).reshape(-1, 2), axis=1), axis=0)
    loops = int((edges[:, 0] == edges[:, 1]).sum()) if len(edges) else 0
    return points, edges, loops


def mask_distance(stem, split, nodes_xy):
    mask = np.asarray(Image.open(PATCHES / split / 'raw' / f'{stem}_gt.png'))
    mask = mask.max(-1) if mask.ndim == 3 else mask
    dt = distance_transform_edt(mask == 0)
    xy = np.clip(np.rint(nodes_xy).astype(int), 0, 127)
    return float(dt[xy[:, 1], xy[:, 0]].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=0, help='smoke: first N chosen patches per split, under <out>/smoke')
    a = p.parse_args()
    out = (OUT / 'smoke' if a.limit else OUT) / 'roads'
    if (out / 'manifest.json').exists():
        raise SystemExit(f'{out}/manifest.json exists: refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    stems = {s: sorted(f.name[:-len('_sat.png')] for f in (PATCHES / s / 'raw').glob('*_sat.png')) for s in ('train', 'val')}
    regions = {s: sorted({region(x) for x in v}) for s, v in stems.items()}
    assert not set(regions['train']) & set(regions['val'])
    chosen = {}
    for s in ('train', 'val'):
        order = regions[s][:]
        random.Random(f'{SEED}-{s}').shuffle(order)
        per = {r: [x for x in stems[s] if region(x) == r] for r in order}
        pick, n = [], 0
        for r in order:
            if n >= TARGET[s]:
                break
            pick.append(r)
            n += len(per[r])
        chosen[s] = dict(regions=sorted(pick), stems=[x for r in sorted(pick) for x in per[r]])
        if a.limit:
            chosen[s]['stems'] = chosen[s]['stems'][:a.limit]

    # coordinate order: normalised points * 128, XY vs YX against the road mask
    probe, scale = [], None
    for stem in chosen['train']['stems']:
        pts, _, _ = read_graph(stem, 'train')
        if len(pts):
            scale = scale or (128. if pts.max() <= 1 + 1e-6 else 1.)
            probe.append((mask_distance(stem, 'train', pts * scale), mask_distance(stem, 'train', pts[:, ::-1] * scale)))
        if len(probe) >= 200:
            break
    xy_d, yx_d = (float(np.median(v)) for v in zip(*probe))
    swap = yx_d < xy_d
    best = min(xy_d, yx_d)
    alignment = dict(probe_patches=len(probe), scale=scale, median_distance_xy=xy_d, median_distance_swapped=yx_d,
                     order='YX (swapped)' if swap else 'XY')
    print('alignment', json.dumps(alignment), flush=True)
    if best >= 2:
        write(out / 'readiness.json', dict(passed=False, reason='road graph does not align with the road mask', **alignment))
        raise SystemExit('alignment check failed')

    rows, rejected, duplicates, size_bad = [], [], 0, []
    with ZipFile(out / 'targets.zip.tmp', 'w', ZIP_STORED) as packed:
        for split, tag in (('train', 'train'), ('val', 'validation')):
            for stem in chosen[split]['stems']:
                image = PATCHES / split / 'raw' / f'{stem}_sat.png'
                with Image.open(image) as im:
                    if im.size != (128, 128):
                        size_bad.append(stem)
                        continue
                pts, edges, loops = read_graph(stem, split)
                duplicates += bool(loops)
                nodes = (pts[:, ::-1] if swap else pts) * scale
                if len(edges) and (edges[:, 0] == edges[:, 1]).any():
                    rejected.append(dict(sample=stem, split=split, reason='zero-length self-loop segment'))
                    continue
                try:
                    graph = from_dense_graph(nodes, edges, provenance=dict(source=str(PATCHES / split / 'vtp' / f'{stem}_gt_graph.pickle'),
                                                                           coordinate_order=alignment['order'], annotation='20 US Cities road graph'))
                    graph = crop_graph(graph, [0, 0], [128, 128], recontract=True)
                    data = encode(graph)
                except (ValueError, AssertionError) as error:
                    rejected.append(dict(sample=stem, split=split, reason=repr(error)))
                    continue
                entry = f'{split}_{stem}.npz'
                packed.writestr(entry, data)
                with np.load(io.BytesIO(data)) as z:
                    nn, ne, ins = len(z['nodes']), len(z['edges']), int(z['inserted'].sum()) if 'inserted' in z.files else 0
                rows.append(dict(sample_id=f'roads_{stem}', subject_id=f'roads_{region(stem)}', split=tag, image=str(image),
                                 target=entry, target_archive='targets.zip', nodes=nn, edges=ne, units='pixel',
                                 source_graph=str(PATCHES / split / 'vtp' / f'{stem}_gt_graph.pickle'), inserted_nodes=ins))
                if len(rows) % 2000 == 0:
                    print('ROADS', len(rows), f'{time.time() - started:.0f}s', flush=True)
    inspected = sum(len(c['stems']) for c in chosen.values())
    fraction = len(rejected) / max(inspected, 1)
    write(out / 'quarantine.json', dict(inspected=inspected, rejected=rejected, wrong_size=size_bad, fraction=fraction,
                                        rule='exclude zero-length branch / self-loop crops; stop if > 5 percent'))
    if fraction > .05 or size_bad:
        write(out / 'readiness.json', dict(passed=False, reason='quarantine above 5 percent or crops not 128 x 128', fraction=fraction))
        raise SystemExit('quarantine gate failed')
    (out / 'targets.zip.tmp').rename(out / 'targets.zip')
    counts = np.array([r['nodes'] for r in rows if r['split'] == 'train'])
    write(out / 'manifest.json', dict(
        dataset='roads', units='pixel', samples=rows, no_test=True,
        split_scope='20 US Cities region-level split (splits.csv); seeded whole-region subset; test regions not read',
        geometry_provenance='contracted supplied VTP road segments, crop re-contraction (recontract=True), uniform64 K8 fit',
        target_revision='native2d_roads_20261116 (format of native2d_recontracted_20261105)'))
    write(out / 'audit.json', dict(
        passed=True, script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), seconds=time.time() - started,
        regions={s: c['regions'] for s, c in chosen.items()}, crops={s: sum(r['split'] == t for r in rows) for s, t in (('train', 'train'), ('val', 'validation'))},
        empty_crops=sum(r['nodes'] == 0 for r in rows), alignment=alignment, crops_with_self_loop_records=duplicates,
        quarantined=len(rejected), training_node_quantiles=dict(zip(['min', 'p50', 'p90', 'p99', 'max'], np.quantile(counts, [0, .5, .9, .99, 1]).tolist())),
        splits_csv_sha256=hashlib.sha256((DATA / 'splits.csv').read_bytes()).hexdigest()))
    print('done', len(rows), 'rows', len(rejected), 'quarantined', f'{time.time() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
