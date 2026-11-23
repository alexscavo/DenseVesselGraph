#!/usr/bin/env python3
"""2D graph caches in the 3D cache format, original and simplified at the matching tolerance (16 Nov 2026).

Why. The 2D twin of the dense model (scripts/dense_graph_2d_20261116.py, dense_graph_traced_2d_20261116.py) must see the
same ground truth as the 3D model: crops contracted per crop (the 5 Nov re-contracted targets,
experiments/native2d_recontracted_20261105, built by scripts/prepare_native2d_recontracted_20261105.py) and then the GT
simplification of scripts/simplify_graph_caches_20261110.py at the matching tolerance. In 3D that tolerance is 2 mm; in
2D the evaluation tolerance is 2 native units (pixels for AV-WIDE and OCTA-Synth, micron for REAVER), so the 2D rule
is the same rule at 2 native units.

How. Every crop is written as a 3D-format cache with a zero third coordinate:
  - coordinates in array-index order (row y, column x) like the 3D caches (voxel index order), normalised by the crop
    size 128 (the 2D targets store normalised XY; pixel = 128 * value, pixel centres at integers);
  - metric (3x3) = the 2D metric in (y, x) order, plus 1 on the third axis (which is always 0);
  - keys nodes, edges, metric, full_paths, path_offsets, guides (64 arc-length points per edge), boundary, inserted.
The simplified version runs simplify_graph_caches_20261110.simplify_cache UNCHANGED on that embedding (same code, same
contraction, same K8 fit), so the 2D rule cannot drift from the 3D one. The third coordinate is checked to stay 0.
The model and the loader drop it; evaluation (dense_graph_20261030.evaluate) reads the caches as they are.

Outputs (originals untouched):
  <root>/<dataset>/<version>/<sample_id>.npz        version = orig | simp2
  <root>/<dataset>/<version>/manifest.json          per-crop statistics, rejected crops
  experiments/native2d_graphs_20261116/plan2d.json  entries '<dataset>' and '<dataset>-simp2' with the 3D entry fields
     (root, train_ids, val_ids, monitor_train: 256 seeded training crops, monitor_val: 128 seeded validation crops,
     images: sample_id -> PNG, units)
Splits are those of the prepared 2D data (subject-disjoint train / validation); there is no test split in 2D.

usage: native2d_graph_caches_20261116.py --datasets avwide reaver octasynth [--limit N] [--workers K]
"""
import argparse
import io
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from data.spline_targets import resample  # noqa: E402
from simplify_graph_caches_20261110 import simplify_cache  # noqa: E402

SOURCE = ROOT / 'experiments/native2d_recontracted_20261105'
SOURCES = dict(roads=ROOT / 'experiments/native2d_roads_20261116', avdrive=ROOT / 'experiments/native2d_fundus_20261116',
               reta=ROOT / 'experiments/native2d_fundus_20261116', leaves=ROOT / 'experiments/native2d_leaves_20261117')  # other sources (16 Nov): scripts/prepare_native2d_roads_20261116.py
OUT = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/native2d_graphs_20261116')
PLAN2D = ROOT / 'experiments/native2d_graphs_20261116/plan2d.json'
SIZE, TOLERANCE, SEED = 128, 2.0, 20261116


def load_target(dataset, row):
    folder = SOURCES.get(dataset, SOURCE) / dataset
    if row.get('target_archive'):
        with ZipFile(folder / row['target_archive']) as archive, np.load(io.BytesIO(archive.read(row['target']))) as z:
            return {k: z[k].copy() for k in z.files}
    with np.load(folder / row['target']) as z:
        return {k: z[k].copy() for k in z.files}


def embed(t):
    """2D target (normalised XY) -> 3D-format cache dict in (y, x, 0) order."""
    assert tuple(np.asarray(t['shape_hw']).tolist()) == (SIZE, SIZE)
    lift = lambda p: np.concatenate([np.asarray(p, np.float64).reshape(-1, 2)[:, ::-1], np.zeros((len(p), 1))], 1)
    m2 = np.asarray(t['metric'], np.float64)[::-1, ::-1]  # (y, x) order
    metric = np.eye(3)
    metric[:2, :2] = m2
    nodes, paths, off = lift(t['nodes']), lift(t['full_paths']), np.asarray(t['path_offsets'])
    edges = np.asarray(t['edges'], np.int64).reshape(-1, 2)
    guides = []
    for k, (a, b) in enumerate(edges):
        p = paths[off[k]:off[k + 1]]
        if np.linalg.norm(p[0] - nodes[a]) > np.linalg.norm(p[-1] - nodes[a]):  # guide oriented from edge[0]
            p = p[::-1]
        guides.append(resample(p @ metric.T, 64) @ np.linalg.inv(metric).T)
    n = len(nodes)
    return dict(nodes=nodes, edges=edges, metric=metric, full_paths=paths, path_offsets=off,
                guides=np.asarray(guides).reshape(-1, 64, 3),
                boundary=np.asarray(t.get('boundary', np.zeros(n, bool)), bool),
                inserted=np.asarray(t.get('inserted', np.zeros(n, bool)), bool))


def work(job):
    dataset, row, out_root = job
    sid = row['sample_id']
    stats = dict(sample_id=sid, split=row['split'])
    try:
        return convert(dataset, row, out_root, stats)
    except Exception as error:  # recorded, never silent: the crop is left out of both versions
        return dict(stats, rejected=f'error: {error!r}', orig_nodes=0, orig_edges=0)


def convert(dataset, row, out_root, stats):
    sid = row['sample_id']
    t = load_target(dataset, row)
    z = embed(t)
    np.savez_compressed(out_root / dataset / 'orig' / f'{sid}.npz', **{k: v.astype('float32') if v.dtype == np.float64 else v for k, v in z.items()})
    stats.update(orig_nodes=int((~z['inserted']).sum()), orig_edges=int(len(z['edges']) - z['inserted'].sum()))
    out, st = simplify_cache(z, TOLERANCE)
    stats.update({k: v for k, v in st.items() if k != 'moved_mm'})
    if out is None:
        stats['rejected'] = st.get('reason')
        return stats
    for key in ('nodes', 'full_paths', 'guides', 'curves', 'controls'):
        assert np.abs(out[key][..., 2]).max(initial=0.) < 1e-5, f'{sid}: third coordinate left the plane ({key})'
        out[key][..., 2] = 0.
    np.savez_compressed(out_root / dataset / 'simp2' / f'{sid}.npz', **out)
    stats['empty'] = len(out['edges']) == 0
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['avwide', 'reaver', 'octasynth'])
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--limit', type=int, default=0, help='First N crops per dataset (test run; no plan entry)')
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    a = p.parse_args()
    plan = json.loads(PLAN2D.read_text()) if PLAN2D.exists() and not a.limit else dict(datasets={})
    for dataset in a.datasets:
        start = time.time()
        manifest = json.loads((SOURCES.get(dataset, SOURCE) / dataset / 'manifest.json').read_text())
        rows = manifest['samples'][:a.limit] if a.limit else manifest['samples']
        for version in ('orig', 'simp2'):
            (a.output / dataset / version).mkdir(parents=True, exist_ok=True)
        with mp.get_context('fork').Pool(a.workers) as pool:
            stats = pool.map(work, [(dataset, r, a.output) for r in rows], chunksize=16)
        rejected = sorted(s['sample_id'] for s in stats if 'rejected' in s)
        summary = dict(script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), source=str(SOURCES.get(dataset, SOURCE) / dataset),
                       units=manifest['units'], tolerance_native=TOLERANCE, crops=len(rows), rejected=rejected,
                       empty_after=sorted(s['sample_id'] for s in stats if s.get('empty')),
                       nodes_before=int(sum(s['orig_nodes'] for s in stats)),
                       nodes_after=int(sum(s.get('nodes_after', 0) for s in stats if 'rejected' not in s)),
                       edges_before=int(sum(s['orig_edges'] for s in stats)),
                       edges_after=int(sum(s.get('edges_after', 0) for s in stats if 'rejected' not in s)),
                       operations={k: int(sum(s.get('ops', {}).get(k, 0) for s in stats))
                                   for k in ('fragment', 'spur', 'junction_merge', 'junction_to_boundary', 'tiny_loop', 'isolated_node')},
                       seconds=time.time() - start)
        for version in ('orig', 'simp2'):
            (a.output / dataset / version / 'manifest.json').write_text(json.dumps(dict(summary, version=version), indent=1))
        print(dataset, json.dumps({k: v for k, v in summary.items() if k not in ('rejected', 'empty_after')}),
              'rejected', len(rejected), 'empty', len(summary['empty_after']), flush=True)
        if a.limit:
            continue
        images = {r['sample_id']: r['image'] for r in rows}
        for version, name in (('orig', dataset), ('simp2', f'{dataset}-simp2')):
            errors = {s['sample_id'] for s in stats if str(s.get('rejected', '')).startswith('error')}
            keep = [r for r in rows if r['sample_id'] not in (errors if version == 'orig' else set(rejected))]
            train = sorted(r['sample_id'] for r in keep if r['split'] == 'train')
            val = sorted(r['sample_id'] for r in keep if r['split'] == 'validation')
            rng = random.Random(SEED)
            plan['datasets'][name] = dict(
                root=str(a.output / dataset / version), units=manifest['units'], images=images,
                train_ids=train, val_ids=val, monitor_train=sorted(rng.sample(train, min(256, len(train)))),
                monitor_val=sorted(rng.sample(val, min(128, len(val)))),
                design=(f'{dataset} 2D crops (re-contracted targets of {SOURCES.get(dataset, SOURCE).name}) in the 3D cache format, '
                        + ('original graphs' if version == 'orig' else
                           f'GT simplified at {TOLERANCE} native units with simplify_graph_caches_20261110.simplify_cache; '
                           f'{len(rejected)} crops left out (rejected by the contractor)')
                        + f'; monitors seeded {SEED}; scripts/native2d_graph_caches_20261116.py'))
    if not a.limit:
        PLAN2D.parent.mkdir(parents=True, exist_ok=True)
        PLAN2D.write_text(json.dumps(plan, indent=1) + '\n')


if __name__ == '__main__':
    main()
