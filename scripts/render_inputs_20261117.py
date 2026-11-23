#!/usr/bin/env python3
"""Renderer inputs for the 3D pretraining sources roads and leaves, from the SAME crop graphs as the 2D sources (17 Nov 2026).

Why. The 3D pretraining pilot (E4-pilot, docs/research/journal_plan_20261104.md) renders every source with one renderer
(scripts/render_graph_sources_20261116.py: graph only -> universal disk brush, 5-voxel slab, bending, texture). Its input
is a folder <split>/spline/<id>.npz with nodes (N, 3; normalised y, x, 0 = pixel / 128), edges, full_paths +
path_offsets (normalised y, x, 0), boundary: the format of biological_mixture_20261015/combined-k8 (the plant source,
checked 17 Nov: plant nodes are pixel / 128 in (y, x) order, 0 px from the plant mask). Roads and leaves had no such
input: the old 20 US Cities '3D' patches (datasets/20cities/patches_3d_wdeg2) are 2D 128 px binary road drawings + VTP
graphs with degree-2 nodes, which the MICCAI loader extrudes at load time; they carry no region ids, so they cannot be
matched to the region-level 2D roads subset. The HALVS leaf graphs with paths were purged from SCRATCH.

So both 3D sources are built from the graphs of the 2D sources (crop re-contracted, before the 2-unit rule; the 2 mm
rule is applied after rendering, as for the plants):
  roads   scripts/prepare_native2d_roads_20261116.py crops (20 US Cities pickles, YX, region-level subset), rebuilt here
          with the same functions for the chosen ids;
  leaves  scripts/prepare_native2d_leaves_20261117.py calls to_render_input() itself.
Size: as the 3D plant source, 12,500 training crops (seeded draw, 20261116) and 240 validation crops (seeded, from the
source's own validation split). Empty crops are not drawn (the plant source has none).

usage (CPU job): RUN_SCRIPT=scripts/render_inputs_20261117.py sbatch ... simplify_caches_cpu.slurm roads [--limit N]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import numpy as np  # noqa: E402

DATA = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
OUT = DATA / 'render_inputs_20261117'
SEED, N_TRAIN, N_VAL = 20261116, 12500, 240


def to_render_input(graph):
    """native2d Graph2D (crop-local pixel XY, 128 crop) -> renderer source arrays, or None if the crop has no edge."""
    if len(graph.edges) == 0:
        return None
    yx = lambda p: np.column_stack([np.asarray(p, float)[:, ::-1] / 128., np.zeros(len(p))])
    paths = [yx(p) for p in graph.paths]
    nodes = yx(graph.nodes)
    for (i, j), p in zip(graph.edges, paths):
        assert np.abs(p[0] - nodes[i]).max() < 1e-6 and np.abs(p[-1] - nodes[j]).max() < 1e-6, 'path ends != nodes'
    boundary = np.zeros(len(nodes), bool) if graph.boundary is None else np.asarray(graph.boundary, bool)
    return dict(nodes=nodes.astype('float32'), edges=np.asarray(graph.edges, 'int64'),
                full_paths=np.concatenate(paths).astype('float32'), path_offsets=np.r_[0, np.cumsum([len(p) for p in paths])].astype('int64'),
                boundary=boundary, coordinate_system=np.array('source_png_normalized_yxz (pixel / 128)'))


def pick(ids, n, tag):
    order = sorted(ids)
    random.Random(f'{SEED}-{tag}').shuffle(order)
    return sorted(order[:n])


def write_split(out, split, items):
    """items: iterable of (sample_id, Graph2D). Returns per-sample stats rows."""
    folder = out / split / 'spline'
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for sid, graph in items:
        arrays = to_render_input(graph)
        if arrays is None:
            rows.append(dict(sample_id=sid, skipped='no edges'))
            continue
        np.savez_compressed(folder / f'{sid}.npz', **arrays)
        rows.append(dict(sample_id=sid, nodes=len(arrays['nodes']), edges=len(arrays['edges'])))
    return rows


def roads(limit):
    import prepare_native2d_roads_20261116 as R
    from native2d.targets import crop_graph, from_dense_graph
    src = R.OUT / 'roads'
    manifest = json.loads((src / 'manifest.json').read_text())
    audit = json.loads((src / 'audit.json').read_text())
    swap, scale = audit['alignment']['order'].startswith('YX'), audit['alignment']['scale']
    out = (OUT / 'smoke' if limit else OUT) / 'roads'
    if (out / 'export.json').exists():
        raise SystemExit(f'{out}/export.json exists: refusing to overwrite')
    by_split = {s: [r for r in manifest['samples'] if r['split'] == s and r['edges'] > 0] for s in ('train', 'validation')}
    chosen = dict(train=pick([r['sample_id'] for r in by_split['train']], N_TRAIN, 'roads3d-train'),
                  val=pick([r['sample_id'] for r in by_split['validation']], N_VAL, 'roads3d-val'))
    summary = dict(script=Path(__file__).name, created=time.strftime('%Y-%m-%d %H:%M'), source=str(src), seed=SEED, splits={})
    for split, ids in chosen.items():
        ids = ids[:limit] if limit else ids
        folder = 'train' if split == 'train' else 'val'

        def items():
            for sid in ids:
                stem = sid[len('roads_'):]
                pts, edges, loops = R.read_graph(stem, folder)
                nodes = (pts[:, ::-1] if swap else pts) * scale
                graph = from_dense_graph(nodes, edges, provenance=dict(source=stem))
                yield sid, crop_graph(graph, [0, 0], [128, 128], recontract=True)
        rows = write_split(out, split, items())
        ok = [r for r in rows if 'skipped' not in r]
        summary['splits'][split] = dict(chosen=len(ids), written=len(ok), skipped=len(rows) - len(ok),
                                        mean_nodes=float(np.mean([r['nodes'] for r in ok])), mean_edges=float(np.mean([r['edges'] for r in ok])))
        print(split, json.dumps(summary['splits'][split]), flush=True)
    (out / 'export.json').write_text(json.dumps(summary, indent=1) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('source', choices=['roads'])
    p.add_argument('--limit', type=int, default=0, help='smoke: first N chosen crops per split, under <out>/smoke')
    a = p.parse_args()
    roads(a.limit)


if __name__ == '__main__':
    main()
