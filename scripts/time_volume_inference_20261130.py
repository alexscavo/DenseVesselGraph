#!/usr/bin/env python3
"""Inference cost of our model on whole validation volumes (30 Nov 2026, one H100), for the cost table of the journal
plan (docs/research/journal_plan_20261104.md §4.2) and the comparison page with Trexplorer Super on PARSE.

Exactly the inference of scripts/predict_volume_grid_20261112.py (same normalisation, the dataset's overlap grid with
ALL positions, T.predict, the same batch / loader workers), with nothing written to disk, for two decodings:
  flipavg   the adopted decoding: NMS 5, node heat and stage-2 edge logits averaged over the 8 axis flips
            (= the rows that were stitched and scored, final-v2-nms5-flipavg-edges);
  single    NMS 5, one pass, no flips (timing only: it is scored nowhere; same node threshold).
Per volume and decoding: synchronised wall time of T.predict (all patches: crop, forward, decoding, tracing, edge
head, spline fit, on GPU and CPU), peak GPU memory (max_memory_allocated / _reserved, reset before, weights included);
plus loading + normalising the volume (CPU, once per volume). Decodings alternate in order between volumes. One
warm-up call per decoding (64 positions of the first volume) runs first. Model size: parameters per top-level module.
Check (reported, not a stop): for flipavg, predicted nodes (score >= node threshold) and kept edges (score >= edge
threshold) per volume against the saved rows of that decoding (--saved-rows, the rows that were stitched).
usage: time_volume_inference_20261130.py <entry> <run> [--subjects N] [--workers 8] [--batch 8] [--saved-rows DIR] --out FILE
"""
import argparse
import csv
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
from node_heatmap_probe_20261030 import PLAN  # noqa: E402

DECODINGS = {'flipavg': dict(nms=5, flip_average=True, flip_average_edges=True),
             'single': dict(nms=5, flip_average=False, flip_average_edges=False)}


def set_decoding(name):
    d = DECODINGS[name]
    D.NMS, D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = d['nms'], d['flip_average'], d['flip_average_edges']


def timed(model, ds, node_t, workers, batch):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rows = T.predict(model, ds, 'cuda', node_t, workers, batch)
    torch.cuda.synchronize()
    return rows, time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30


def counts(rows, node_t, edge_t):
    nodes = sum(int((r['node_scores'] >= node_t).sum()) for r in rows)
    edges = sum(int((r['edge_scores'] >= edge_t).sum()) for r in rows if r['edge_scores'] is not None)
    return nodes, edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--saved-rows', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    record = json.loads((run_dir / D.eval_name('final-v2.json', 5, int(final.get('nms', D.NMS_DEFAULT)), True, True)).read_text())
    assert (int(record['nms']), bool(record['flip_average']), bool(record.get('flip_average_edges'))) == (5, True, True), record
    node_t, edge_t = record['thresholds']['node'], record['thresholds']['edge']
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    simplified = Path(plan['root'])
    original = Path(json.loads((simplified / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    source_root, maximum_stride, normalization = Path(gen['source_root']), gen['maximum_stride'], gen['normalization']
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    patients = sorted({index[i]['patient_id'] for i in plan['val_ids']})
    patients = patients[:a.subjects] if a.subjects else patients

    T.apply_saved_mode(final)  # MODE before the model is built, as in the predictor
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32))
    params = sum(p.numel() for p in model.parameters())
    by_module = {n: sum(p.numel() for p in m.parameters()) for n, m in model.named_children()}
    model = model.to('cuda')
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location='cuda')['model'])
    model.eval()
    torch.cuda.synchronize()
    weights_gb = torch.cuda.memory_allocated() / 2**30
    print(f'{a.entry} {a.run}: {len(patients)} validation volumes, thresholds {node_t}/{edge_t}, {params} parameters {by_module}, '
          f'workers {a.workers} batch {a.batch}, {torch.cuda.get_device_name(0)} on {platform.node()}', flush=True)

    vols, warm = [], {}
    for k, patient in enumerate(patients):
        t0 = time.perf_counter()
        raw_image = nib.load(str(source_root / 'raw' / f'{patient}.nii.gz'))
        A = raw_image.affine[:3, :3]
        metric = (A @ np.diag([P.SIZE] * 3)).astype(np.float32)
        volume = P.normalise(raw_image, normalization)
        load_s = time.perf_counter() - t0
        shape = tuple(int(s) for s in volume.shape)
        axes = P.grid_starts(shape, 'overlap', maximum_stride)
        starts = [(d, h, w) for d in axes[0] for h in axes[1] for w in axes[2]]
        ds = P.GridPatches(volume, starts, metric, patient)
        if k == 0:
            for name in DECODINGS:
                set_decoding(name)
                _, s, pa, pr = timed(model, P.GridPatches(volume, starts[:64], metric, patient), node_t, a.workers, a.batch)
                warm[name] = dict(positions=64, seconds=s, peak_allocated_gb=pa, peak_reserved_gb=pr)
                print(f'WARM-UP {name}: {s:.1f} s', flush=True)
        v = dict(patient=patient, shape=list(shape), positions=len(starts), load_normalise_seconds=load_s)
        order = list(DECODINGS) if k % 2 == 0 else list(DECODINGS)[::-1]
        for name in order:
            set_decoding(name)
            rows, s, pa, pr = timed(model, ds, node_t, a.workers, a.batch)
            n, e = counts(rows, node_t, edge_t)
            v[name] = dict(seconds=s, ms_per_position=1000 * s / len(starts), peak_allocated_gb=pa, peak_reserved_gb=pr, nodes=n, edges=e)
            if name == 'flipavg' and a.saved_rows:
                sn, se = counts(pickle.loads((a.saved_rows / 'overlap' / f'{patient}-node{node_t:g}.pkl').read_bytes()), node_t, edge_t)
                v[name].update(saved_nodes=sn, saved_edges=se)
            del rows
        v['order'] = order
        vols.append(v)
        print('VOLUME', json.dumps(v), flush=True)
    summary = {name: dict(mean_seconds=float(np.mean([v[name]['seconds'] for v in vols])),
                          mean_ms_per_position=float(np.mean([v[name]['ms_per_position'] for v in vols])),
                          max_peak_allocated_gb=max(v[name]['peak_allocated_gb'] for v in vols),
                          max_peak_reserved_gb=max(v[name]['peak_reserved_gb'] for v in vols)) for name in DECODINGS}
    if a.saved_rows:
        summary['flipavg']['counts_equal_saved'] = sum(v['flipavg']['nodes'] == v['flipavg']['saved_nodes'] and
                                                       v['flipavg']['edges'] == v['flipavg']['saved_edges'] for v in vols)
    out = dict(model='DenseVesselGraph (ours)', entry=a.entry, run=a.run, thresholds=dict(node=node_t, edge=edge_t), decodings=DECODINGS,
               host=platform.node(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__, workers=a.workers, batch=a.batch,
               parameters=params, parameters_by_module=by_module, weights_gb=weights_gb,
               mean_load_normalise_seconds=float(np.mean([v['load_normalise_seconds'] for v in vols])),
               summary=summary, warm_up=warm, volumes=vols,
               note='every grid position of the volume (no empty-patch skipping); stitching timed separately on CPU')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('parameters', 'weights_gb', 'mean_load_normalise_seconds', 'summary')}), flush=True)


if __name__ == '__main__':
    main()
