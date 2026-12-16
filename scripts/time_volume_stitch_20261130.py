#!/usr/bin/env python3
"""CPU cost of stitching our patch predictions into one volume graph (30 Nov 2026), the step after
scripts/time_volume_inference_20261130.py in the cost table of the journal plan (§4.2).

Times exactly the chain that produced the exported PARSE graphs (scripts/stitch_splines_20261117.one, spline path):
patch_splines -> stitch (core planes, hungarian 2 mm, exact spline cut and join) -> simplify at 2 mm -> export_graph, on
ONE CPU core, volume after volume, from the saved rows of the adopted decoding; reading the rows file is timed apart.
Check (reported): node and edge counts against the exported graph of that volume (--export).
usage: time_volume_stitch_20261130.py <entry> <run> --rows-dir DIR --export DIR --out FILE [--subjects N]"""
import argparse
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_splines_20261117 as SS  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--rows-dir', type=Path, required=True)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--subjects', type=int, default=0)
    a = ap.parse_args()
    grid_dir = a.rows_dir / 'overlap'
    meta = S.load_meta(grid_dir)
    patients = sorted(meta)[:a.subjects] if a.subjects else sorted(meta)
    th = meta[patients[0]]['decoding']['record_thresholds']
    node_t, edge_t = th['node'], th['edge']
    vols = []
    for patient in patients:
        t0 = time.perf_counter()
        rows = pickle.loads((grid_dir / f'{patient}-node{node_t:g}.pkl').read_bytes())
        t1 = time.perf_counter()
        A = np.asarray(meta[patient]['A'])
        patches = [(tuple(int(x) for x in r['start']), *SS.patch_splines(r, node_t, edge_t)) for r in rows]
        g, spl, _ = SS.stitch(patches, meta[patient]['starts'], A)
        simplify(g, SS.SCALE)
        nodes, edges, _ = SS.export_graph(g, spl)
        t2 = time.perf_counter()
        ref = json.loads((a.export / f'{a.entry}-{patient}.json').read_text())
        v = dict(patient=patient, read_rows_seconds=t1 - t0, stitch_seconds=t2 - t1, nodes=len(nodes), edges=len(edges),
                 export_nodes=len(ref['nodes']), export_edges=len(ref['edges']))
        vols.append(v)
        print('VOLUME', json.dumps(v), flush=True)
    out = dict(entry=a.entry, run=a.run, thresholds=dict(node=node_t, edge=edge_t), host=platform.node(), cores=1,
               mean_stitch_seconds=float(np.mean([v['stitch_seconds'] for v in vols])),
               mean_read_rows_seconds=float(np.mean([v['read_rows_seconds'] for v in vols])),
               counts_equal_export=sum(v['nodes'] == v['export_nodes'] and v['edges'] == v['export_edges'] for v in vols), volumes=vols)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'volumes'}), flush=True)


if __name__ == '__main__':
    main()
