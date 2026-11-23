#!/usr/bin/env python3
"""PARSE 2022 graph sources for our patch pipeline, built from the Trexplorer Super ground truth (23 Nov 2026).

Same data as the Trexplorer Super baseline (Graph-Competitors/Trexplorer-Super): the 0.5 mm resampled PARSE volumes
and the Trexplorer centreline trees (Zenodo 15888958), with no extraction of our own. Each tree is written in our
source format (nodes.csv / edges.csv / graph.vvg, world coordinates): nodes are the centreline points whose
degree is not 2 (junctions, ends, root), edges are the chains between them with every centreline point kept as
skeletonVoxels. Split = the Trexplorer split (72 / 8 / 20, sorted case order).

Output layout (what generate_synthetic_mri_dataset.py --root expects):
  <out>/raw/<id>.nii.gz -> resampled image      <out>/seg/<id>.nii.gz -> resampled label
  <out>/graphs/adaptive/<id>/{nodes.csv,edges.csv,graph.vvg}            <out>/patient_split.csv
Every graph is reloaded with our SourceGraph reader and mapped back to voxels as a round-trip check.

usage: python scripts/prepare_parse_trexplorer_sources_20261123.py [--out DIR]
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import nibabel as nib
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.audit_synthetic_mri_grid import SourceGraph  # noqa: E402

DS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
RESAMPLED = DS / 'PARSE2022_resampled05_20261123'
CENTRELINES = DS / 'TrexplorerSuper_zenodo15888958/Parse2022/centerlines'
SPLIT = DS / 'TrexplorerSuper_organized_20261120/parse2022/split.tsv'
NODE_FIELDS = ['id', 'pos_x', 'pos_y', 'pos_z', 'degree', 'isAtSampleBorder']
EDGE_FIELDS = ['id', 'node1id', 'node2id', 'length', 'distance', 'curveness', 'volume', 'avgCrossSection',
               'minRadiusAvg', 'minRadiusStd', 'avgRadiusAvg', 'avgRadiusStd', 'maxRadiusAvg', 'maxRadiusStd',
               'roundnessAvg', 'roundnessStd', 'node1_degree', 'node2_degree', 'num_voxels', 'hasNodeAtSampleBorder']


def chains(g):
    """Edges between non-degree-2 nodes of an undirected tree, each as the full list of centreline nodes."""
    key = {n for n in g if g.degree(n) != 2}
    seen, out = set(), []
    for k in key:
        for nb in g.neighbors(k):
            if (k, nb) in seen:
                continue
            path, prev, cur = [k, nb], k, nb
            while cur not in key:
                nxt = [x for x in g.neighbors(cur) if x != prev][0]
                path.append(nxt); prev, cur = cur, nxt
            seen.add((k, path[1])); seen.add((cur, path[-2]))
            out.append(path)
    return key, out


def convert(case, out):
    annot = pickle.load(open(CENTRELINES / f'{case}.pickle', 'rb'))
    img = nib.load(str(RESAMPLED / 'labels' / f'{case}.nii.gz'))
    aff, mm = img.affine, float(np.mean(img.header.get_zooms()[:3]))
    g = nx.Graph()
    for t, tree in enumerate(annot['networkx']):
        for n, d in tree.nodes(data=True):
            g.add_node((t, n), pos=np.asarray(d['position'], float), radius=float(d['radius']))
        g.add_edges_from(((t, a), (t, b)) for a, b in tree.edges)
    key, paths = chains(g)
    ids = {k: i for i, k in enumerate(sorted(key, key=str))}
    world = lambda v: (aff @ np.append(v, 1.0))[:3]
    nodes = [dict(id=ids[k], pos=world(g.nodes[k]['pos']).tolist(), radius=g.nodes[k]['radius'] * mm,
                  edges=[], isAtSampleBorder=False) for k in sorted(key, key=lambda k: ids[k])]
    node_rows, edge_rows, vvg_edges = [], [], []
    for e, path in enumerate(paths):
        a, b = ids[path[0]], ids[path[-1]]
        pts = np.array([world(g.nodes[p]['pos']) for p in path])
        rad = np.array([g.nodes[p]['radius'] for p in path]) * mm
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        dist = float(np.linalg.norm(pts[-1] - pts[0]))
        nodes[a]['edges'].append(e); nodes[b]['edges'].append(e)
        edge_rows.append(dict(id=e, node1id=a, node2id=b, length=f'{length:.6f}', distance=f'{dist:.6f}',
                              curveness=f'{(length / dist if dist > 0 else 1.0):.6f}', volume=0, avgCrossSection=0,
                              minRadiusAvg=f'{rad.min():.6f}', minRadiusStd=0, avgRadiusAvg=f'{rad.mean():.6f}',
                              avgRadiusStd=f'{rad.std():.6f}', maxRadiusAvg=f'{rad.max():.6f}', maxRadiusStd=0,
                              roundnessAvg=0, roundnessStd=0, node1_degree=g.degree(path[0]),
                              node2_degree=g.degree(path[-1]), num_voxels=len(path), hasNodeAtSampleBorder=0))
        vvg_edges.append(dict(id=e, node1=a, node2=b,
                              skeletonVoxels=[dict(pos=p.tolist(), radius=float(r)) for p, r in zip(pts, rad)]))
    for n in nodes:
        node_rows.append(dict(id=n['id'], pos_x=f"{n['pos'][0]:.12f}", pos_y=f"{n['pos'][1]:.12f}",
                              pos_z=f"{n['pos'][2]:.12f}", degree=len(n['edges']), isAtSampleBorder=0))
    pid = f"{int(case[2:]):06d}"
    gdir = out / 'graphs/adaptive' / pid
    gdir.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (('nodes.csv', NODE_FIELDS, node_rows), ('edges.csv', EDGE_FIELDS, edge_rows)):
        with open(gdir / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, delimiter=';'); w.writeheader(); w.writerows(rows)
    (gdir / 'graph.vvg').write_text(json.dumps({'graph': {'nodes': nodes, 'edges': vvg_edges}}))
    for kind, folder in (('raw', 'images'), ('seg', 'labels')):
        link = out / kind / f'{pid}.nii.gz'
        if not link.is_symlink():
            link.symlink_to(RESAMPLED / folder / f'{case}.nii.gz')

    # round trip through our reader: every node back to its Trexplorer voxel position
    sg = SourceGraph.from_directory(gdir).transformed(np.linalg.inv(aff))
    back = np.array([sg.nodes[ids[k]] for k in sorted(key, key=lambda k: ids[k])])
    orig = np.array([g.nodes[k]['pos'] for k in sorted(key, key=lambda k: ids[k])])
    err = float(np.abs(back - orig).max())
    assert err < 1e-6, (case, err)
    deg = np.array([g.degree(k) for k in key])
    return dict(case=case, patient_id=pid, trees=len(annot['networkx']), centreline_points=g.number_of_nodes(),
                nodes=len(key), edges=len(paths), junctions=int((deg >= 3).sum()), ends=int((deg == 1).sum()),
                is_forest=bool(nx.is_forest(g)), roundtrip_max_voxel_error=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=DS / 'PARSE2022_dvg_20261123/sources')
    a = ap.parse_args()
    for kind in ('raw', 'seg', 'graphs/adaptive'):
        (a.out / kind).mkdir(parents=True, exist_ok=True)
    split = {r['source_annotation'][:-len('.pickle')]: r['split'] for r in csv.DictReader(open(SPLIT), delimiter='\t')}
    stats = []
    for case in sorted(split):
        s = convert(case, a.out); s['split'] = split[case]; stats.append(s)
        print(json.dumps(s), flush=True)
    with open(a.out / 'patient_split.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['patient_id', 'split'])
        for s in stats:
            w.writerow([s['patient_id'], s['split']])
    with open(a.out / 'conversion_stats.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)
    (a.out / 'provenance.json').write_text(json.dumps(dict(
        created='2026-11-23', script='scripts/prepare_parse_trexplorer_sources_20261123.py',
        volumes=str(RESAMPLED), centrelines=str(CENTRELINES), split=str(SPLIT),
        policy='Trexplorer Super GT converted, no own extraction; nodes = degree != 2; world coords via resampled affine; '
               'radius in mm', counts={k: sum(s['split'] == k for s in stats) for k in ('train', 'val', 'test')}), indent=1))
    print('max round-trip error (voxel):', max(s['roundtrip_max_voxel_error'] for s in stats),
          '| forests:', all(s['is_forest'] for s in stats))


if __name__ == '__main__':
    main()
