#!/usr/bin/env python3
"""TubeTK evaluation GT: does contracting zero-length edges (and the sample thinning) change what the scorer sees?
(17 Dec 2026; docs/research/tubetk_preparation_20261216.md, user decision of 17 Dec: evaluation GT = Skwerer tree as
delivered, only clipped to the brain mask, exact duplicate subtree removed on Normal-008 / 014.)

Per Skwerer subject (97), two graph folders are written and read back through the scorer's own loader
(stitch_volume_20261112.volume_gt_dense, the function stitch_select_20261202.gt_of uses):
  U  as delivered: (008 / 014 only: contract + dedupe, see below) -> clip to desc-brain_mask -> junction-only representation (every original
     sample kept in the edge curves; no contraction, no thinning)
  C  the 5 Nov import: contract zero-length edges -> dedupe -> clip -> adaptive representation (thinned nodes)
and compared (a) raw (no simplification; degree-2 vertices are not nodes) and (b) after the 2 mm simplification
(simplify(g, 2.0), the evaluation GT). Equal = same node count, node positions within 1e-6 mm both ways, same edge
count, same total length (1e-6 mm), and curves within 1e-6 mm both ways (0.1 mm densified samples).
Writes only under --work (SCRATCH) and the JSON report; the source dataset is read only.
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / 'scripts'))
import scripts.prepare_tubetk_skwerer_20261105 as P  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from scripts.ixi_vessel_graph import VesselGraph, write_source_graph  # noqa: E402
from scripts.prepare_brava import compact_graph  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402

RESTORED = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TubeTK_restored_20261216/TubeTK')
P.SOURCE, P.PRE = RESTORED, RESTORED / 'TubeTK_preprocessed'
TOL = 1e-6


def clipped_vesselgraph(xyz, radius, edges, affine, mask, spacing):
    vox = P.world_to_voxel(xyz, affine)
    inside = P.inside_mask(vox, mask)
    kept = edges[inside[edges].all(1)]
    used = np.zeros(len(xyz), bool); used[kept.ravel()] = True
    cxyz, cradius, cedges = P._relabel(xyz, radius, kept, used)
    cvox = P.world_to_voxel(cxyz, affine)
    deg = np.bincount(cedges.ravel(), minlength=len(cxyz))
    g = VesselGraph(cvox, deg, list(map(tuple, cedges.tolist())), [cvox[list(e)] for e in cedges], cradius / spacing[0],
                    skeleton_voxels=len(cxyz))
    return g, cradius, dict(nodes=len(cxyz), edges=len(cedges),
                            zero_length_edges=int((P.edge_lengths(cxyz, cedges) < 1e-9).sum()),
                            dense_nodes_deg_ne2=int((deg != 2).sum()))


def summary(nodes, edges):
    curves = [np.asarray(p, float) for _, _, p in edges]
    length = float(sum(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in curves if len(c) > 1))
    pts = np.concatenate([S.densify(c, 0.1) for c in curves]) if curves else np.zeros((0, 3))
    deg = np.bincount(np.asarray([[a, b] for a, b, _ in edges], int).ravel(), minlength=len(nodes)) if edges else np.zeros(len(nodes), int)
    return dict(nodes=np.asarray(nodes, float).reshape(-1, 3), n_nodes=len(nodes), n_edges=len(edges), length=length,
                pts=pts, degree_hist={int(k): int(v) for k, v in zip(*np.unique(deg, return_counts=True))})


def two_way(a, b):
    if not len(a) and not len(b):
        return 0.
    if not len(a) or not len(b):
        return float('inf')
    return float(max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max()))


def compare(u, c):
    node_d, curve_d = two_way(u['nodes'], c['nodes']), two_way(u['pts'], c['pts'])
    out = dict(nodes=[u['n_nodes'], c['n_nodes']], edges=[u['n_edges'], c['n_edges']],
               length_mm=[round(u['length'], 6), round(c['length'], 6)], node_two_way_mm=node_d, curve_two_way_mm=curve_d,
               degree_hist_U=u['degree_hist'], degree_hist_C=c['degree_hist'])
    out['equal'] = bool(u['n_nodes'] == c['n_nodes'] and u['n_edges'] == c['n_edges'] and abs(u['length'] - c['length']) <= TOL
                        and node_d <= TOL and curve_d <= TOL)
    return out


def scorer_views(root, subject):
    g, _, _ = S.volume_gt_dense(root, subject)
    raw = summary(*g.graph())
    simplify(g, 2.0)
    return raw, summary(*g.graph())


def one(subject, work):
    p = P.paths(subject)
    mask_img = nib.load(p['mask']); affine, shape = mask_img.affine, mask_img.shape
    spacing = np.asarray(mask_img.header.get_zooms()[:3], float)
    mask = np.asanyarray(mask_img.dataobj) > 0
    xyz0, r0, e0, _ = P.load_tree(p['skwerer'])
    rep = dict(subject=subject, raw_zero_length_edges=int((P.edge_lengths(xyz0, e0) < 1e-9).sum()))
    # U: as delivered
    xyz, r, e = xyz0, r0, e0
    if subject in P.DEDUPE_SUBJECTS:  # the duplicate rule identifies nodes by position, so coincident samples must be
        # merged first (without contraction, dedupe on Normal-008 creates 2 cycles: smoke job 2080869, 17 Dec)
        xyz, r, e, rep['contracted_U'] = P.contract_zero_length(xyz, r, e)
        xyz, r, e, d = P.dedupe(xyz, r, e); rep['dedupe_U'] = {k: v for k, v in d.items() if k != 'kept_nonidentical_copy_edges'}
    gU, rU, rep['clipped_U'] = clipped_vesselgraph(xyz, r, e, affine, mask, spacing)
    # C: 5 Nov import
    xyz, r, e, rep['contracted_C'] = P.contract_zero_length(xyz0, r0, e0)
    if subject in P.DEDUPE_SUBJECTS:
        xyz, r, e, d = P.dedupe(xyz, r, e); rep['dedupe_C'] = {k: v for k, v in d.items() if k != 'kept_nonidentical_copy_edges'}
    gC, rC, rep['clipped_C'] = clipped_vesselgraph(xyz, r, e, affine, mask, spacing)
    for name, g, rad, adaptive in (('U', gU, rU, False), ('C', gC, rC, True)):
        root = work / name
        (root / 'seg').mkdir(parents=True, exist_ok=True)
        link = root / 'seg' / f'{subject}.nii.gz'
        if not link.exists():
            link.symlink_to(p['mask'].resolve())
        out = root / 'graphs' / 'adaptive' / subject
        if out.exists():
            shutil.rmtree(out)
        write_source_graph(out, compact_graph(g, spacing, rad, adaptive), affine, shape)
    (rawU, g2U), (rawC, g2C) = scorer_views(work / 'U', subject), scorer_views(work / 'C', subject)
    rep['raw'], rep['gt_2mm'] = compare(rawU, rawC), compare(g2U, g2C)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    subjects = a.only or [r['subject'] for r in P.inventory()]
    reports, failures = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {pool.submit(one, s, a.work): s for s in subjects}
        for f in as_completed(futures):
            s = futures[f]
            try:
                r = reports[s] = f.result()
                print(s, 'raw equal', r['raw']['equal'], r['raw']['nodes'], '| 2mm equal', r['gt_2mm']['equal'], r['gt_2mm']['nodes'],
                      r['gt_2mm']['edges'], 'curve', r['gt_2mm']['curve_two_way_mm'], flush=True)
            except Exception as error:
                failures[s] = repr(error); print('FAILED', s, repr(error), flush=True)
    reports = dict(sorted(reports.items()))
    tot = lambda level, k, i: int(sum(r[level][k][i] for r in reports.values()))
    result = dict(
        created='2026-12-17', script='scripts/checks/check_tubetk_eval_gt_20261217.py', source=str(RESTORED),
        subjects=len(subjects), failures=failures,
        all_equal_2mm=all(r['gt_2mm']['equal'] for r in reports.values()) and not failures,
        all_equal_raw=all(r['raw']['equal'] for r in reports.values()) and not failures,
        differing_2mm=[s for s, r in reports.items() if not r['gt_2mm']['equal']],
        differing_raw=[s for s, r in reports.items() if not r['raw']['equal']],
        totals={lvl: dict(nodes_U=tot(lvl, 'nodes', 0), nodes_C=tot(lvl, 'nodes', 1), edges_U=tot(lvl, 'edges', 0), edges_C=tot(lvl, 'edges', 1))
                for lvl in ('raw', 'gt_2mm')},
        raw_zero_length_edges=int(sum(r['raw_zero_length_edges'] for r in reports.values())),
        per_subject=reports)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: v for k, v in result.items() if k != 'per_subject'}, indent=1))
    if failures:
        raise SystemExit(f'{len(failures)} failed')


if __name__ == '__main__':
    main()
