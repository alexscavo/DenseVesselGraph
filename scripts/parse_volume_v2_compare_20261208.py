#!/usr/bin/env python3
"""Whole-volume scores of any densevesselgraph/2 predictions on the 8 PARSE validation volumes, every metric we report,
paired between methods (8 Dec 2026; first use: the nnU-Net centreline baseline of Graph-Competitors/nnUNet-Centreline).

Methods (--method NAME=SPEC, repeatable, order kept):
  NAME=PATH_WITH_{patient}  one /2 file per volume (e.g. .../PARSE_{patient}.json);
  NAME=trexplorer:PKL       Trexplorer Super's val_compare dump: its predicted trees as they are for the point and branch
                            metrics (the numbers of parse_volume_points / parse_volume_branches), imported to /2 in memory
                            with vessel_graph_tool.import_trexplorer (nodes = degree != 2) for the graph metrics.
Default: nnunet (this baseline), dvg (our frozen model, fuse-and-decode /2 export of 7 Dec), trexplorer (r2).

Metrics, all with the existing scorers unchanged:
  points    Trexplorer's get_score_nx (1.5 voxels, no duplicates; paper table), predictions sampled every 1 voxel by arc
            length (parse_volume_points_20261128.ours, here from the /2 world frame with inv(affine)); 'length' = the
            spacing-free cross-check (everything every 0.25 voxel, duplicates allowed). Targets = the dump's GT trees.
  branches  Trexplorer's calculate_scores_branch on the reconstructed branches (parse_volume_branches_20261129.score)
            of the same 1-voxel point graphs.
  graph     stitch_volume_20261112.score (node F1 2 mm, edge F1, centreline P/R 1.5 mm, beta0/beta1) + the Curve metric
            (parse_volume_edges_20261130.curve_counts) against the 2 mm GT ('gt2') and the untouched GT ('orig').
            Conventions: 'as_is' = the /2 graph untouched (user, 4 Dec: no degree-2 merging, no cleaning of predictions;
            B-spline edges sampled every 0.1 mm as stitch_splines.spline_polyline, polylines as stored);
            'gtrule' = sensitivity: the GT's own 2 mm simplification applied to the prediction (nothing protected).
Checks (written to the JSON; the job fails only on frame mismatches):
  - every /2 affine equals the sources seg affine of that volume (same 0.5 mm grid);
  - Trexplorer: point / branch scores from the dump equal the saved volume_compare / volume_branches JSONs;
    gtrule|gt2 counts equal the saved volume_edges JSON (as check c of check_graph_format_v2_20261207);
  - dvg as_is|gt2 counts equal the frozen export's own check c (edge F1 0.316 pooled).
Statistics: point / branch = per-volume means, paired differences bootstrapped over volumes; graph metrics pooled over
volumes as the stitcher, paired bootstrap over volumes (2000 resamples, seed 261208). Validation only; test untouched.
Environment: Trexplorer's jean_zay/env.sh (trxsuper importable), run from the Trexplorer repo root (see
cluster/jean_zay/parse_volume_v2_compare_cpu.slurm).
usage: parse_volume_v2_compare_20261208.py --out JSON [--method NAME=SPEC ...] [--subjects N]
"""
import argparse
import functools
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch

DVG = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DVG), str(DVG / 'scripts')]
torch.load = functools.partial(torch.load, map_location='cpu')
import graph_format as GF  # noqa: E402
import parse_volume_branches_20261129 as PB  # noqa: E402
import parse_volume_edges_20261130 as PV  # noqa: E402
import parse_volume_points_20261128 as PP  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
import vessel_graph_tool as T  # noqa: E402
from simplify_graph_caches_20261110 import simplify  # noqa: E402
from stitch_splines_20261117 import spline_polyline  # noqa: E402

SCR = Path(os.environ.get('SCRATCH', '/tmp'))
SOURCES = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources')
TRX_PKL = SCR / 'experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126/val_compare_L500.pkl'
DEFAULT = [
    'nnunet=' + str(SCR / 'experiments/graph-competitors/nnunet-centreline/graphs/full_val/PARSE_{patient}.json'),
    'dvg=' + str(SCR / 'experiments/gnbm/stitching_20261112/fuse_decode_export_20261207/PARSE-simp2/val/export/PARSE-simp2-{patient}.json'),
    'trexplorer:' + str(TRX_PKL),
]
EXP = DVG / 'experiments/parse_dvg_20261123'
SAVED = dict(points=EXP / 'volume_compare_val_traced_unet_wide_long_r1128.json',
             branches=EXP / 'volume_branches_val_traced_unet_wide_long_r1128.json',
             edges=EXP / 'volume_edges_val_traced_unet_wide_long_r1128.json',
             dvg_export=DVG / 'experiments/fuse_decode_export_20261207/export_PARSE-simp2_val.json')
ND, DUP = PP.ND, PP.DUP
CONV = ('as_is', 'gtrule')
GTS = ('gt2', 'orig')
CTX = {}


# ------------------------------------------------------------------------------------------------ inputs
def parse_methods(specs):
    out = {}
    for s in specs:
        if s.startswith('trexplorer:'):
            out['trexplorer'] = ('trexplorer', Path(s.split(':', 1)[1]))
        else:
            name, path = s.split('=', 1)
            out[name] = ('v2', path)
    return out


def load_docs(methods, patients):
    """{method: {patient: /2 doc}} (Trexplorer: imported from the dump)."""
    docs = {}
    for name, (kind, spec) in methods.items():
        if kind == 'trexplorer':
            d = {x['subject']: x for x in T.import_trexplorer(spec, source_root=SOURCES, all_=True)}
        else:
            d = {p: GF.read_docs(Path(spec.format(patient=p)))[0] for p in patients}
        docs[name] = {p: d[p] for p in patients}
    return docs


def mm_graph(doc):
    """(nodes, [(u, v, polyline)]) in the scorer's frame: world - affine[:3, 3] (= voxel @ A.T, as the GT)."""
    t = np.asarray(doc['affine'], float)[:3, 3]
    nodes = np.asarray([n['xyz'] for n in doc['nodes']], float).reshape(-1, 3) - t
    edges = []
    for e in doc['edges']:
        g = e['geometry']
        if g['type'] == 'polyline':
            p = np.asarray(g['points'], float).reshape(-1, 3) - t
        else:
            if int(g.get('degree', 3)) != 3:
                raise SystemExit(f"degree {g.get('degree')} B-spline: spline_polyline assumes cubic")
            p = spline_polyline(np.asarray(g['knots'], float), np.asarray(g['controls'], float) - t)
        edges.append((e['u'], e['v'], p))
    return nodes, edges


def gtrule(graph):
    nodes, edges = graph
    v = S.Volume()
    ids = [v.add(p) for p in nodes]
    for a, b, p in edges:
        v.chain(ids[a], list(np.asarray(p, float)[1:-1]), ids[b])
    ops = simplify(v, PV.SCALE)[0]
    return v.graph(), dict(ops)


def point_graph(doc, spacing_voxels):
    """parse_volume_points_20261128.ours for a /2 document: every edge cut into round(L / step) equal arc-length pieces,
    nodes shared, voxel coordinates of the volume (inv(affine))."""
    g = T.VesselGraph.from_doc(doc)
    aff = np.asarray(doc['affine'], float)
    step_mm = spacing_voxels * float(abs(np.linalg.det(aff[:3, :3])) ** (1 / 3))
    pts, links = [np.asarray(p, float) for p in g.nodes], []
    for i, e in enumerate(g.edges):
        n = max(2, int(round(g.length(i) / step_mm)) + 1)
        c = g.curve(i, n=n)
        chain = [e.u] + list(range(len(pts), len(pts) + n - 2)) + [e.v]
        pts.extend(np.asarray(q, float) for q in c[1:-1])
        links += list(zip(chain[:-1], chain[1:]))
    P = np.asarray(pts).reshape(-1, 3)
    vox = (P - aff[:3, 3]) @ np.linalg.inv(aff[:3, :3]).T
    return PP.point_graph(vox, links)


# ------------------------------------------------------------------------------------------------ graph metrics per volume
def one(patient):
    import nibabel as nib
    seg_aff = nib.load(str(SOURCES / 'seg' / f'{patient}.nii.gz')).affine
    g, A, _ = S.volume_gt_dense(SOURCES, patient)
    gt = dict(orig=g.graph())
    simplify(g, PV.SCALE)
    gt['gt2'] = g.graph()
    lines = {f'gt:{n}': PV.branch_polylines(v) for n, v in gt.items()}
    rng = np.random.default_rng(int(patient))
    rows, info = {}, {}
    for m, docs in CTX['docs'].items():
        doc = docs[patient]
        diff = float(np.abs(np.asarray(doc['affine'], float) - seg_aff).max())
        if diff > 1e-6:
            raise SystemExit(f'{m} {patient}: /2 affine differs from the sources seg affine by {diff}')
        preds = dict(as_is=mm_graph(doc))
        preds['gtrule'], ops = gtrule(preds['as_is'])
        info[m] = dict(gtrule_ops=ops, nodes=len(preds['as_is'][0]), edges=len(preds['as_is'][1]))
        for c, p in preds.items():
            pl = PV.branch_polylines(p)
            ps = PV.samples(pl)
            for n in GTS:
                s = S.score(p, gt[n])
                s.update(PV.curve_counts(pl, ps, lines[f'gt:{n}'], PV.samples(lines[f'gt:{n}']), rng))
                rows[f'{m}|{c}|{n}'] = {q: int(x) for q, x in s.items()}
    print(patient, ' | '.join(f"{k}: edge F1 {2 * r['edge_tp'] / max(1, r['edges'] + r['gt_edges']):.3f}" for k, r in rows.items() if k.endswith('|gt2')), flush=True)
    return patient, rows, info


def paired_pooled(per, x, y, B=2000, seed=261208):
    pts = sorted(per)
    rng = np.random.default_rng(seed)
    keys = PV.RATES + PV.ERRORS + PV.COUNTS
    px, py = PV.pooled([per[p][x] for p in pts]), PV.pooled([per[p][y] for p in pts])
    boot = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(len(pts), size=len(pts))
        bx, by = PV.pooled([per[pts[i]][x] for i in idx]), PV.pooled([per[pts[i]][y] for i in idx])
        for k in keys:
            boot[k].append(bx[k] - by[k])
    out = {}
    for k in keys:
        out[k] = dict(point=float(px[k] - py[k]), ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))])
        if k in PV.RATES + PV.ERRORS:
            d = np.array([PV.pooled([per[p][x]])[k] - PV.pooled([per[p][y]])[k] for p in pts])
            out[k]['first_better'] = int((d > 0).sum() if k in PV.RATES else (d < 0).sum())
    out['volumes'] = len(pts)
    return out


def paired_mean(a, b, keys, seed=261208):
    rng = np.random.default_rng(seed)
    out = {}
    for k in keys:
        d = np.array([x[k] - y[k] for x, y in zip(a, b)], float)
        boot = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        out[k] = dict(point=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                      first_better=int((d > 0).sum()), volumes=len(d))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', action='append', help='NAME=PATH_WITH_{patient} or trexplorer:PKL (default: nnunet, dvg, trexplorer)')
    ap.add_argument('--trx', type=Path, default=TRX_PKL, help='dump with the GT target trees and the volume ids')
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    methods = parse_methods(a.method or DEFAULT)
    trx = pickle.loads(a.trx.read_bytes())
    patients = [f'{i:06d}' for i in trx['ids']]
    targets = dict(zip(patients, trx['targets']))
    trx_preds = dict(zip(patients, trx['preds']))
    if a.subjects:
        patients = patients[:a.subjects]
    for p in patients:
        fc = PP.frame_check(p, targets[p])
        if fc > 0.01:
            raise SystemExit(f'{p}: target points {fc:.3f} voxel from our GT copy: frames differ')
    docs = load_docs(methods, patients)
    names = list(methods)
    print(f'{len(patients)} validation volumes; methods {names}', flush=True)

    # points + branches (per volume, Trexplorer's own scorer)
    tg = [targets[p] for p in patients]
    pg = {m: ([trx_preds[p] for p in patients] if methods[m][0] == 'trexplorer' else [point_graph(docs[m][p], PP.PRIMARY) for p in patients])
          for m in names}
    dense_t = [PP.resample(g, PP.DENSE) for g in tg]
    res = dict(points={}, length={}, branches={}, topology_points={})
    for m in names:
        res['points'][m] = PP.scores(pg[m], tg, ND)
        lg = [PP.resample(g, PP.DENSE) for g in pg[m]] if methods[m][0] == 'trexplorer' else \
            [point_graph(docs[m][p], PP.DENSE) for p in patients]
        res['length'][m] = PP.scores(lg, dense_t, DUP)
        res['branches'][m] = [PB.score(x, t) for x, t in zip(pg[m], tg)]
        res['topology_points'][m] = [dict(zip(('betti0', 'betti1'), PP.topology(G))) for G in pg[m]]
        print(m, 'points', PP.mean(res['points'][m], ND), 'branches', {k: float(np.mean([r[k] for r in res['branches'][m]])) for k in PB.KEYS}, flush=True)

    # graph metrics (pooled)
    CTX.update(docs=docs)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    with mp.get_context('fork').Pool(max(1, min(workers, len(patients)))) as pool:
        out = pool.map(one, patients)
    per = {p: r for p, r, _ in out}
    infos = {p: i for p, _, i in out}
    keys = sorted(next(iter(per.values())))
    pooled = {k: PV.pooled([per[p][k] for p in patients]) for k in keys}

    # comparisons: every ordered pair (first listed - later listed)
    comp = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            c = dict(points=paired_mean(res['points'][x], res['points'][y], ND), length=paired_mean(res['length'][x], res['length'][y], DUP),
                     branches=paired_mean(res['branches'][x], res['branches'][y], PB.KEYS))
            for cv in CONV:
                for n in GTS:
                    c[f'graph|{cv}|{n}'] = paired_pooled(per, f'{x}|{cv}|{n}', f'{y}|{cv}|{n}')
            comp[f'{x} - {y}'] = c

    # reproduction checks
    checks = {}
    if 'trexplorer' in names and not a.subjects:
        sp = json.loads(SAVED['points'].read_text())['paper']['per_volume']['trexplorer']
        checks['trexplorer_points_equal_saved'] = bool(all(abs(x[k] - y[k]) < 1e-9 for x, y in zip(res['points']['trexplorer'], sp) for k in ND))
        if SAVED['branches'].exists():
            sb = json.loads(SAVED['branches'].read_text())['volumes']
            checks['trexplorer_branches_equal_saved'] = bool(all(r['trexplorer'][k] == x[k] for r, x in zip(sb, res['branches']['trexplorer'])
                                                                  for k in ('tp', 'fp', 'fn')))
        se = json.loads(SAVED['edges'].read_text())['per_volume']
        diffs = [(p, k, se[p]['trx_gtrule|gt2'][k], per[p]['trexplorer|gtrule|gt2'][k]) for p in patients
                 for k in se[p]['trx_gtrule|gt2'] if k != 'curve_check_mismatch' and se[p]['trx_gtrule|gt2'][k] != per[p]['trexplorer|gtrule|gt2'][k]]
        checks['trexplorer_gtrule_gt2_counts_equal_saved'] = not diffs
        checks['trexplorer_gtrule_gt2_differences'] = diffs[:20]
    if 'dvg' in names and SAVED['dvg_export'].exists():
        ref = {v['patient']: v['c']['export'] for v in json.loads(SAVED['dvg_export'].read_text())['per_volume'] if 'c' in v}
        diffs = [(p, k, ref[p][k], per[p]['dvg|as_is|gt2'][k]) for p in patients if p in ref for k in ref[p] if ref[p][k] != per[p]['dvg|as_is|gt2'][k]]
        checks['dvg_as_is_gt2_counts_equal_frozen_export'] = not diffs
        checks['dvg_as_is_gt2_differences'] = diffs[:20]
    print('checks', json.dumps(checks), flush=True)

    summary = {m: dict(points=PP.mean(res['points'][m], ND), length=PP.mean(res['length'][m], DUP),
                       branches={k: float(np.mean([r[k] for r in res['branches'][m]])) for k in PB.KEYS + ('pred_branches', 'gt_branches')},
                       **{f'graph|{cv}|{n}': pooled[f'{m}|{cv}|{n}'] for cv in CONV for n in GTS}) for m in names}
    doc = dict(created='2026-12-08', script='scripts/parse_volume_v2_compare_20261208.py', split='val', patients=patients,
               methods={m: [k, str(s)] for m, (k, s) in methods.items()}, checks=checks, summary=summary, comparisons=comp,
               per_volume=dict(points=res['points'], length=res['length'], branches=res['branches'], topology_points=res['topology_points'],
                               graph=per, info=infos),
               note='validation volumes only; Trexplorer gets the GT root; graph metrics pooled over volumes; points / branches '
                    'averaged over volumes; as_is = predictions untouched (headline), gtrule = GT 2 mm cleaning applied (sensitivity)')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + '\n')
    for m in names:
        s = summary[m]
        g = s['graph|as_is|gt2']
        print(f"{m:11s} points P/R/F1 {s['points']['precision']:.3f}/{s['points']['recall']:.3f}/{s['points']['f1']:.3f}  branch F1 "
              f"{s['branches']['f1']:.3f}  node F1 {g['node_f1']:.3f}  edge F1 {g['edge_f1']:.3f}  curve P/R/F1 {g['curve_precision']:.3f}/"
              f"{g['curve_recall']:.3f}/{g['curve_f1']:.3f}  |b0| {g['beta0_abs_error']:.1f} |b1| {g['beta1_abs_error']:.1f}  "
              f"(gtrule edge F1 {s['graph|gtrule|gt2']['edge_f1']:.3f})", flush=True)
    for name, c in comp.items():
        print(name, 'point F1', round(c['points']['f1']['point'], 4), [round(v, 4) for v in c['points']['f1']['ci95']],
              '| branch F1', round(c['branches']['f1']['point'], 4), [round(v, 4) for v in c['branches']['f1']['ci95']],
              '| edge F1', round(c['graph|as_is|gt2']['edge_f1']['point'], 4), [round(v, 4) for v in c['graph|as_is|gt2']['edge_f1']['ci95']],
              '| curve F1', round(c['graph|as_is|gt2']['curve_f1']['point'], 4), flush=True)
    print('wrote', a.out, flush=True)


if __name__ == '__main__':
    main()
