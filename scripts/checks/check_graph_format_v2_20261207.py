#!/usr/bin/env python3
"""Checks of the densevesselgraph/2 implementation (graph_format.py + vessel_graph_tool.py), 7 Dec 2026.

  a  round trips: /2 write -> read identical (.json, .json.gz, .jsonl); VesselGraph.to_doc identical; GraphML dense /
     straight export -> import identical topology / points; /1 IXI-simp2-000001 upgraded with its seg validates and its
     vtp (--lps) equals the /1 path's vtp (--image --lps), max point difference
  b  PARSE GT of validation subject 000273 imported from its source graph: validates; share of 0.5 mm samples inside the
     seg dilated by 1 voxel; polylines identical to audit_synthetic_mri_grid.SourceGraph; --simplify 2.0 import equals
     stitch_volume_20261112.volume_gt(.., 2.0)
  c  Trexplorer Super PARSE validation trees imported to /2, rebuilt into the scorer's Volume as
     parse_volume_edges_20261130.py builds them, re-scored: per-volume counts vs its saved JSON
  d  every exporter on a /2 file (bspline and polyline graphs); .mrk.json validated against Slicer's markups schema
     v1.0.3 (jsonschema); SWC import (BRAVA) and SWC export -> import round trip
usage (DenseVesselGraph root): check_graph_format_v2_20261207.py OUTDIR [--only a b c d]
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import graph_format as GF  # noqa: E402
import vessel_graph_tool as T  # noqa: E402

TOOL = str(ROOT / 'scripts/vessel_graph_tool.py')
SCR = Path(os.environ.get('SCRATCH', '/tmp'))
DS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
V1 = SCR / 'experiments/gnbm/stitching_20261112/spline_export_20261117/IXI-simp2/IXI-simp2-000001.json'
IXI_SEG = DS / 'IXI/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_20261105/seg/000001.nii.gz'
PARSE_SRC = DS / 'PARSE2022_dvg_20261123/sources'
TRX = SCR / 'experiments/graph-competitors/trexplorer-super/parse-ddp-r2-cache72-20261126/val_compare_L500.pkl'
EDGES_JSON = ROOT / 'experiments/parse_dvg_20261123/volume_edges_val_traced_unet_wide_long_r1128.json'
BRAVA_SWC = DS / 'Brava/swc_files/BH0039.CNG.swc'
BRAVA_IMG = DS / 'Brava/brains/BH0039.nii.gz'
SCHEMA = SCR / 'experiments/gnbm/graph_format_v2_20261207/markups-schema-v1.0.3.json'
R = {}


def tool(*args):
    p = subprocess.run([sys.executable, TOOL, *map(str, args)], capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    print(f"  $ vessel_graph_tool.py {' '.join(map(str, args))}\n    " + out.replace('\n', '\n    ')[:1500], flush=True)
    return p.returncode, out


def vtp_points(path):
    s = Path(path).read_text()
    a = s.index('Name="Points"')
    body = s[s.index('>', a) + 1:s.index('</DataArray>', a)]
    return np.asarray(body.split(), float).reshape(-1, 3)


def same_doc(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def roundtrip(doc, out, tag):
    res = {}
    for ext in ('.json', '.json.gz', '.jsonl', '.jsonl.gz'):
        p = out / f'rt-{tag}{ext}'
        GF.write_docs(p, [doc])
        res[ext] = same_doc(GF.read_docs(p)[0], doc)
    res['VesselGraph.to_doc'] = same_doc(T.VesselGraph.from_doc(doc).to_doc(), doc)
    return res


def graphml_roundtrip(doc, out, tag, spacing=1.0):
    g = T.VesselGraph.from_doc(doc)
    res = {}
    p = out / f'{tag}-dense.graphml'
    T.run('dense', g, p, argparse.Namespace(image=None, lps=False, spacing=spacing, per_edge=None))
    d2 = T.import_graphml(p)
    E, _ = GF.validate(d2)
    h = T.VesselGraph.from_doc(d2)
    topo = len(h.nodes) == len(g.nodes) and [(e.u, e.v) for e in h.edges] == [(e.u, e.v) for e in g.edges]
    dn = float(np.abs(h.nodes - g.nodes).max()) if len(g.nodes) else 0.0
    dp = 0.0
    if topo:
        for i, e in enumerate(h.edges):
            c = g.curve(i, spacing)
            if len(e.points) != len(c):
                dp = float('inf')
                break
            dp = max(dp, float(np.abs(e.points - c).max()))
    res['dense'] = dict(validate_errors=len(E), same_topology=topo, max_node_diff_mm=dn, max_point_diff_mm=dp,
                        nodes=len(h.nodes), edges=len(h.edges))
    p = out / f'{tag}-straight.graphml'
    T.run('straight', g, p, argparse.Namespace(image=None, lps=False, spacing=spacing, per_edge=None))
    d3 = T.import_graphml(p)
    h = T.VesselGraph.from_doc(d3)
    pairs = sorted(tuple(sorted((e.u, e.v))) for e in g.edges)
    distinct = len(set(pairs)) == len(pairs)
    res['straight'] = dict(validate_errors=len(GF.validate(d3)[0]), same_nodes=bool(len(h.nodes) == len(g.nodes) and np.array_equal(h.nodes, g.nodes)),
                           same_edges=[(e.u, e.v) for e in h.edges] == [(e.u, e.v) for e in g.edges],
                           note=None if distinct else 'parallel edges collapse in a simple GraphML graph')
    return res


# ------------------------------------------------------------------------------------------------ a
def check_a(out):
    print('== a: round trips, /1 upgrade', flush=True)
    rc, msg = tool('upgrade', V1, '--image', IXI_SEG, '--out', out / 'ixi-000001.json')
    doc = GF.read_docs(out / 'ixi-000001.json')[0]
    E, W = GF.validate(doc)
    rc_v, _ = tool('validate', out / 'ixi-000001.json')
    tool('vtp', out / 'ixi-000001.json', '--lps', '--out', out / 'ixi-v2-lps.vtp')
    tool('vtp', V1, '--image', IXI_SEG, '--lps', '--out', out / 'ixi-v1-lps.vtp')
    a, b = vtp_points(out / 'ixi-v2-lps.vtp'), vtp_points(out / 'ixi-v1-lps.vtp')
    r = dict(upgrade_rc=rc, validate_errors=len(E), validate_warnings=len(W), validate_rc=rc_v,
             vtp_points=[len(a), len(b)], vtp_max_point_diff_mm=float(np.abs(a - b).max()) if a.shape == b.shape else None,
             roundtrip=roundtrip(doc, out, 'ixi'), graphml=graphml_roundtrip(doc, out, 'ixi'))
    # bad documents must fail
    bad = json.loads(json.dumps(doc))
    bad['edges'][0]['geometry']['knots'] = bad['edges'][0]['geometry']['knots'][:-1]
    bad['nodes'][0]['kind'] = 'junction' if bad['nodes'][0]['kind'] != 'junction' else 'end'
    bad['nodes'][1]['id'] = 7
    GF.write_docs(out / 'bad.json', bad)
    rc_bad, msg_bad = tool('validate', out / 'bad.json')
    r['corrupted_doc'] = dict(validate_rc=rc_bad, errors=len(GF.validate(bad)[0]))
    R['a'] = r
    print('a:', json.dumps(r, indent=1), flush=True)


# ------------------------------------------------------------------------------------------------ b
def check_b(out):
    print('== b: PARSE GT 000273', flush=True)
    import nibabel as nib
    from scipy.ndimage import binary_dilation
    src = PARSE_SRC / 'graphs/adaptive/000273'
    seg_path = PARSE_SRC / 'seg/000273.nii.gz'
    t0 = time.time()
    rc, _ = tool('import-source', src, '--dataset', 'PARSE-simp2', '--out', out / 'parse-gt-000273.json')
    doc = GF.read_docs(out / 'parse-gt-000273.json')[0]
    E, W = GF.validate(doc)
    rc_v, _ = tool('validate', out / 'parse-gt-000273.json')
    g = T.VesselGraph.from_doc(doc)
    pts = np.concatenate([g.nodes] + [g.curve(i, 0.5) for i in range(len(g.edges))])
    img = nib.load(str(seg_path))
    seg = np.asarray(img.dataobj) > 0
    aff = np.asarray(img.affine, float)
    vox = np.rint(pts @ np.linalg.inv(aff)[:3, :3].T + np.linalg.inv(aff)[:3, 3]).astype(int)
    inside = np.all((vox >= 0) & (vox < seg.shape), axis=1)
    res = {}
    for name, st in (('ball1_6conn', T._ball(1)), ('cube3', np.ones((3, 3, 3), bool)), ('none', None)):
        m = seg if st is None else binary_dilation(seg, st)
        ok = np.zeros(len(vox), bool)
        ok[inside] = m[tuple(vox[inside].T)]
        res[name] = float(ok.mean())
    # identical to SourceGraph's polylines
    from scripts.audit_synthetic_mri_grid import SourceGraph
    sg = SourceGraph.from_directory(src)
    same_nodes = np.allclose(g.nodes, sg.node_positions, atol=0, rtol=0)
    poly_diff = max(float(np.abs(np.asarray(e.points) - p).max()) if len(e.points) == len(p) else float('inf')
                    for e, p in zip(g.edges, sg.edge_polylines))
    radii = sum(e.radii is not None for e in g.edges)
    # the scorer's 2 mm GT
    rc2, _ = tool('import-source', src, '--simplify', '2.0', '--out', out / 'parse-gt2-000273.json')
    d2 = GF.read_docs(out / 'parse-gt2-000273.json')[0]
    import stitch_volume_20261112 as S
    (gn, ge), A = S.volume_gt(PARSE_SRC, '000273', 2.0)
    t = aff[:3, 3]
    h = T.VesselGraph.from_doc(d2)
    same2 = len(h.nodes) == len(gn) and len(h.edges) == len(ge) and [(e.u, e.v) for e in h.edges] == [(a, b) for a, b, _ in ge]
    d2max = max([float(np.abs(h.nodes - (gn + t)).max())] + [float(np.abs(e.points - (np.asarray(p) + t)).max()) for e, (_, _, p) in zip(h.edges, ge)]) if same2 else None
    R['b'] = dict(import_rc=rc, validate_errors=len(E), validate_warnings=len(W), warnings=W[:3], validate_rc=rc_v,
                  nodes=len(g.nodes), edges=len(g.edges), edges_with_radii=radii, samples=len(pts), inside_seg=res,
                  roundtrip=roundtrip(doc, out, 'parse-gt'), graphml=graphml_roundtrip(doc, out, 'parse-gt'),
                  same_nodes_as_SourceGraph=bool(same_nodes), max_polyline_diff_vs_SourceGraph_mm=poly_diff,
                  gt2=dict(import_rc=rc2, validate_errors=len(GF.validate(d2)[0]), nodes=len(h.nodes), edges=len(h.edges),
                           same_as_volume_gt=same2, max_diff_mm=d2max), seconds=time.time() - t0)
    print('b:', json.dumps(R['b'], indent=1), flush=True)


# ------------------------------------------------------------------------------------------------ c
CTX = {}


def _one_c(patient):
    import parse_volume_edges_20261130 as PV
    import stitch_volume_20261112 as S
    from simplify_graph_caches_20261110 import simplify
    doc = CTX['docs'][patient]
    g, A, full = S.volume_gt_dense(CTX['source_root'], patient)
    gt = dict(orig=g.graph())
    simplify(g, PV.SCALE)
    gt['gt2'] = g.graph()
    t = np.asarray(doc['affine'], float)[:3, 3]
    preds = {}
    for name, protect, clean in PV.TRX:
        v = S.Volume()
        ids = [v.add(np.asarray(n['xyz'], float) - t, boundary=protect) for n in doc['nodes']]
        for e in doc['edges']:
            p = np.asarray(e['geometry']['points'], float) - t
            v.chain(ids[e['u']], list(p[1:-1]), ids[e['v']])
        if clean:
            simplify(v, PV.SCALE)
        preds[name] = v.graph()
    s = {f'{m}|gt2': S.score(p, gt['gt2']) for m, p in preds.items()}
    s['trx_raw|orig'] = S.score(preds['trx_raw'], gt['orig'])
    lines = {m: PV.branch_polylines(p) for m, p in preds.items()}
    lines.update({f'gt:{n}': PV.branch_polylines(v) for n, v in gt.items()})
    pts = {k: PV.samples(v) for k, v in lines.items()}
    rng = np.random.default_rng(int(patient))
    for key in s:
        m, n = key.split('|')
        s[key].update(PV.curve_counts(lines[m], pts[m], lines[f'gt:{n}'], pts[f'gt:{n}'], rng))
    return patient, {k: {q: int(x) for q, x in r.items()} for k, r in s.items()}


def check_c(out):
    print('== c: Trexplorer import fidelity', flush=True)
    import stitch_volume_20261112 as S
    ref = json.loads(EDGES_JSON.read_text())
    plan = json.loads(S.PLAN.read_text())['datasets'][ref['entry']]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    source_root = Path(json.loads((original / 'generation_config.json').read_text())['source_root'])
    rc, _ = tool('import-trexplorer', TRX, '--all', '--source-root', source_root, '--dataset', 'PARSE-simp2', '--out', out / 'trexplorer-val.jsonl.gz')
    docs = {d['subject']: d for d in GF.read_docs(out / 'trexplorer-val.jsonl.gz')}
    val = {p: GF.validate(d) for p, d in docs.items()}
    CTX.update(docs=docs, source_root=source_root)
    workers = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    with mp.get_context('fork').Pool(min(workers, len(docs))) as pool:
        res = dict(pool.map(_one_c, sorted(docs)))
    per, diffs = {}, []
    for p, s in res.items():
        for key, row in s.items():
            old = ref['per_volume'][p][key]
            d = {k: (old[k], row[k]) for k in row if k != 'curve_check_mismatch' and old.get(k) != row[k]}
            f1 = lambda r: (2 * r['node_tp'] / max(1, r['nodes'] + r['gt_nodes']), 2 * r['edge_tp'] / max(1, r['edges'] + r['gt_edges']))  # noqa: E731
            per.setdefault(p, {})[key] = dict(node_f1_edge_f1_saved=f1(old), node_f1_edge_f1_here=f1(row), identical_counts=not d)
            if d:
                diffs.append(dict(patient=p, key=key, diff=d))
    R['c'] = dict(import_rc=rc, validate={p: [len(e), len(w)] for p, (e, w) in val.items()},
                  nodes_edges={p: [len(d['nodes']), len(d['edges'])] for p, d in docs.items()},
                  all_counts_identical=not diffs, differences=diffs, per_volume=per)
    print('c:', json.dumps({k: v for k, v in R['c'].items() if k != 'per_volume'}, indent=1), flush=True)
    for p in sorted(per):
        print(' ', p, ' '.join(f"{k}: F1 n/e saved {v['node_f1_edge_f1_saved'][0]:.4f}/{v['node_f1_edge_f1_saved'][1]:.4f} "
                                 f"here {v['node_f1_edge_f1_here'][0]:.4f}/{v['node_f1_edge_f1_here'][1]:.4f}" for k, v in per[p].items()), flush=True)


# ------------------------------------------------------------------------------------------------ d
def check_d(out):
    print('== d: exporters', flush=True)
    res = {}
    for tag, src in (('bspline', out / 'ixi-000001.json'), ('polyline', out / 'parse-gt-000273.json')):
        if not src.exists():
            continue
        r = {}
        for args in (['info'], ['vtp', '--out', f'{tag}.vtp'], ['vtp', '--lps', '--out', f'{tag}-lps.vtp'],
                     ['markups', '--out', f'{tag}-edges.mrk.json'], ['markups', '--group', 'branch', '--spacing', '1', '--out', f'{tag}-branches.mrk.json'],
                     ['mask', '--out', f'{tag}-centreline.nii.gz'], ['mask', '--dilate', '1', '--out', f'{tag}-dilate1.nii.gz'],
                     ['mask', '--tube', '--default-radius', '0.5', '--out', f'{tag}-tube.nii.gz'],
                     ['dense', '--spacing', '1', '--out', f'{tag}-dense.json'], ['dense', '--spacing', '1', '--out', f'{tag}-dense.graphml'],
                     ['dense', '--spacing', '1', '--out', f'{tag}-dense.npz'], ['dense', '--spacing', '1', '--out', f'{tag}-dense.vtp'],
                     ['straight', '--out', f'{tag}-straight.json'], ['straight', '--out', f'{tag}-straight.graphml'], ['straight', '--out', f'{tag}-straight.vtp'],
                     ['features', '--out', f'{tag}-edges.csv'], ['csv', '--out', f'{tag}-tables.csv'],
                     ['swc', '--spacing', '1', '--out', f'{tag}.swc'], ['html', '--out', f'{tag}.html']):
            args = [args[0], src] + [str(out / x) if x.endswith(('.vtp', '.json', '.graphml', '.npz', '.csv', '.swc', '.html', '.nii.gz')) else x for x in args[1:]]
            rc, msg = tool(*args)
            r[' '.join(map(str, [args[0]] + args[2:-1] + ([Path(args[-1]).name] if len(args) > 2 else [])))] = rc
        # markups schema
        try:
            import jsonschema
            schema = json.loads(SCHEMA.read_text())
            for f in (f'{tag}-edges.mrk.json', f'{tag}-branches.mrk.json'):
                m = json.loads((out / f).read_text())
                jsonschema.validate(m, schema)
                r[f'{f} schema'] = f"valid ({len(m['markups'])} curves, {sum(len(x['controlPoints']) for x in m['markups'])} control points)"
        except Exception as err:  # noqa: BLE001
            r['markups schema'] = f'FAILED: {err}'[:400]
        # mask sanity: nifti affine = graph affine
        import nibabel as nib
        doc = GF.read_docs(src)[0]
        img = nib.load(str(out / f'{tag}-tube.nii.gz'))
        r['mask affine == graph affine'] = bool(np.allclose(img.affine, doc['affine']))
        r['mask shape == grid_shape'] = list(img.shape) == doc['grid_shape']
        r['voxels centreline/dilate1/tube'] = [int(np.asarray(nib.load(str(out / f'{tag}-{k}.nii.gz')).dataobj).sum()) for k in ('centreline', 'dilate1', 'tube')]
        res[tag] = r
    # SWC: BRAVA import (brava frame) and export -> import round trip on a tree
    rc, _ = tool('import-swc', BRAVA_SWC, '--swc-frame', 'brava', '--image', BRAVA_IMG, '--dataset', 'BRAVA', '--out', out / 'brava-BH0039.json')
    d = GF.read_docs(out / 'brava-BH0039.json')[0]
    g = T.VesselGraph.from_doc(d)
    import nibabel as nib
    from scipy.ndimage import binary_dilation
    mask_path = DS / 'Brava/mask_hull/sub-BH0039_space-MRA_desc-brain_mask.nii.gz'
    inside = None
    if mask_path.exists():
        img = nib.load(str(mask_path))
        m = binary_dilation(np.asarray(img.dataobj) > 0, T._ball(1))
        pts = np.concatenate([g.curve(i, 0.5) for i in range(len(g.edges))])
        vox = np.rint(pts @ np.linalg.inv(img.affine)[:3, :3].T + np.linalg.inv(img.affine)[:3, 3]).astype(int)
        ok = np.all((vox >= 0) & (vox < m.shape), axis=1)
        hit = np.zeros(len(vox), bool)
        hit[ok] = m[tuple(vox[ok].T)]
        inside = float(hit.mean())
    T.write_swc(g, out / 'brava-BH0039-export.swc', spacing=1e9)  # spacing > any edge: each edge written as its two ends
    d_back = T.import_swc(out / 'brava-BH0039-export.swc')
    gb = T.VesselGraph.from_doc(d_back)
    swc_rt = dict(nodes=[len(g.nodes), len(gb.nodes)], edges=[len(g.edges), len(gb.edges)],
                  max_node_diff_mm=float(np.abs(np.sort(gb.nodes, axis=0) - np.sort(g.nodes, axis=0)).max()) if len(gb.nodes) == len(g.nodes) else None)
    cut = T.write_swc(T.VesselGraph.from_doc(GF.read_docs(out / 'ixi-000001.json')[0]), out / 'ixi-loops.swc', 1.0) if (out / 'ixi-000001.json').exists() else None
    res['swc'] = dict(brava_import_rc=rc, brava_validate=[len(x) for x in GF.validate(d)], brava_nodes_edges=[len(g.nodes), len(g.edges)],
                      brava_edges_with_radii=sum(e.radii is not None for e in g.edges), brava_share_in_brain_mask_dil1=inside,
                      export_import_roundtrip=swc_rt, ixi_loops_cut=cut)
    R['d'] = res
    print('d:', json.dumps(res, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--only', nargs='*', default=['a', 'b', 'c', 'd'])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for k in a.only:
        dict(a=check_a, b=check_b, c=check_c, d=check_d)[k](a.out)
    p = a.out / f"results-{'-'.join(a.only)}.json"
    p.write_text(json.dumps(R, indent=1, default=str) + '\n')
    print('wrote', p)


if __name__ == '__main__':
    main()
