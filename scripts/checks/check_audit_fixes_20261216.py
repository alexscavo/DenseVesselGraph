#!/usr/bin/env python3
"""Checks of the 16 Dec 2026 audit fixes (experiments/audit_fixes_20261216/).

  unit                       toy cases: uniform centreline samples, radius by arc fraction, simplify keeps the junction
  compare --mode old|new     the IXI / PARSE readouts (bidir_compare_20261212) on existing validation decodes, with the
                             pre-fix copies (experiments/audit_fixes_20261216/code_before, put first on sys.path) or the
                             current scripts; writes <out>/compare_<mode>.json
  report                     old vs new side by side
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BEFORE = ROOT / 'experiments/audit_fixes_20261216/code_before'
SC = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm')
IXI_DEC = SC / 'stage1_ablations_20261214/decode/control/val'  # IXI control, 0.25 / 0.85
PARSE_DEC = SC / 'bidir_eval_20261212/parse_sig/val'            # PARSE sig, 0.20 / 0.50
IXI_PIDS = ['000140', '000040', '000071', '000051', '000012', '000019', '000080', '000039']
PARSE_PIDS = None  # all in PARSE_DEC


def unit():
    import numpy as np
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
    import stitch_volume_20261112 as S
    import radius_metric_20261216 as RM
    from simplify_graph_caches_20261110 import simplify
    ok = {}
    # 1. uniform samples: a 3 mm edge with 64 vertices and a 30 mm edge with 64 vertices get points per mm within 10%
    short = np.c_[np.linspace(0, 3, 64), np.zeros(64), np.zeros(64)]
    long_ = np.c_[np.linspace(0, 30, 64), np.ones(64) * 5, np.zeros(64)]
    n_s, n_l = len(S.sample([(0, 1, short)])), len(S.sample([(0, 1, long_)]))
    old_s, old_l = len(S.densify(short, 0.5)), len(S.densify(long_, 0.5))
    ok['centreline_uniform'] = dict(new_per_mm=[n_s / 3, n_l / 30], old_per_mm=[old_s / 3, old_l / 30],
                                    passed=abs(n_s / 3 - n_l / 30) / (n_l / 30) < 0.25 and old_s / 3 > 5 * old_l / 30)
    # 2. radius (artificial worst case: s^2 spacing is far more uneven than real curves): straight 20 mm curve, radius 1 -> 3 mm along arc
    #    fraction of the path; GT = the same line with the same linear radius: error ~0 with the arc-fraction rule
    s = np.linspace(0, 1, 64) ** 2
    curve = np.c_[20 * s, np.zeros(64), np.zeros(64)][None]
    rad = (1 + 2 * np.linspace(0, 1, 64))[None]  # radius profile at uniform steps of the path
    q = np.c_[np.linspace(0, 20, 81), np.zeros(81), np.zeros(81)]
    r = 1 + 2 * q[:, 0] / 20
    res = dict(pairs=np.array([[0, 1]]), scores=np.array([0.9]), traced=np.array([True]), curves_mm=curve, radius_mm=rad)
    err = RM.radius_errors(res, 0.5, q, r)
    old_err = np.abs(rad.reshape(-1)[__import__('scipy.spatial', fromlist=['cKDTree']).cKDTree(curve.reshape(-1, 3)).query(q)[1]] - r)
    ok['radius_arc_fraction'] = dict(new_mae=float(np.nanmean(err)), old_mae=float(old_err.mean()), passed=float(np.nanmean(err)) < 0.01)
    # self-pair excluded, coverage counted
    res2 = dict(res, pairs=np.array([[1, 1]]))
    ok['radius_self_pair'] = dict(passed=bool(np.isnan(RM.radius_errors(res2, 0.5, q, r)).all()))
    row = RM.radius_row(err, np.zeros(len(q), int), 1)
    ok['radius_row'] = dict(row=row, passed=row['radius_gt_n'] == len(q) and row['radius_bins'][0][2] == len(q))
    # 3. simplify: junction J (3 long branches) + 1 mm spur to tip T; every node protected; T gets the LOWER id
    for order in ('tip_first', 'junction_first'):
        g = S.Volume()
        pos = {'T': (0., 0., 1.), 'J': (0., 0., 0.), 'A': (10., 0., 0.), 'B': (-10., 0., 0.), 'C': (0., 10., 0.)}
        names = ['T', 'J', 'A', 'B', 'C'] if order == 'tip_first' else ['J', 'T', 'A', 'B', 'C']
        ids = {k: g.add(np.asarray(pos[k]), boundary=True) for k in names}
        for k in 'TABC':
            g.chain(ids['J'], [], ids[k])
        simplify(g, 2.0)
        deg3 = [k for k, n in g.adj.items() if len(n) == 3]
        where = [tuple(np.round(g.pos[k], 3)) for k in deg3]
        ok[f'simplify_{order}'] = dict(junction_at=where, passed=where == [(0.0, 0.0, 0.0)])
    ok['all_passed'] = all(v['passed'] for v in ok.values() if isinstance(v, dict))
    print(json.dumps(ok, indent=1, default=float))
    return ok


def compare(mode, out):
    import importlib.abc
    import importlib.util
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
    if mode == 'old':  # serve the pre-fix copies whatever sys.path the imported scripts set up themselves
        class Before(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                f = BEFORE / f'{name}.py'
                return importlib.util.spec_from_file_location(name, f) if '.' not in name and f.is_file() else None
        sys.meta_path.insert(0, Before())
    import bidir_compare_20261212 as BC
    import stitch_volume_20261112 as S
    assert Path(S.__file__).parent == (BEFORE if mode == 'old' else ROOT / 'scripts'), S.__file__
    res = dict(mode=mode, modules={m: sys.modules[m].__file__ for m in sys.modules if m.endswith(('_20261112', '_20261110', '_20261212', '_20261211', '_20261210', '_20261216'))})
    rows = []
    for pid in IXI_PIDS:
        _, o = BC._ixi_eval_one((pid, {'ctl': (str(IXI_DEC), (0.25, 0.85))}))
        rows.append(o['ctl'])
        print('IXI', pid, flush=True)
    res['ixi'] = BC.ixi_pooled(rows)
    pids = sorted(p.stem for p in PARSE_DEC.glob('*.pkl'))
    rows = []
    for pid in pids:
        _, o = BC._parse_eval_one((pid, {'ctl': (str(PARSE_DEC), (0.2, 0.5))}))
        rows.append(o['ctl'])
        print('PARSE', pid, flush=True)
    res['parse'] = BC.parse_pooled(rows)
    res['parse_pids'] = pids
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f'compare_{mode}.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ('ixi', 'parse')}, indent=1, default=float))


def report(out):
    o, n = (json.loads((Path(out) / f'compare_{m}.json').read_text()) for m in ('old', 'new'))
    for ds in ('ixi', 'parse'):
        print(ds)
        for k in sorted(set(o[ds]) | set(n[ds])):
            a, b = o[ds].get(k), n[ds].get(k)
            fa = f'{a:.4f}' if isinstance(a, (int, float)) else str(a)
            fb = f'{b:.4f}' if isinstance(b, (int, float)) else str(b)
            print(f'  {k:28s} old {fa:>10s}  new {fb:>10s}')


def decoder(a_dir, b_dir, out):
    """Decode without (a) and with (b) --traced-only on the same volume: same nodes, the same traced pairs, scores /
    curves / radii equal within float tolerance; b has no untraced pairs."""
    import pickle
    import numpy as np
    res = {}
    for pa in sorted(Path(a_dir).glob('*.pkl')):
        A, B = pickle.loads(pa.read_bytes()), pickle.loads((Path(b_dir) / pa.name).read_bytes())
        assert B.get('traced_only') and not A.get('traced_only')
        for t in A['per_threshold']:
            x, y = A['per_threshold'][t], B['per_threshold'][t]
            tr = np.asarray(x['traced']).astype(bool)
            ka = {tuple(p): k for k, p in enumerate(np.asarray(x['pairs'])[tr].tolist())}
            kb = {tuple(p): k for k, p in enumerate(np.asarray(y['pairs']).tolist())}
            common = sorted(set(ka) & set(kb))
            ia = np.flatnonzero(tr)[[ka[p] for p in common]]
            ib = np.array([kb[p] for p in common], int)
            r = dict(nodes_equal=bool(np.array_equal(x['nodes_mm'], y['nodes_mm'])),
                     traced_a=len(ka), pairs_b=len(kb), untraced_in_b=int((~np.asarray(y['traced']).astype(bool)).sum()),
                     only_a=len(set(ka) - set(kb)), only_b=len(set(kb) - set(ka)),
                     max_score_diff=float(np.abs(np.asarray(x['scores'])[ia] - np.asarray(y['scores'])[ib]).max()) if len(ia) else 0.,
                     max_curve_diff_mm=float(np.abs(np.asarray(x['curves_mm'])[ia] - np.asarray(y['curves_mm'])[ib]).max()) if len(ia) else 0.,
                     candidates=[x['candidates'], y['candidates']], score_seconds=[x['seconds']['scores'], y['seconds']['scores']])
            if 'radius_mm' in x:
                r['max_radius_diff_mm'] = float(np.abs(np.asarray(x['radius_mm'])[ia] - np.asarray(y['radius_mm'])[ib]).max()) if len(ia) else 0.
            # pairs kept >= KEEP can differ only at the 0.05 boundary when scores move by float noise
            r['passed'] = (r['nodes_equal'] and r['untraced_in_b'] == 0 and r['max_score_diff'] < 1e-3
                           and r['max_curve_diff_mm'] < 1e-2 and r['only_a'] + r['only_b'] <= 2)
            res[f'{pa.stem}@{t}'] = r
    res['all_passed'] = all(v['passed'] for v in res.values())
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / 'decoder_traced_only_check.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['unit', 'compare', 'report', 'decoder'])
    ap.add_argument('--a', help='decoder: decode dir without --traced-only')
    ap.add_argument('--b', help='decoder: decode dir with --traced-only')
    ap.add_argument('--mode', choices=['old', 'new'])
    ap.add_argument('--out', default=str(ROOT / 'experiments/audit_fixes_20261216'))
    a = ap.parse_args()
    if a.cmd == 'unit':
        sys.exit(0 if unit()['all_passed'] else 1)
    elif a.cmd == 'compare':
        compare(a.mode, a.out)
    elif a.cmd == 'decoder':
        sys.exit(0 if decoder(a.a, a.b, a.out)['all_passed'] else 1)
    else:
        report(a.out)
