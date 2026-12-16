#!/usr/bin/env python3
"""Why is fuse-and-decode's centreline recall lower than the current pipeline's on IXI? (3 Dec 2026, CPU, validation,
diagnostic; user: "Why the centerline recall is lower?")

Per validation volume, GT centreline samples (0.5 mm, the scorer's GT) are "covered" by a graph when a predicted curve
sample lies within 1.5 mm (stitch_volume_20261112.score). Graphs, at the frozen / logged points:
  fd        fuse-and-decode as frozen: traced pairs with P(edge) >= 0.80, node threshold 0.30, 2 mm cleaning;
  fd_knn    the same plus the untraced 16-NN fallback pairs with P(edge) >= 0.80 (what traced-only drops);
  fd_all    every traced candidate the decoder saved (P(edge) >= 0.05): what the edge head's threshold drops;
  current   the current pipeline (per-patch decoding stitched, 0.35 / 0.85), from the adopted run's validation rows.
For GT samples covered by current but not by fd ("lost"), and the reverse ("gained"): the share covered by fd_knn /
fd_all, the averaged centreline probability there (max over 3^3 voxels; < 0.5 = no tracing mask), whether the sample is
on a GT terminal edge, and its distance to the nearest fd node.
usage: ixi_centreline_loss_20261203.py --d1 DIR --rows DIR --out JSON [--entry IXI-simp2] [--node-t 0.3 --edge-t 0.8 --cur 0.35 0.85]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from d1_terminal_headroom_20261203 import degrees  # noqa: E402

CTX = {}
NB3 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


def samples(edges, step=0.5):
    return np.concatenate([S.densify(np.asarray(pl, float), step) for _, _, pl in edges]) if edges else np.zeros((0, 3))


def covered(gs, edges):
    ps = samples(edges)
    return (cKDTree(ps).query(gs)[0] <= 1.5) if len(ps) else np.zeros(len(gs), bool)


def one(patient):
    a = CTX['a']
    (gn, ge), _, A = M.gt_of(patient)
    gn = np.asarray(gn, float).reshape(-1, 3)
    gdeg = degrees(len(gn), ge)
    gs_list, term = [], []
    for x, y, pl in ge:
        s = S.densify(np.asarray(pl, float), 0.5)
        gs_list.append(s)
        term.append(np.full(len(s), min(gdeg[x], gdeg[y]) == 1))
    gs, term = np.concatenate(gs_list), np.concatenate(term)
    fd_n, fd = M.graph_d1(a.d1, patient, a.node_t, a.edge_t, {}, traced_only=True)
    _, fd_knn = M.graph_d1(a.d1, patient, a.node_t, a.edge_t, {}, traced_only=False)
    _, fd_all = M.graph_d1(a.d1, patient, a.node_t, 0.05, {}, traced_only=True)
    _, cur = M.graph_baseline(a.rows, patient, a.cur[0], a.cur[1], {})
    cov = {k: covered(gs, e) for k, e in (('fd', fd), ('fd_knn', fd_knn), ('fd_all', fd_all), ('current', cur))}
    with np.load(a.d1 / f'{patient}-centreline.npz') as z:
        prob = z['prob_u8']
    idx = np.rint(gs @ np.linalg.inv(np.asarray(A, float)).T).astype(int)[:, None, :] + NB3[None]
    ok = np.all((idx >= 0) & (idx < np.asarray(prob.shape)), axis=-1)
    pv = np.zeros(idx.shape[:2])
    pv[ok] = prob[idx[ok][:, 0], idx[ok][:, 1], idx[ok][:, 2]]
    pmax = pv.max(1) / 255.0
    fd_n = np.asarray(fd_n, float).reshape(-1, 3)
    dnode = cKDTree(fd_n).query(gs)[0] if len(fd_n) else np.full(len(gs), np.inf)
    out = Counter(n=len(gs), **{f'cov_{k}': int(v.sum()) for k, v in cov.items()})
    for name, sel in (('lost', cov['current'] & ~cov['fd']), ('gained', cov['fd'] & ~cov['current'])):
        out[f'{name}'] = int(sel.sum())
        out[f'{name}|covered by fd_knn'] = int((sel & cov['fd_knn']).sum())
        out[f'{name}|covered by fd_all'] = int((sel & cov['fd_all']).sum())
        out[f'{name}|map < 0.5'] = int((sel & (pmax < 0.5)).sum())
        out[f'{name}|terminal GT edge'] = int((sel & term).sum())
        out[f'{name}|fd node within 3 mm'] = int((sel & (dnode <= 3)).sum())
        out[f'{name}|fd node > 6 mm'] = int((sel & (dnode > 6)).sum())
    out['all|map < 0.5'] = int((pmax < 0.5).sum())
    out['all|terminal GT edge'] = int(term.sum())
    print(patient, dict(out), flush=True)
    return patient, dict(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d1', type=Path, required=True)
    ap.add_argument('--rows', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='IXI-simp2')
    ap.add_argument('--node-t', type=float, default=0.3)
    ap.add_argument('--edge-t', type=float, default=0.8)
    ap.add_argument('--cur', type=float, nargs=2, default=[0.35, 0.85])
    a = ap.parse_args()
    a.node_t, a.edge_t = round(a.node_t, 4), round(a.edge_t, 4)
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']),
                 meta={str(a.rows): S.load_meta(a.rows / 'overlap')})
    CTX['a'] = a
    pts = sorted(M.CTX['meta'][str(a.rows)])
    with mp.get_context('fork').Pool(min(len(pts), int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))) as pool:
        per = dict(pool.map(one, pts, chunksize=1))
    tot = Counter()
    for v in per.values():
        tot.update(v)
    n = tot['n']
    res = {f'recall {k}': round(tot[f'cov_{k}'] / n, 4) for k in ('fd', 'fd_knn', 'fd_all', 'current')}
    for name in ('lost', 'gained'):
        m = max(tot[name], 1)
        res[f'{name} (share of GT)'] = round(tot[name] / n, 4)
        res[name] = {k.split('|')[1]: round(v / m, 4) for k, v in tot.items() if k.startswith(f'{name}|')}
    res['all GT'] = {k.split('|')[1]: round(v / n, 4) for k, v in tot.items() if k.startswith('all|')}
    a.out.write_text(json.dumps(dict(definition=__doc__, patients=pts, summary=res, total=dict(tot), per_volume=per), indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    main()
