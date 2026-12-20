#!/usr/bin/env python3
"""Paired comparison of every finished configuration with the locked recipe (config 0), round 1 of the tuning search
(20 Dec 2026). Each configuration at its own validation operating point (summary JSON of hparam_search collect); pooled
Edge / Node F1 and centreline recall over the validation volumes, bootstrap over volumes (4000, seed 261220), same
resamples for every configuration. Single seed per configuration; operating points and scores share the validation set.
Also: how often each configuration ranks first over the resamples.
usage: hparam_paired_20261220.py --tasks JSON --summary JSON --out JSON [--workers 37]"""
import argparse, json, multiprocessing as mp, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import hparam_search_20261216 as H
import stitch_select_20261202 as M
import stitch_volume_20261112 as S
KEYS = ('edge_f1', 'edge_precision', 'edge_recall', 'node_f1', 'centreline_recall', 'centreline_precision')


def volume(job):
    e, src, pid, arms = job
    M.CTX['source_root'] = src
    gt = M.gt_of(pid)[0]
    return e, pid, {c: {k: int(v) for k, v in S.score(M.graph_d1(Path(d), pid, t, p, {}, traced_only=True), gt).items()} for c, d, t, p in arms}


def main():
    ap = argparse.ArgumentParser()
    for k in ('tasks', 'summary', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--workers', type=int, default=37)
    a = ap.parse_args()
    E, T, R = H.entries(), json.loads(Path(a.tasks).read_text())['tasks'], json.loads(Path(a.summary).read_text())['entries']
    jobs = []
    for e, r in R.items():
        dirs = {t['config']: Path(t['decode_dir']) / 'val' for t in T if t['entry'] == e}
        arms = [(x['config'], str(dirs[x['config']]), *x['point']) for x in r['ranking']]
        jobs += [(e, E[e]['source'], p.stem, arms) for p in sorted(dirs[0].glob('*.pkl'))]
    rows = {e: {} for e in R}
    with mp.get_context('fork').Pool(a.workers) as pool:
        for e, pid, res in pool.imap_unordered(volume, jobs):
            rows[e][pid] = res
            print('scored', e, pid, flush=True)
    out = {}
    for e, per in rows.items():
        pids, rng = sorted(per), np.random.default_rng(261220)
        cfg = [x['config'] for x in R[e]['ranking']]
        pt = {c: S.pooled([per[p][c] for p in pids]) for c in cfg}
        for x in R[e]['ranking']:
            assert abs(pt[x['config']]['edge_f1'] - x['edge_f1']) < 1e-9, (e, x['config'], 'does not reproduce the ranking')
        ix = [rng.integers(len(pids), size=len(pids)) for _ in range(4000)]
        B = {c: [S.pooled([per[pids[i]][c] for i in s]) for s in ix] for c in cfg}
        first = np.argmax([[b['edge_f1'] for b in B[c]] for c in cfg], 0)
        out[e] = dict(volumes=len(pids), configs={c: dict(
            point=dict((k, float(pt[c][k])) for k in KEYS), share_first=float((first == i).mean()),
            vs_locked={k: dict(diff=float(pt[c][k] - pt[0][k]), ci95=[float(v) for v in np.percentile([x[k] - y[k] for x, y in zip(B[c], B[0])], (2.5, 97.5))]) for k in KEYS})
            for i, c in enumerate(cfg)}, per_volume=per)
        print(f'== {e} ({len(pids)} volumes), Edge F1 vs locked recipe')
        for c in cfg:
            d = out[e]['configs'][c]; v = d['vs_locked']
            print(f"  hp{c:02d} {d['point']['edge_f1']:.4f}  {v['edge_f1']['diff']:+.4f} [{v['edge_f1']['ci95'][0]:+.4f}, {v['edge_f1']['ci95'][1]:+.4f}]"
                  f"  node {v['node_f1']['diff']:+.4f} [{v['node_f1']['ci95'][0]:+.4f}, {v['node_f1']['ci95'][1]:+.4f}]  first {d['share_first']:.0%}")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
