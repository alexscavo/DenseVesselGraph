#!/usr/bin/env python3
"""GT labels of the Direction 1 candidate pairs (2 Dec 2026, CPU), the model's own training rule at volume level: the
predicted nodes are matched one-to-one to the 2 mm GT nodes within 2 mm (Hungarian, as the volume scorer), and a pair is
positive iff both its nodes are matched and their GT nodes share a GT edge. Writes <patient>_labels.npz next to nothing
else (--out); prints the positive rate per volume.
usage: d1_pairs_labels_20261202.py --pairs DIR --out DIR
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

CTX = {}


def one(path):
    patient = path.stem
    z = np.load(path)
    nodes, pairs = z['nodes_mm'], z['pairs']
    (gn, ge), _, A = M.gt_of(patient)
    assert np.allclose(A, z['A']), patient
    d = cdist(nodes, gn)
    r, c = linear_sum_assignment(np.where(d <= 2.0, d, 1e6))
    match = np.full(len(nodes), -1)
    ok = d[r, c] <= 2.0
    match[r[ok]] = c[ok]
    links = {(min(u, v), max(u, v)) for u, v, _ in ge}
    mu, mv = match[pairs[:, 0]], match[pairs[:, 1]]
    label = np.asarray([u >= 0 and v >= 0 and (min(u, v), max(u, v)) in links for u, v in zip(mu, mv)], np.int8)
    np.savez(CTX['out'] / f'{patient}_labels.npz', label=label, match=match)
    print(f'{patient}: {len(pairs)} pairs, {int(label.sum())} positive ({label.mean():.3f}), {int(ok.sum())} of {len(nodes)} nodes matched', flush=True)
    return patient, dict(pairs=int(len(pairs)), positive=int(label.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=Path, required=True, help='dir with train/ and val/ dumps')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--entry', default='PARSE-simp2')
    a = ap.parse_args()
    plan = json.loads(S.PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
    a.out.mkdir(parents=True, exist_ok=True)
    CTX.update(out=a.out)
    files = sorted(a.pairs.glob('*/*.npz'))
    with mp.get_context('fork').Pool(min(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')), len(files))) as pool:
        res = dict(pool.map(one, files))
    (a.out / 'labels_summary.json').write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
