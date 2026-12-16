"""Patient-paired radius comparison of two joint runs (8 Dec 2026): A - B on rows_val.npz.
usage: radius_paired_20261208.py <eval root> <run A> <run B> <out.json> [--edge-t T]
9 Dec 2026 fixes (external review, verified): a bin with no GT length (e.g. >= 5 mm on IXI, max 3.48 mm) gives null,
not NaN (invalid JSON before); bootstrap draws whose resample holds no weight in the bin are dropped and counted
(boot_kept); the accepted-edge threshold is an argument (--edge-t; default 0.7 = PARSE frozen point, recorded in the
output) instead of a constant, so IXI (0.80) or a per-arm point can be used."""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('run_a'); ap.add_argument('run_b'); ap.add_argument('out')
ap.add_argument('--edge-t', type=float, default=0.7)
ap.add_argument('--by-length', action='store_true', help='9 Dec 2026: bins by GT edge length (mm) instead of GT radius')
args = ap.parse_args()
D, A, B = args.root, args.run_a, args.run_b
BINS = [0, 5, 20, 1e9] if args.by_length else [0, 1, 2, 3, 5, 8, 1e9]


def load(run):  # 9 Dec: a run name (joint_eval_<run>) or an eval folder name under root (e.g. probe_<run>)
    from pathlib import Path
    d = Path(D) / run if (Path(D) / run / 'rows_val.npz').exists() else Path(D) / f'joint_eval_{run}'
    return np.load(d / 'rows_val.npz', allow_pickle=True)


def per_patient(z, keep, lo=None, hi=None):
    G, P = z['gt'].astype(float), z['head'].astype(float)
    W = np.repeat((z['length_mm'] / 64)[:, None], 64, 1)
    E = np.abs(P - G)
    if lo is not None:
        L = np.repeat(z['length_mm'][:, None], 64, 1)
        m = ((L >= lo) & (L < hi)) if args.by_length else ((G >= lo) & (G < hi)); W = W * m
    out = {}
    for p in sorted(set(z['patient'])):
        k = keep & (z['patient'] == p)
        out[p] = np.array([(E * W)[k].sum(), (E / np.maximum(G, 1e-6) * W)[k].sum(), W[k].sum()])
    return out


def ratio(X, i, c):
    w = X[i, 2].sum()
    return X[i, c].sum() / w if w > 0 else None


rng = np.random.default_rng(0)
za, zb = load(A), load(B)
res = dict(edge_threshold=args.edge_t, binned_by='edge length mm' if args.by_length else 'GT radius mm')
for name in ('gt', 'pred_accepted'):
    ka = (za['source'] == 'gt') if name == 'gt' else ((za['source'] == 'pred') & (za['score'] >= args.edge_t))
    kb = (zb['source'] == 'gt') if name == 'gt' else ((zb['source'] == 'pred') & (zb['score'] >= args.edge_t))
    for bi in [None] + list(range(len(BINS) - 1)):
        lo, hi = (None, None) if bi is None else (BINS[bi], BINS[bi + 1])
        pa, pb = per_patient(za, ka, lo, hi), per_patient(zb, kb, lo, hi)
        pats = sorted(set(pa) & set(pb))
        a = np.stack([pa[p] for p in pats]); b = np.stack([pb[p] for p in pats])
        idx = np.arange(len(pats))
        draws_idx = [rng.integers(0, len(pats), len(pats)) for _ in range(2000)]
        row = {}
        for c, lab in ((0, 'mae_mm'), (1, 'rel')):
            ra, rb = ratio(a, idx, c), ratio(b, idx, c)
            if ra is None or rb is None:
                row[lab] = dict(a=None if ra is None else round(ra, 4), b=None if rb is None else round(rb, 4), diff=None, ci95=None,
                                boot_kept=0, a_better=None, patients=len(pats), note='no GT length in this bin for at least one run')
                continue
            draws = [x - y for x, y in ((ratio(a, i, c), ratio(b, i, c)) for i in draws_idx) if x is not None and y is not None]
            row[lab] = dict(a=round(ra, 4), b=round(rb, 4), diff=round(ra - rb, 4),
                            ci95=[round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)] if draws else None,
                            boot_kept=len(draws),
                            a_better=int(sum(a[j, c] / a[j, 2] < b[j, c] / b[j, 2] for j in idx if a[j, 2] > 0 and b[j, 2] > 0)), patients=len(pats),
                            patients_with_weight=int(sum(1 for j in idx if a[j, 2] > 0 and b[j, 2] > 0)))
        res[f"{name}|{'all' if bi is None else f'{lo}-{hi}mm'}"] = row
print('edge threshold for pred_accepted:', args.edge_t)
for k, v in res.items():
    if k in ('edge_threshold', 'binned_by'):
        continue
    print(k, 'MAE', v['mae_mm'], '| rel', v['rel']['a'], v['rel']['b'], v['rel']['diff'], v['rel']['ci95'])
with open(args.out, 'w') as f:
    json.dump(res, f, indent=1, allow_nan=False)
