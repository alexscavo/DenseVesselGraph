#!/usr/bin/env python3
"""Idea 1 (PU node loss), validation comparison PU - control (26-27 Nov 2026). CPU, saved validation rows.

Runs: traced_unet_wide_ft_{ctl,pu}_r1126 under each entry, decoded with the adopted setting (flip-averaged heat and
edges, 5x5x5 window): rows of final-v2-nms5-flipavg-edges-validation-rows.pkl. No selection on validation.
Settings:
  own     each arm at its own train-monitor thresholds (what each training recipe delivers);
  shared  both arms at the higher node threshold and at the PU arm's edge threshold. Node metrics are exact (rows keep
          every peak >= the arm's own node threshold, the peak set does not depend on the threshold). An edge threshold
          change is exact; raising a node threshold only filters the saved rows (no re-tracing among the retained
          nodes), so the edge / Branch / Curve numbers of the arm whose node threshold is raised are an approximation.
Per patch: node / edge / Branch / Curve counts (compare_dense_anchored.dense_patch); recall per GT node class
  (cache 'boundary' flag, then degree >= 3 junction, 1 terminal, else other; inserted anchors excluded, as
  node_topology_study_20261113); unmatched detections by type: duplicate (<= 2 mm of a matched GT node), on GT
  centreline (<= 1.5 mm of full_paths), off-GT at the patch face (< 3 voxels), off-GT interior.
Statistics: subject-paired bootstrap of PU - control (2000 resamples over subjects, seed 261030), pooled counts.
Node P/R/F1 at a grid of shared node thresholds (descriptive).
Writes experiments/pu_finetune_20261126/compare_<entry>.json.
Since 27 Nov: any arm vs the control: --arm-run <run> --arm-tag <tag> (default the PU run / 'pu'); outputs for another tag
go to experiments/node_ideas_20261127/compare_<tag>_<entry>.json, keys use the tag instead of 'pu'.
usage: pu_finetune_compare_20261126.py <entry> [<entry> ...] [--workers 16] [--smoke] [--arm-run R --arm-tag T]
"""
import argparse
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from compare_dense_anchored_20261030 import KEYS, SCRATCH, dense_patch  # noqa: E402
from diagnose_branch_relations import match_nodes  # noqa: E402

RUNS = dict(ctl='traced_unet_wide_ft_ctl_r1126', pu='traced_unet_wide_ft_pu_r1126')
TAG = 'final-v2-nms5-flipavg-edges'
CLASSES = ('boundary', 'junction', 'terminal', 'other')
FP_TYPES = ('duplicate', 'gt_centreline', 'off_gt_face', 'off_gt_interior')
SIZE = 64
GRID = np.round(np.arange(0.25, 0.951, 0.05), 2)


def node_detail(r, node_t):
    with np.load(r['cache']) as z:
        gt_nodes, gt_edges, metric = z['nodes'], z['edges'].reshape(-1, 2), z['metric']
        bnd, ins, paths = z['boundary'].astype(bool), z['inserted'].astype(bool), z['full_paths']
    deg = np.bincount(gt_edges.reshape(-1).astype(int), minlength=len(gt_nodes))
    cls = np.where(bnd, 'boundary', np.where(deg >= 3, 'junction', np.where(deg == 1, 'terminal', 'other')))
    keep = r['node_scores'] >= node_t
    pos = r['nodes'][keep]
    p_mm, g_mm = pos @ metric.T, gt_nodes @ metric.T
    mapping = match_nodes(p_mm, g_mm, 2.0) if len(pos) and len(gt_nodes) else {}
    out = {}
    hit = np.zeros(len(gt_nodes), bool)
    hit[list(mapping.values())] = True
    for c in CLASSES:
        m = (cls == c) & ~ins
        out[f'gt_{c}'], out[f'tp_{c}'] = int(m.sum()), int((m & hit).sum())
    un = np.setdiff1d(np.arange(len(pos)), list(mapping))
    for t in FP_TYPES:
        out[f'fp_{t}'] = 0
    if len(un):
        q = p_mm[un]
        d_gt = cKDTree(g_mm[hit]).query(q)[0] if hit.any() else np.full(len(un), np.inf)
        d_line = cKDTree(paths @ metric.T).query(q)[0] if len(paths) else np.full(len(un), np.inf)
        vox = pos[un] * SIZE  # rows store positions normalised to [0, 1); voxel units, -0.5 = patch face
        face = np.minimum(vox + 0.5, SIZE - 0.5 - vox).min(1) < 3
        dup, line = d_gt <= 2.0, (d_gt > 2.0) & (d_line <= 1.5)
        off = ~dup & ~line
        out.update(fp_duplicate=int(dup.sum()), fp_gt_centreline=int(line.sum()),
                   fp_off_gt_face=int((off & face).sum()), fp_off_gt_interior=int((off & ~face).sum()))
    return out


def grid_counts(r):
    """node tp/fp/fn at every grid threshold (exact for thresholds >= the arm's own)."""
    with np.load(r['cache']) as z:
        g_mm = z['nodes'] @ z['metric'].T
        metric = z['metric']
    res = []
    for t in GRID:
        pos = r['nodes'][r['node_scores'] >= t]
        mp = match_nodes(pos @ metric.T, g_mm, 2.0) if len(pos) and len(g_mm) else {}
        res.append((len(mp), len(pos) - len(mp), len(g_mm) - len(mp)))
    return res


def task(args):
    r, node_t, edge_t, with_grid = args
    c = dense_patch(r, node_t, edge_t)
    c.update(node_detail(r, node_t))
    return r['sample_id'], c, (grid_counts(r) if with_grid else None)


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def summary(c):
    s = dict(node_precision=c['node_tp'] / max(c['node_tp'] + c['node_fp'], 1),
             node_recall=c['node_tp'] / max(c['node_tp'] + c['node_fn'], 1),
             node_f1=f1(c['node_tp'], c['node_fp'], c['node_fn']),
             edge_precision=c['tp'] / max(c['tp'] + c['fp'], 1), edge_recall=c['tp'] / max(c['tp'] + c['fn'], 1),
             edge_f1=f1(c['tp'], c['fp'], c['fn']), branch_f1=f1(c['branch_tp'], c['branch_fp'], c['branch_fn']))
    p = c['curve_pred_ok'] / c['curve_pred'] if c['curve_pred'] else 1.0
    q = c['curve_gt_ok'] / c['curve_gt'] if c['curve_gt'] else 1.0
    s['curve_f1'] = 2 * p * q / (p + q) if p + q else 0.0
    for k in CLASSES:
        s[f'recall_{k}'] = c[f'tp_{k}'] / max(c[f'gt_{k}'], 1)
    for t in FP_TYPES:
        s[f'fp_{t}_per_patch'] = c[f'fp_{t}'] / c['patches']
    return s


def paired(a, b, tag='pu'):
    ids = sorted(a)
    assert ids == sorted(b), 'validation populations differ'
    subjects = {}
    for i in ids:
        subjects.setdefault(i.split('_')[1], []).append(i)
    names = sorted(subjects)
    keys = [k for k in a[ids[0]]]

    def pooled(per, chosen):
        tot = dict.fromkeys(keys, 0)
        tot['patches'] = 0
        for s in chosen:
            for i in subjects[s]:
                for k in keys:
                    tot[k] += per[i][k]
                tot['patches'] += 1
        return tot

    ta, tb = pooled(a, names), pooled(b, names)
    sa, sb = summary(ta), summary(tb)
    rng = np.random.default_rng(261030)
    boot = {m: [] for m in sa}
    for _ in range(2000):
        draw = [names[j] for j in rng.integers(len(names), size=len(names))]
        x, y = summary(pooled(a, draw)), summary(pooled(b, draw))
        for m in boot:
            boot[m].append(x[m] - y[m])
    diff = {m: dict(point=sa[m] - sb[m], ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
            for m, v in boot.items()}
    return {'subjects': len(names), 'patches': len(ids), tag: sa, 'ctl': sb, f'{tag}_minus_ctl': diff,
            f'counts_{tag}': {k: int(v) for k, v in ta.items()}, 'counts_ctl': {k: int(v) for k, v in tb.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('entries', nargs='+')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--arm-run', default=RUNS['pu'])
    p.add_argument('--arm-tag', default='pu')
    # 15 Dec 2026, opt-in (node-recall step 0, D3); defaults reproduce every earlier call:
    p.add_argument('--control-run', default=RUNS['ctl'], help='control run name')
    p.add_argument('--control-entry', help='read the control run under this plan entry instead of <entry>')
    p.add_argument('--arm-entry', help='read the arm run under this plan entry instead of <entry>')
    p.add_argument('--gt-root-map', nargs='*', default=[], metavar='OLD=NEW',
                   help='score against other GT caches: replace the prefix OLD of every row cache path by NEW (same sample ids)')
    p.add_argument('--outdir', type=Path)
    p.add_argument('--out-suffix', default='')
    a = p.parse_args()
    T = a.arm_tag
    runs = {'ctl': a.control_run, T: a.arm_run}
    outdir = a.outdir or ROOT / ('experiments/pu_finetune_20261126' if T == 'pu' else 'experiments/node_ideas_20261127')
    remap = [m.split('=', 1) for m in a.gt_root_map]
    for entry in a.entries:
        base = SCRATCH / f'dense_graph_20261030/{entry}'
        res, rows = {}, {}
        for arm, run in runs.items():
            e_arm = (a.control_entry if arm == 'ctl' else a.arm_entry) or entry
            b_arm = SCRATCH / f'dense_graph_20261030/{e_arm}'
            res[arm] = json.loads((b_arm / run / f'{TAG}.json').read_text())
            rows[arm] = pickle.loads((b_arm / run / f'{TAG}-validation-rows.pkl').read_bytes())
            for r in rows[arm]:
                for old, new in remap:
                    if r['cache'].startswith(old):
                        r['cache'] = new + r['cache'][len(old):]
                        break
                assert Path(r['cache']).exists(), r['cache']
            if a.smoke:
                rows[arm] = rows[arm][:60]
        th = {arm: (res[arm]['thresholds']['node'], res[arm]['thresholds']['edge']) for arm in runs}
        shared = (max(th['ctl'][0], th[T][0]), th[T][1])
        settings = dict(own=th, shared={arm: shared for arm in runs})
        out = dict(entry=entry, runs=runs, decoding=TAG, thresholds=dict(own=th, shared=shared),
                   note='shared: node metrics exact; edge/Branch/Curve approximate for the arm whose node threshold is raised')
        grids = {}
        with Pool(a.workers) as pool:
            for name, ths in settings.items():
                per = {}
                for arm in runs:
                    jobs = [(r, *ths[arm], name == 'own') for r in rows[arm]]
                    per[arm] = {}
                    gsum = np.zeros((len(GRID), 3))
                    for sid, c, g in pool.imap_unordered(task, jobs, chunksize=8):
                        per[arm][sid] = c
                        if g is not None:
                            gsum += np.array(g)
                    if name == 'own':
                        grids[arm] = gsum
                out[name] = paired(per[T], per['ctl'], T)
                print(entry, name, json.dumps({k: round(v['point'], 4) for k, v in out[name][f'{T}_minus_ctl'].items()}),
                      flush=True)
        lo = max(th['ctl'][0], th[T][0])
        out['node_grid'] = {arm: [dict(threshold=float(t), node_precision=tp / max(tp + fp, 1),
                                       node_recall=tp / max(tp + fn, 1), node_f1=f1(tp, fp, fn))
                                  for t, (tp, fp, fn) in zip(GRID, grids[arm]) if t >= lo - 1e-9] for arm in runs}
        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / f'compare_{"" if T == "pu" else T + "_"}{entry}{a.out_suffix}{"_smoke" if a.smoke else ""}.json'
        path.write_text(json.dumps(out, indent=1))
        print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
