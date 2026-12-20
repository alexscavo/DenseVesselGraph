#!/usr/bin/env python3
"""Hyperparameter search, round 1 (16 Dec 2026; docs/research/hyperparameters_inventory_20261210.md, sections 6-7).

Fixed length (stage 1 60k, stage 2 7.5k: the locked recipe), quasi-random configurations, full pipeline per
configuration and dataset, thresholds and configuration chosen on the validation split (user decision 16 Dec).
  sample --n N [--seed S] --out configs.json
      Configuration 0 = the locked recipe. Configurations 1..N-1 = scrambled Sobol points over
      lr1 log [3e-4, 3e-3], weight decay log [1e-5, 1e-2], lr2 log [1e-4, 1e-3], node weight {1, 2, 4},
      centreline pos_weight {2, 5, 10}, sigma radius scale {0.25, 0.5, 0.75}.
  tasks --configs configs.json --entries E [E ...] --tag TAG --out tasks.json
      One task per (configuration, entry): run names, stage-1 / stage-2 / decode arguments. Run by
      cluster/jean_zay/hparam_task_gpu.slurm as a job array (one GPU per task, at most 8 at once).
  collect --tasks tasks.json --out summary.json [--workers 20]
      Per task: operating point = argmax pooled Edge F1 (ties by Node F1) on the entry's validation volumes over the
      entry's grids (bidir_compare_20261212.select_thresholds); the task's score = that Edge F1. Per entry: ranking,
      expected best validation Edge F1 against the number of configurations (Dodge et al. 2019, from the empirical
      distribution), training cost. Unfinished tasks are listed, not scored.
Entries are described in ENTRIES (decoder entry, source root, grids, validation volumes); add new ones there.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
O = SCRATCH / 'experiments/gnbm/dense_graph_20261030'
DEC = SCRATCH / 'experiments/gnbm/hparam_search_20261216/decode'
DS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets')
# Audit fixes adopted by the user for the search and every later run (18 Dec 2026; docs/research/audit_fixes_20261216.md):
# #14 jittered GT candidates clamped to the patch (both stages), #5 exact path ends (stage 2; decoder follows final.json).
FIXES1, FIXES2 = ['--clamp-jitter'], ['--clamp-jitter', '--exact-path-ends']
LOCKED = dict(lr1=1e-3, weight_decay=1e-4, lr2=3e-4, node_weight=1.0, centreline_pos_weight=5.0, sigma_radius_scale=0.5)
CHOICES = dict(node_weight=(1.0, 2.0, 4.0), centreline_pos_weight=(2.0, 5.0, 10.0), sigma_radius_scale=(0.25, 0.5, 0.75))
LOG_RANGES = dict(lr1=(3e-4, 3e-3), weight_decay=(1e-5, 1e-2), lr2=(1e-4, 1e-3))


def entries():
    import stitch_select_20261202 as M
    import t1_ixi_eval_20261211 as T1E
    import t2pilot_gate_20261210 as T2P
    return {
        'IXI-t1-iso0469': dict(decode_entry='IXI-t1-iso0469', source=T1E.ISO_SRC, decode_extra=['--source-root', str(T1E.ISO_SRC)],
                               node_grid=list(T1E.NODE_GRID), edge_grid=list(T1E.EDGE_GRID), val=None),
        'PARSE-t2pilot': dict(decode_entry='PARSE-simp2', source=T2P.SRC, decode_extra=[],
                              node_grid=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], edge_grid=list(M.EDGE_GRID), val=sorted(T2P.VAL)),
        # 18 Dec 2026 (user): the search runs on TubeTK + PARSE. Source root, normalisation (TubeTK: nonzero MAD) and
        # validation patients (all of the entry's validation split: TubeTK 14, PARSE 23) come from each entry's cache.
        'TubeTK-iso0513': dict(decode_entry='TubeTK-iso0513', source=DS / 'TubeTK_iso0513_20261216/sources_iso0513', decode_extra=[],
                               node_grid=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], edge_grid=list(M.EDGE_GRID), val=None),
        'PARSE-search57': dict(decode_entry='PARSE-search57', source=DS / 'PARSE2022_dvg_20261123/search57_20261218/sources', decode_extra=[],
                               node_grid=[0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], edge_grid=list(M.EDGE_GRID), val=None),
    }


def sample(n, seed, out):
    from scipy.stats import qmc
    pts = qmc.Sobol(d=6, scramble=True, seed=seed).random(max(n - 1, 1))[:n - 1]
    cfgs = [dict(id=0, **LOCKED)]
    for i, u in enumerate(pts, 1):
        c = dict(id=i)
        for j, k in enumerate(('lr1', 'weight_decay', 'lr2')):
            lo, hi = LOG_RANGES[k]
            c[k] = float(f'{math.exp(math.log(lo) + u[j] * (math.log(hi) - math.log(lo))):.3g}')
        for j, k in enumerate(('node_weight', 'centreline_pos_weight', 'sigma_radius_scale'), 3):
            opts = CHOICES[k]
            c[k] = opts[min(int(u[j] * len(opts)), len(opts) - 1)]
        cfgs.append(c)
    Path(out).write_text(json.dumps(dict(seed=seed, n=n, locked=LOCKED, choices=CHOICES, log_ranges=LOG_RANGES, configs=cfgs), indent=1))
    for c in cfgs:
        print(c)


def tasks(configs, ents, tag, out, length=1, save_every=0, only=None):
    """length (20 Dec 2026, round 2): multiplies both stages' updates and evaluation intervals; save_every adds
    --save-every N to both stages; only = configuration ids to keep. Defaults = round 1."""
    cfgs = [c for c in json.loads(Path(configs).read_text())['configs'] if only is None or c['id'] in only]
    E = entries()
    keep = ['--save-every', str(save_every)] if save_every else []
    rows = []
    for e in ents:
        assert e in E, f'unknown entry {e}; add it to ENTRIES'
        for c in cfgs:
            s1, s2 = f'spline6_unet_wide_hp{c["id"]:02d}_{tag}', f'traced_unet_wide_hp{c["id"]:02d}_{tag}'
            shared = ['--weight-decay', str(c['weight_decay']), '--node-weight', str(c['node_weight']),
                      '--centreline-pos-weight', str(c['centreline_pos_weight']), '--sigma-radius-scale', str(c['sigma_radius_scale'])]
            rows.append(dict(
                index=len(rows), config=c['id'], entry=e, s1=s1, s2=s2, decode_dir=str(DEC / tag / e / f'hp{c["id"]:02d}'),
                stage1=['--backbone', 'unet_wide', '--batch', '8', '--lr', str(c['lr1']), '--warmup-gt', '2000', '--sigma', '1.5', '--nms', '3',
                        '--seed', '364505', '--updates', str(60000 * length), '--eval-every', str(10000 * length), '--run-name', s1] + shared + FIXES1 + keep,
                stage2=['--updates', str(7500 * length), '--warmup-gt', '0', '--lr', str(c['lr2']), '--eval-every', str(1500 * length), '--run-name', s2,
                        '--radius-controls', '6', '--radius-weight', '1.0'] + shared + FIXES2 + keep,
                decode_entry=E[e]['decode_entry'], decode_extra=E[e]['decode_extra'], node_grid=E[e]['node_grid']))
    Path(out).write_text(json.dumps(dict(tag=tag, configs=configs, tasks=rows), indent=1))
    print(f'{len(rows)} tasks -> {out}; submit: sbatch --array=0-{len(rows) - 1}%8 cluster/jean_zay/hparam_task_gpu.slurm {out}')


def expected_max(values):
    """E[max of n configurations drawn with replacement from the observed ones], n = 1..K (Dodge et al. 2019)."""
    v = sorted(values)
    k = len(v)
    return [sum(v[i] * (((i + 1) / k) ** n - (i / k) ** n) for i in range(k)) for n in range(1, k + 1)]


def collect(tasks_json, out, workers):
    import bidir_compare_20261212 as BC
    import stage1_ablations_eval_20261214 as S1E
    T = json.loads(Path(tasks_json).read_text())
    E = entries()
    res = dict(tasks=tasks_json, entries={})
    with mp.get_context('fork').Pool(workers) as pool:
        for e in sorted({t['entry'] for t in T['tasks']}):
            ts = [t for t in T['tasks'] if t['entry'] == e]
            done = [t for t in ts if (Path(t['decode_dir']) / 'val').is_dir() and any((Path(t['decode_dir']) / 'val').glob('*.pkl'))]
            if not done:
                res['entries'][e] = dict(finished=0, pending=[t['config'] for t in ts])
                continue
            val = E[e]['val'] or sorted(p.stem for p in (Path(done[0]['decode_dir']) / 'val').glob('*.pkl'))
            complete = [t for t in done if sorted(p.stem for p in (Path(t['decode_dir']) / 'val').glob('*.pkl')) == val]
            arms = {f'hp{t["config"]:02d}': Path(t['decode_dir']) / 'val' for t in complete}
            chosen, tables = BC.select_thresholds(pool, arms, val, E[e]['source'], E[e]['node_grid'], E[e]['edge_grid'])
            rows = []
            for t in complete:
                a = f'hp{t["config"]:02d}'
                key = f'{chosen[a][0]:g}/{chosen[a][1]:g}'
                cell = tables[a].get(key) or tables[a][min(tables[a], key=lambda k: abs(float(k.split('/')[0]) - chosen[a][0]) + abs(float(k.split('/')[1]) - chosen[a][1]))]
                rows.append(dict(config=t['config'], point=chosen[a], edge_f1=cell['edge_f1'], node_f1=cell['node_f1'],
                                 centreline_recall=cell['centreline_recall'],
                                 grid_edge=[chosen[a][0] in (min(E[e]['node_grid']), max(E[e]['node_grid'])),
                                            chosen[a][1] in (min(E[e]['edge_grid']), max(E[e]['edge_grid']))],
                                 training=dict(stage1=S1E.training_cost(O / e / t['s1']), stage2=S1E.training_cost(O / e / t['s2']))))
            rows.sort(key=lambda r: -r['edge_f1'])
            ctl = next((r for r in rows if r['config'] == 0), None)
            res['entries'][e] = dict(finished=len(rows), pending=[t['config'] for t in ts if t not in complete], val_volumes=len(val),
                                     ranking=rows, locked_recipe=ctl, tables=tables,
                                     expected_best_vs_budget=expected_max([r['edge_f1'] for r in rows]))
            print(f'== {e}: {len(rows)} finished, validation {len(val)} volumes', flush=True)
            for r in rows:
                print(f"  hp{r['config']:02d} @ {r['point']}: Edge F1 {r['edge_f1']:.4f} Node F1 {r['node_f1']:.4f}"
                      f"{'  (grid edge)' if any(r['grid_edge']) else ''}{'  <- locked recipe' if r['config'] == 0 else ''}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    print('wrote', out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('sample')
    s.add_argument('--n', type=int, required=True)
    s.add_argument('--seed', type=int, default=261216)
    s.add_argument('--out', required=True)
    t = sub.add_parser('tasks')
    t.add_argument('--configs', required=True)
    t.add_argument('--entries', nargs='+', required=True)
    t.add_argument('--tag', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--length', type=int, default=1, help='20 Dec 2026: training length factor (both stages)')
    t.add_argument('--save-every', type=int, default=0)
    t.add_argument('--only', type=int, nargs='*', help='configuration ids to keep')
    c = sub.add_parser('collect')
    c.add_argument('--tasks', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--workers', type=int, default=20)
    a = ap.parse_args()
    if a.cmd == 'sample':
        sample(a.n, a.seed, a.out)
    elif a.cmd == 'tasks':
        tasks(a.configs, a.entries, a.tag, a.out, a.length, a.save_every, a.only)
    else:
        collect(a.tasks, a.out, a.workers)


if __name__ == '__main__':
    main()
