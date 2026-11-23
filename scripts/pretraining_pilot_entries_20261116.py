#!/usr/bin/env python3
"""Plan entries for the pretraining pilot E4-pilot (16 Nov 2026; docs/research/journal_plan_20261104.md).

source: an entry for a rendered source root (scripts/render_graph_sources_20261116.py). train_ids / val_ids = every
        patch written by the renderer; monitor_train = 256 train patches and monitor_val = 128 val patches drawn with
        --seed (thresholds of the pretraining run are chosen on monitor_train, as for the targets).
budget: label-budget subsets of a target entry, by subject. The training subjects (prefix sample_<subject>_ of the
        patch ids) are put in one seeded order and each budget takes its first round(f * n) subjects (at least one),
        so the subsets are nested (5% inside 25%). train_ids = the patches of those subjects; monitor_train = up to 256
        of them, seeded (thresholds stay chosen on training data of the budget only); val_ids / monitor_val unchanged.

usage: pretraining_pilot_entries_20261116.py source --name Plants3D --root <rendered root> [--holdout 240]
       pretraining_pilot_entries_20261116.py budget --from-entry BRAVA-simp2 --fractions 0.05 0.25
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'


def rows(root, split):
    path = root / f'render_{split}.jsonl'
    out = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in out if 'error' not in r and 'skipped' not in r]


def source_entry(a):
    train, val = rows(a.root, 'train'), rows(a.root, 'val')
    train_ids, val_ids = sorted(r['sample_id'] for r in train), sorted(r['sample_id'] for r in val)
    rng = random.Random(a.seed)
    held = ''
    if a.holdout:
        # The source's val graphs can be missing (SCRATCH purge: combined-k8 plant val links dangle since before 16 Nov
        # 2026). The val split of a source only monitors its pretraining run and is never reported, so --holdout N
        # moves N seeded train patches to val instead.
        moved = set(rng.sample(train_ids, a.holdout))
        val_ids = sorted(set(val_ids) | moved)
        train_ids = [i for i in train_ids if i not in moved]
        held = f'; {a.holdout} train patches held out as val (seeded {a.seed})'
    entry = dict(root=str(a.root), train_ids=train_ids, val_ids=val_ids,
                 monitor_train=sorted(rng.sample(train_ids, min(256, len(train_ids)))),
                 monitor_val=sorted(rng.sample(val_ids, min(128, len(val_ids)))),
                 max_target_nodes=int(max(r['nodes'] for r in train + val)),
                 full_train_count=len(train_ids), full_val_count=len(val_ids),
                 design=f'Rendered pretraining source {a.name} (scripts/render_graph_sources_20261116.py, '
                        f'{a.root}/generation_config.json); monitors seeded {a.seed}{held}')
    return {a.name: entry}


def budget_entries(a, plan):
    base = plan['datasets'][a.from_entry]
    subject = lambda i: i.split('_')[1]  # sample_<subject>_<patch>
    subjects = sorted({subject(i) for i in base['train_ids']})
    order = subjects[:]
    random.Random(a.seed).shuffle(order)
    out = {}
    for f in a.fractions:
        keep = set(order[:max(1, round(f * len(subjects)))])
        ids = [i for i in base['train_ids'] if subject(i) in keep]
        rng = random.Random(a.seed)
        entry = dict(base)
        entry.update(train_ids=ids, monitor_train=sorted(rng.sample(ids, min(256, len(ids)))),
                     budget=dict(fraction=f, subjects=sorted(keep), of_subjects=len(subjects), seed=a.seed),
                     design=f'{a.from_entry}, label budget {f:g}: {len(keep)} of {len(subjects)} training subjects '
                            f'(seeded order {a.seed}, nested), {len(ids)} patches; validation unchanged '
                            f'(scripts/pretraining_pilot_entries_20261116.py)')
        out[f'{a.from_entry}-b{round(f * 100):02d}'] = entry
    return out


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='what', required=True)
    s = sub.add_parser('source')
    s.add_argument('--name', required=True)
    s.add_argument('--root', type=Path, required=True)
    s.add_argument('--seed', type=int, default=20261116)
    s.add_argument('--holdout', type=int, default=0, help='Move N seeded train patches to val')
    b = sub.add_parser('budget')
    b.add_argument('--from-entry', required=True)
    b.add_argument('--fractions', type=float, nargs='+', required=True)
    b.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    plan = json.loads(PLAN.read_text())
    new = source_entry(a) if a.what == 'source' else budget_entries(a, plan)
    for name, entry in new.items():
        if name in plan['datasets']:
            raise SystemExit(f'entry exists, not overwriting: {name}')
        print(name, {k: len(entry[k]) for k in ('train_ids', 'val_ids', 'monitor_train', 'monitor_val')},
              entry.get('budget', {}).get('subjects', ''))
    if not a.dry_run:
        plan = json.loads(PLAN.read_text())  # re-read: other sessions edit the plan too
        plan['datasets'].update(new)
        PLAN.write_text(json.dumps(plan, indent=1) + '\n')


if __name__ == '__main__':
    main()
