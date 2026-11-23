#!/usr/bin/env python3
"""Choose which PARSE grid patches get files, from the index-only grid (23 Nov 2026).

classes (from patch_index.csv of `generate_synthetic_mri_dataset.py --index-only`):
  artery = mask voxels > 0 and at least one graph edge
  empty  = no mask voxel and no graph node (correct output: nothing; body, heart, veins, aorta, air)
  other  = mask voxels without a graph edge, or a node without mask; left out and counted
Per split, a fraction `--empty-fraction` of the selected patches are empty patches, the rest artery patches, each
picked by the project's fixed hash rank (sha256 of '364505/<sample_id>'). Test patches are never selected here.

usage:
  select : python scripts/parse_dvg_selection_20261123.py select --index <grid>/patch_index.csv --out <csv>
           [--train 4096 --val 1024 --empty-fraction 0.25]
  active : python scripts/parse_dvg_selection_20261123.py active --selection <csv> --patches <patches dir>
           (writes active_train_index.csv / active_val_index.csv with only the selected rows, read by
           prepare_transfer_splines.py instead of the full index)
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def rank(sample_id):
    return hashlib.sha256(f'364505/{sample_id}'.encode()).hexdigest()


def kind(r):
    fg, nodes, edges = int(r['foreground_voxels']), int(r['node_count']), int(r['edge_count'])
    if fg > 0 and edges > 0:
        return 'artery'
    if fg == 0 and nodes == 0:
        return 'empty'
    return 'other'


def select(a):
    rows = list(csv.DictReader(open(a.index)))
    stats = {s: Counter(kind(r) for r in rows if r['split'] == s) for s in ('train', 'val', 'test')}
    chosen = []
    for split, n in (('train', a.train), ('val', a.val)):
        n_empty = round(n * a.empty_fraction)
        for k, m in (('artery', n - n_empty), ('empty', n_empty)):
            pool = sorted((r for r in rows if r['split'] == split and kind(r) == k), key=lambda r: rank(r['sample_id']))
            if len(pool) < m:
                raise ValueError(f'{split}/{k}: only {len(pool)} patches for {m}')
            chosen += [dict(sample_id=r['sample_id'], split=split, kind=k, patient_id=r['patient_id']) for r in pool[:m]]
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['sample_id', 'split', 'kind', 'patient_id']); w.writeheader()
        w.writerows(sorted(chosen, key=lambda r: r['sample_id']))
    summary = dict(index=str(a.index), grid_by_split={s: dict(c) for s, c in stats.items()},
                   selected={s: dict(Counter(r['kind'] for r in chosen if r['split'] == s)) for s in ('train', 'val')},
                   scans_covered={s: len({r['patient_id'] for r in chosen if r['split'] == s}) for s in ('train', 'val')},
                   empty_fraction=a.empty_fraction, rank='sha256(364505/<sample_id>)')
    Path(a.out).with_suffix('.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


def active(a):
    sel = {r['sample_id']: r['split'] for r in csv.DictReader(open(a.selection))}
    rows = list(csv.DictReader(open(Path(a.patches) / 'patch_index.csv')))
    for split in ('train', 'val'):
        keep = [r for r in rows if sel.get(r['sample_id']) == split]
        missing = [r['sample_id'] for r in keep if not (Path(a.patches) / split / 'raw' / f"{r['sample_id']}_data.nii.gz").is_file()]
        if missing or len(keep) != sum(v == split for v in sel.values()):
            raise ValueError(f'{split}: {len(keep)} rows, {len(missing)} without files')
        with open(Path(a.patches) / f'active_{split}_index.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(keep)
        print(split, len(keep), 'active rows')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select'); s.add_argument('--index', required=True); s.add_argument('--out', required=True)
    s.add_argument('--train', type=int, default=4096); s.add_argument('--val', type=int, default=1024)
    s.add_argument('--empty-fraction', type=float, default=0.25)
    t = sub.add_parser('active'); t.add_argument('--selection', required=True); t.add_argument('--patches', required=True)
    a = ap.parse_args()
    select(a) if a.cmd == 'select' else active(a)
