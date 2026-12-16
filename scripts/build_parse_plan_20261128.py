#!/usr/bin/env python3
"""Plan entry PARSE-loops for the dense model (28 Nov 2026).

Data: PARSE 2022 as prepared on 23 Nov for the comparison with Trexplorer Super (PARSE2022_dvg_20261123): the same
0.5 mm volumes, the Trexplorer Super GT trees converted to our graph format (no own extraction), its 72 / 8 / 20 split,
window [-1000, 700] HU; patch files only for selection_4096_1024_e25.csv (3072 artery + 1024 empty training patches,
768 + 256 validation patches; test scans get no files); K8 spline targets with loop subdivision
(cluster/jean_zay/parse_dvg_caches_cpu.slurm).
Entry built like the loops arm of build_loop_ab_plan_20261105.py: every compatible selected training patch, every
validation patch, monitor_train = 256 training patches by the fixed hash rank (seed 364505; thresholds are chosen there
only), monitor_val = 128 validation patches by the same rank. Test patches are never listed.
PARSE-simp2 (the GT definition used for training) is then derived with
  simplify_graph_caches_20261110.py --plan-entry PARSE-simp2 --from-entry PARSE-loops --root <simp2 root>
usage: python scripts/build_parse_plan_20261128.py [--dry-run]
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'experiments/multidataset_continuous/plan.json'
BASE = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123')
CACHE = BASE / 'transfer_splines_k8_loops_20261128'
SELECTION = BASE / 'selection_4096_1024_e25.csv'
NAME = 'PARSE-loops'


def rank(sample_id):
    return hashlib.sha256(f'364505/{sample_id}'.encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    assert (CACHE / 'READY').is_file(), f'{CACHE} is not complete'
    rows = list(csv.DictReader((CACHE / 'patch_index.csv').open()))
    assert not any(r['split'] == 'test' for r in rows), 'test patches must not be listed'
    kind = {r['sample_id']: r['kind'] for r in csv.DictReader(SELECTION.open())}
    train = sorted(r['sample_id'] for r in rows if r['split'] == 'train')
    val = sorted(r['sample_id'] for r in rows if r['split'] == 'val')
    nodes = {r['sample_id']: int(r['anchor_count']) for r in rows}
    loops = {r['sample_id'] for r in rows if int(r.get('inserted_count', 0)) > 0}
    manifest_path = CACHE / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    entry = dict(
        root=str(CACHE), manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        train_ids=train, val_ids=val, monitor_train=sorted(train, key=rank)[:256], monitor_val=sorted(val, key=rank)[:128],
        max_target_nodes=max(nodes[s] for s in train + val), full_train_count=len(train), full_val_count=len(val),
        loop_training_patches=sum(s in loops for s in train), loop_validation_patches=sum(s in loops for s in val),
        empty_training_patches=sum(kind[s] == 'empty' for s in train),
        empty_validation_patches=sum(kind[s] == 'empty' for s in val),
        excluded_by_contractor=manifest.get('exclusion_counts', {}),
        design='PARSE 2022 for the comparison with Trexplorer Super (28 Nov 2026): its 0.5 mm volumes, GT trees and '
               '72/8/20 split; window [-1000, 700] HU; patches of selection_4096_1024_e25.csv (25% empty, no test '
               'files); K8 splines with loop subdivision; scripts/build_parse_plan_20261128.py')
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in entry.items() if k not in ('root', 'manifest_sha256', 'design')}
    print(NAME, json.dumps(summary))
    if a.dry_run:
        return
    with PLAN.with_name('plan.json.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = json.loads(PLAN.read_text())
        backup = PLAN.with_name('plan.before-parse-20261128.json')
        if not backup.exists():
            shutil.copy2(PLAN, backup)
        assert NAME not in plan['datasets'], f'{NAME} already in the plan'
        plan['datasets'][NAME] = entry
        tmp = PLAN.with_name('plan.json.tmp-parse')
        tmp.write_text(json.dumps(plan, indent=1) + '\n')
        os.replace(tmp, PLAN)
    print('added', NAME, 'to', PLAN)


if __name__ == '__main__':
    main()
