#!/usr/bin/env python3
"""Edge-threshold sensitivity of the frozen fuse-and-decode recipe (4 Dec 2026; descriptive only; user: "keep maximize
edge F1 and report the edge_t in [0.50, 0.90] sensitivity curve already planned in journal_plan_20261104.md:228-231").

At each dataset's frozen node threshold (docs/research/frozen_model_20261203.md), for edge thresholds 0.50-0.90 (0.05):
pooled scores (stitch_volume_20261112.score / pooled) of the traced-only graph after 2 mm cleaning (graph_d1), on the
validation volumes (computed here) and on the 24 training volumes (copied from the selection file's train_table, where
the operating point was chosen). Nothing is selected from these curves.
usage: edge_threshold_sensitivity_20261204.py --out JSON
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

ST = Path(os.environ['SCRATCH']) / 'experiments/gnbm/stitching_20261112'
CFG = {
    'PARSE-simp2': dict(node_t=0.2, val=ST / 'direction1_20261202/val', select='experiments/parse_dvg_20261123/select_d1_traced_20261202.json'),
    'IXI-simp2': dict(node_t=0.3, val=ST / 'fuse_decode_ixi_20261203/val', select='experiments/ixi_fuse_decode_20261203/select_fd_ixi_20261203.json'),
}
EDGE = [round(0.5 + 0.05 * k, 2) for k in range(9)]
KEYS = ('edge_f1', 'edge_precision', 'edge_recall', 'node_f1', 'centreline_precision', 'centreline_recall', 'beta0_abs_error', 'beta1_abs_error')
CTX = {}


def one(patient):
    c = CTX['cfg']
    gt, _, _ = M.gt_of(patient)
    return patient, {e: S.score(M.graph_d1(c['val'], patient, c['node_t'], e, {}, traced_only=True), gt) for e in EDGE}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    res = {}
    for entry, c in CFG.items():
        plan = json.loads(S.PLAN.read_text())['datasets'][entry]
        original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
        M.CTX.update(source_root=Path(json.loads((original / 'generation_config.json').read_text())['source_root']))
        CTX['cfg'] = c
        sel = json.loads((ROOT / c['select']).read_text())
        pts = sorted(sel['val_patients'])
        with mp.get_context('fork').Pool(min(len(pts), int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))) as pool:
            per = dict(pool.map(one, pts, chunksize=1))
        val = {}
        for e in EDGE:
            pl = S.pooled([per[p][e] for p in pts])
            val[f'{e:g}'] = {k: round(float(pl[k]), 4) for k in KEYS if k in pl}
        tt = sel['train_table']
        train = {f'{e:g}': {k: round(float(v), 4) for k, v in tt[f'{c["node_t"]:g}/{e:g}'].items()} for e in EDGE if f'{c["node_t"]:g}/{e:g}' in tt}
        res[entry] = dict(node_t=c['node_t'], chosen=sel['chosen'], validation_volumes=len(pts), training_volumes=len(sel['train_patients']),
                          validation=val, training=train)
        print(entry, 'chosen', sel['chosen'], flush=True)
        for e in EDGE:
            v, t = val[f'{e:g}'], train.get(f'{e:g}', {})
            print(f'  edge {e:.2f}: val edge F1 {v["edge_f1"]:.3f} P {v["edge_precision"]:.3f} R {v["edge_recall"]:.3f} centreline R {v["centreline_recall"]:.3f} '
                  f'|b1| err {v.get("beta1_abs_error", float("nan")):.1f} | train edge F1 {t.get("edge_f1", float("nan")):.3f} centreline R {t.get("centreline_recall", float("nan")):.3f}', flush=True)
    a.out.write_text(json.dumps(dict(definition=__doc__, edge_thresholds=EDGE, results=res), indent=1) + '\n')


if __name__ == '__main__':
    main()
