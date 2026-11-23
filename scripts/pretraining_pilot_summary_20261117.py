#!/usr/bin/env python3
"""E4-pilot summary (17 Nov 2026): plants-pretrained minus scratch on BRAVA-simp2, per budget, subject-paired CIs.

Runs (stage 2, $SCRATCH/experiments/gnbm/dense_graph_20261030/<entry>/<run>; cluster/jean_zay/submit_pretraining_pilot_20261116.sh):
  5%    BRAVA-simp2-b05  pilot_scratch_traced_r1116   vs pilot_plants3d_traced_r1116
  25%   BRAVA-simp2-b25  pilot_scratch_traced_r1116   vs pilot_plants3d_traced_r1116
  100%  BRAVA-simp2      traced_unet_wide_long_r1111  vs pilot_plants3d_traced_r1116  (scratch = the existing reference)
Decodings: plain (final.json) and re-scored (final-v2-nms5-flipavg-edges.json), each at its own train-monitor thresholds.
Per-patch counts from the saved validation rows as flip_stage2_summary_20261113.counts; subject-paired bootstrap as
protocol_report_20261106.paired (2000 subject resamples, seed 261030). Validation only; test never read. Single seed.
Writes experiments/pretraining_pilot_20261116/pilot_summary.json.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from flip_stage2_summary_20261113 import BASE, counts  # noqa: E402
from protocol_report_20261106 import paired, pooled  # noqa: E402

OUT = ROOT / 'experiments/pretraining_pilot_20261116/pilot_summary.json'
BUDGETS = {'5%': ('BRAVA-simp2-b05', 'pilot_scratch_traced_r1116'), '25%': ('BRAVA-simp2-b25', 'pilot_scratch_traced_r1116'),
           '100%': ('BRAVA-simp2', 'traced_unet_wide_long_r1111')}
PLANTS = 'pilot_plants3d_traced_r1116'
DECODINGS = dict(plain='final.json', rescored='final-v2-nms5-flipavg-edges.json')
R = lambda x: round(float(x), 4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = p.parse_args()
    out = dict(description=__doc__.split('Writes')[0].strip(), budgets={})
    for budget, (entry, scratch) in BUDGETS.items():
        res = {}
        for dec, name in DECODINGS.items():
            arms = {}
            for arm, run in (('scratch', scratch), ('plants', PLANTS)):
                d = BASE / entry / run
                f = json.loads((d / name).read_text())
                c, ids = counts(d, name, f, a.workers)
                pl = pooled(c)
                assert abs(pl['edge_f1'] - f['validation']['edge_f1']) < 6e-5, (entry, run, name, pl['edge_f1'], f['validation']['edge_f1'])
                arms[arm] = (c, ids, f)
            assert arms['scratch'][1] == arms['plants'][1], 'validation rows not aligned'
            diff = paired(arms['plants'][0], arms['scratch'][0], arms['plants'][1])
            res[dec] = dict(
                thresholds={k: v[2]['thresholds'] for k, v in arms.items()},
                validation={k: {m: R(v) for m, v in pooled(arms[k][0]).items()} for k in arms},
                plants_minus_scratch={m: dict(point=R(v['point']), ci95=[R(q) for q in v['ci95']], p=R(v['p']))
                                      for m, v in diff['difference'].items()},
                subjects=len({s.split('_')[1] for s in arms['plants'][1]}), patches=len(arms['plants'][1]))
            dd = res[dec]['plants_minus_scratch']
            print(budget, dec, ' '.join(f"{m} {dd[m]['point']:+.4f} [{dd[m]['ci95'][0]:+.4f},{dd[m]['ci95'][1]:+.4f}] p={dd[m]['p']:.3f}"
                                        for m in ('node_f1', 'edge_f1', 'branch_f1') if m in dd), flush=True)
        out['budgets'][budget] = dict(entry=entry, scratch_run=scratch, plants_run=PLANTS, **res)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
