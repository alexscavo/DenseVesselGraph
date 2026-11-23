#!/usr/bin/env python3
"""Pretraining source comparison, 3D and 2D (18 Nov 2026): every source arm against scratch, and sources against each other,
with subject-paired CIs. Validation only (test never read); one seed per arm; thresholds from each run's train monitor.

3D (E4-pilot, BRAVA-simp2 at 5 / 25 / 100% of the training subjects; $SCRATCH/experiments/gnbm/dense_graph_20261030):
  scratch  pilot_scratch_traced_r1116 (5%, 25%) / traced_unet_wide_long_r1111 (100%)
  plants (new projection) pilot_plants3d_traced_r1116, plants (old MICCAI/Berger projection) pilot_plants3dlegacy_traced_r1116,
  roads pilot_roads3d_traced_r1116, leaves pilot_leaves3d_traced_r1116  (cluster/jean_zay/submit_pretraining_pilot_20261116.sh)
  5% and 25% only (18 Nov, cluster/jean_zay/pilot_chain.slurm, jobs 372122-372125): syntheticmri pilot_syntheticmri_traced_r1116
  (source SyntheticMRI-simp2, pretrain job 372121) and scratch_matched pilot_scratchmatched_traced_r1116 (scratch with stage 1
  lengthened by the 60k pretraining updates: 65.2k / 87.1k, the compute-matched control for every pretrained arm).
  subject = BRAVA subject (sample id field 1).
2D (twin, plan2d '<target>-simp2'; $SCRATCH/experiments/gnbm/dense_graph_2d_20261116):
  scratch traced_unet_wide_r1116; source arms pre-<source>_traced_unet_wide_r1116, source in octasynth / plants / roads / leaves
  (cluster/jean_zay/submit_dense_graph_2d_20261116.sh). subject = source image (sample id without the _x<..>_y<..> crop suffix).
Decodings: plain (final.json) and re-scored (final-v2-nms5-flipavg-edges.json). Per-patch counts as
flip_stage2_summary_20261113.counts (pooled edge F1 asserted equal to the run's own json); bootstrap as
protocol_report_20261106.paired (2000 subject resamples, seed 261030).
Writes experiments/pretraining_pilot_20261116/full_summary.json and full_summary.md.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from flip_stage2_summary_20261113 import BASE, counts  # noqa: E402
from protocol_report_20261106 import paired, pooled  # noqa: E402

OUT = ROOT / 'experiments/pretraining_pilot_20261116'
BASE2 = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_2d_20261116'
DECODINGS = dict(plain='final.json', rescored='final-v2-nms5-flipavg-edges.json')
METRICS = ('node_f1', 'edge_f1', 'branch_f1')
R = lambda x: round(float(x), 4)

SETUPS = {}
LOW_BUDGET = dict(syntheticmri='pilot_syntheticmri_traced_r1116', scratch_matched='pilot_scratchmatched_traced_r1116')
for budget, entry, scratch in (('5%', 'BRAVA-simp2-b05', 'pilot_scratch_traced_r1116'), ('25%', 'BRAVA-simp2-b25', 'pilot_scratch_traced_r1116'),
                               ('100%', 'BRAVA-simp2', 'traced_unet_wide_long_r1111')):
    SETUPS[f'3D BRAVA {budget}'] = dict(dims=3, dir=BASE / entry, subject=lambda s: s, arms=dict(
        scratch=scratch, plants='pilot_plants3d_traced_r1116', plants_old_projection='pilot_plants3dlegacy_traced_r1116',
        roads='pilot_roads3d_traced_r1116', leaves='pilot_leaves3d_traced_r1116', **(LOW_BUDGET if budget != '100%' else {})))
for target in ('avwide', 'reaver', 'avdrive', 'reta'):
    SETUPS[f'2D {target}'] = dict(dims=2, dir=BASE2 / f'{target}-simp2',
                                  subject=lambda s: 'p_' + re.sub(r'_x\d+_y\d+$', '', s).replace('_', '-'),
                                  arms=dict(scratch='traced_unet_wide_r1116', **{a: f'pre-{a}_traced_unet_wide_r1116'
                                                                                 for a in ('octasynth', 'plants', 'roads', 'leaves')}))
CONTRASTS = [('plants', 'scratch'), ('plants_old_projection', 'scratch'), ('roads', 'scratch'), ('leaves', 'scratch'),
             ('octasynth', 'scratch'), ('plants', 'plants_old_projection'), ('plants', 'roads'), ('plants', 'leaves'),
             ('plants', 'octasynth'), ('roads', 'octasynth'), ('leaves', 'octasynth'), ('leaves', 'roads'),
             ('syntheticmri', 'scratch'), ('scratch_matched', 'scratch'),
             ('plants', 'scratch_matched'), ('roads', 'scratch_matched'), ('leaves', 'scratch_matched'), ('syntheticmri', 'scratch_matched'),
             ('plants', 'syntheticmri'), ('roads', 'syntheticmri'), ('leaves', 'syntheticmri')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '8')))
    a = p.parse_args()
    out = dict(description=__doc__.split('Writes')[0].strip(), setups={})
    missing = []
    md = ['# Pretraining source comparison (validation, 1 seed, subject-paired 95% CI)', '']
    for setup, cfg in SETUPS.items():
        res = {}
        for dec, name in DECODINGS.items():
            arms = {}
            for arm, run in cfg['arms'].items():
                d = cfg['dir'] / run
                if not (d / name).exists():  # an arm whose job failed or is unfinished: reported, never silently dropped
                    print(f'MISSING {setup} {arm}: {d / name}', flush=True)
                    missing.append(f'{setup} {dec} {arm}')
                    continue
                f = json.loads((d / name).read_text())
                c, ids = counts(d, name, f, a.workers)
                assert abs(pooled(c)['edge_f1'] - f['validation']['edge_f1']) < 6e-5, (setup, run, name)
                arms[arm] = (c, ids)
            ids = arms['scratch'][1]
            assert all(v[1] == ids for v in arms.values()), f'{setup}: validation rows not aligned'
            subj = [cfg['subject'](s) for s in ids]
            contrasts = {}
            for x, y in CONTRASTS:
                if x in arms and y in arms:
                    diff = paired(arms[x][0], arms[y][0], subj)['difference']
                    contrasts[f'{x} - {y}'] = {m: dict(point=R(diff[m]['point']), ci95=[R(q) for q in diff[m]['ci95']], p=R(diff[m]['p']))
                                               for m in METRICS}
            res[dec] = dict(validation={k: {m: R(pooled(v[0])[m]) for m in METRICS} for k, v in arms.items()}, contrasts=contrasts,
                            subjects=len({s.split('_')[1] for s in subj}), patches=len(ids))
            print(setup, dec, res[dec]['subjects'], 'subjects', ' | '.join(
                f"{k} {v['edge_f1']['point']:+.4f} [{v['edge_f1']['ci95'][0]:+.4f},{v['edge_f1']['ci95'][1]:+.4f}]"
                for k, v in contrasts.items()), flush=True)
        out['setups'][setup] = dict(runs={k: str(cfg['dir'] / v) for k, v in cfg['arms'].items()}, **res)
        out['missing'] = missing
        r = res['rescored']
        md += [f"## {setup} (re-scored; {r['subjects']} subjects, {r['patches']} patches)", '',
               '| arm | node F1 | edge F1 | Branch F1 |', '|---|---|---|---|']
        md += [f"| {k} | {v['node_f1']:.3f} | {v['edge_f1']:.3f} | {v['branch_f1']:.3f} |" for k, v in r['validation'].items()]
        md += ['', '| contrast | edge F1 diff [95% CI] | node F1 diff [95% CI] |', '|---|---|---|']
        md += [f"| {k} | {v['edge_f1']['point']:+.3f} [{v['edge_f1']['ci95'][0]:+.3f}, {v['edge_f1']['ci95'][1]:+.3f}] | "
               f"{v['node_f1']['point']:+.3f} [{v['node_f1']['ci95'][0]:+.3f}, {v['node_f1']['ci95'][1]:+.3f}] |"
               for k, v in r['contrasts'].items()]
        md.append('')
    (OUT / 'full_summary.json').write_text(json.dumps(out, indent=1) + '\n')
    if missing:
        md += ['**Missing arms (not evaluated):** ' + '; '.join(missing), '']
    (OUT / 'full_summary.md').write_text('\n'.join(md) + '\n')


if __name__ == '__main__':
    main()
