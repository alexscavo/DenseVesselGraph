#!/usr/bin/env python3
"""CPU checks of the audit fixes of 18 Dec 2026 (docs/research/audit_fixes_20261216.md, user decision 18 Dec):
--clamp-jitter (#14, both trainers) and --exact-path-ends (#5, stage 2 + decoder, MODE['exact_ends']).

Reuses the harness of check_end_fixes_20261215.py, old side = the trainers just before these edits
(experiments/trainer_fixes_20261218/code_before).
  train --stage 1|2 --side old|new --out DIR [--flags F1|F2]   4 updates on CPU, IXI-t1-iso0469 --smoke.
  units --report JSON
      1 defaults: CLAMP_JITTER False, MODE exact_ends False, parser defaults off.
      2 exact_ends on toy traces: the final voxel and its padded copies -> the exact node; other entries unchanged; a
        trace ending > 0.9 voxel from the node is unchanged.
      3 apply_saved_mode: a final.json without the key -> exact_ends False; with True -> True (decoder follows the run).
  compare --out DIR --report JSON
      default path, both stages: training.jsonl (except time / memory), every model.pt tensor and final.json identical to
      the old code; F runs: args record clamp_jitter (both) and final.json mode exact_ends True (stage 2), and the
      training differs from the default run (the switches act).
Exit code 1 on any failure.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'checks')]
import check_end_fixes_20261215 as E  # noqa: E402

E.BEFORE = ROOT / 'experiments/trainer_fixes_20261218/code_before'
E.FLAGS['F1'] = ['--clamp-jitter']
E.FLAGS['F2'] = ['--clamp-jitter', '--exact-path-ends']
ENTRY = E.ENTRY


def units(report):
    D, T = E.modules('new')
    res, ok = {}, True
    p = argparse.ArgumentParser()
    D.add_node_idea_arguments(p)
    c1 = D.CLAMP_JITTER is False and T.MODE['exact_ends'] is False and T.MODE_DEFAULTS['exact_ends'] is False \
        and p.parse_args([]).clamp_jitter is False
    res['1_defaults'] = dict(passed=c1); ok &= c1
    node = torch.tensor([[10.3, 20.6, 5.2], [40.0, 40.0, 40.0]])
    trace = torch.tensor([[[13., 22., 7.], [12., 21., 6.], [11., 21., 5.], [10., 21., 5.], [10., 21., 5.], [10., 21., 5.]],
                          [[45., 45., 45.], [44., 44., 44.], [43., 43., 43.], [43., 43., 43.], [43., 43., 43.], [43., 43., 43.]]])
    got = T.exact_ends(trace, node)
    want0 = trace[0].clone(); want0[3:] = node[0]
    c2 = torch.equal(got[0], want0) and torch.equal(got[1], trace[1])
    res['2_exact_ends_toy'] = dict(passed=c2, got=got.tolist()); ok &= c2
    T.apply_saved_mode({'mode': {}}); old = T.MODE['exact_ends']
    T.apply_saved_mode({'mode': {'exact_ends': True}}); new = T.MODE['exact_ends']
    T.apply_saved_mode({'mode': {}})
    c3 = old is False and new is True
    res['3_apply_saved_mode'] = dict(passed=c3); ok &= c3
    res['units_passed'] = bool(ok)
    Path(report).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str), flush=True)
    return ok


def compare(out, report):
    out = Path(out)
    res, ok = json.loads(Path(report).read_text()) if Path(report).exists() else {}, True
    for stage in (1, 2):
        o, n = out / f's{stage}_old', out / f's{stage}_new'
        lo, ln = E.rows(o), E.rows(n)
        t_ok, bad = E.same_tensors(o / ENTRY / 'chk' / 'model.pt', n / ENTRY / 'chk' / 'model.pt')
        fo = json.loads((o / ENTRY / 'chk' / 'final.json').read_text())
        fn = json.loads((n / ENTRY / 'chk' / 'final.json').read_text())
        if stage == 2:  # the new code records the new key (False) in final.json mode; nothing else may differ
            fn_cmp = json.loads(json.dumps(fn)); key_ok = fn_cmp.get('mode', {}).pop('exact_ends', None) is False
        else:
            fn_cmp, key_ok = fn, True
        c = lo == ln and t_ok and fo == fn_cmp and key_ok
        res[f'default_stage{stage}_bit_identical'] = dict(passed=c, log_equal=lo == ln, tensors_equal=t_ok, differing=bad[:10],
                                                         final_equal=fo == fn_cmp, exact_ends_recorded_false=key_ok, steps=len(lo))
        ok &= c
        d = out / f's{stage}_F' / ENTRY / 'chk'
        args = torch.load(d / 'model.pt', map_location='cpu')['args']
        mode = json.loads((d / 'final.json').read_text()).get('mode', {})
        rec = args.get('clamp_jitter') == 'True' and (stage == 1 or (args.get('exact_path_ends') == 'True' and mode.get('exact_ends') is True))
        acts = E.rows(out / f's{stage}_F') != ln or not E.same_tensors(d / 'model.pt', n / ENTRY / 'chk' / 'model.pt')[0]
        c = rec and acts
        res[f'F_stage{stage}'] = dict(passed=c, recorded=rec, training_differs=acts)
        ok &= c
    res['all_passed'] = bool(ok) and res.get('units_passed', True)
    Path(report).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str), flush=True)
    return res['all_passed']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('train', 'units', 'compare'))
    ap.add_argument('--stage', type=int, default=1)
    ap.add_argument('--side', default='new')
    ap.add_argument('--flags', default='')
    ap.add_argument('--init')
    ap.add_argument('--out')
    ap.add_argument('--report')
    a = ap.parse_args()
    if a.cmd == 'train':
        E.train(a.stage, a.side, a.out, a.flags, a.init)
    elif a.cmd == 'units':
        sys.exit(0 if units(a.report) else 1)
    else:
        sys.exit(0 if compare(a.out, a.report) else 1)


if __name__ == '__main__':
    main()
