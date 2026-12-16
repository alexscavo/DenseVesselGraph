#!/usr/bin/env python3
"""CPU checks of the tuning flags of 16 Dec 2026 (docs/research/hyperparameters_inventory_20261210.md, sections 6-7):
--node-weight, --centreline-pos-weight, --weight-decay, --save-every, in both trainers.

Reuses the harness of check_end_fixes_20261215.py (its train / rows / same_tensors), with the old side = the trainers
just before these edits (experiments/hparam_search_20261216/code_before).
  train --stage 1|2 --side old|new --out DIR [--flags T] [--init PATH]
      4 updates on CPU, IXI-t1-iso0469 --smoke, as in check_end_fixes. T = --node-weight 2 --centreline-pos-weight 3
      --weight-decay 1e-3 --save-every 2.
  units --report JSON
      1 defaults: NODE_WEIGHT 1.0, CENTRELINE_POS_WEIGHT 5.0, WEIGHT_DECAY 1e-4 and the parser defaults equal them.
      2 configure_node_ideas sets the three globals from the arguments (and leaves them at the defaults without them).
      3 centreline_objective with CENTRELINE_POS_WEIGHT = 3 == BCE(pos_weight 3) exactly; with 5 == the old inline BCE.
  compare --out DIR --report JSON
      default path, both stages: training.jsonl (except seconds / memory), every model.pt tensor and final.json of old and
      new identical, and no checkpoints/ folder; T runs: args record the three values, checkpoints/model-000002.pt exists
      (and no model-000004.pt), its tensors differ from the final model, the node / centreline loss of the first logged
      step equals the default run's (the weights act on the total, the logged terms are unweighted).
Exit code 1 on any failure.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts' / 'checks')]
import check_end_fixes_20261215 as E  # noqa: E402

E.BEFORE = ROOT / 'experiments/hparam_search_20261216/code_before'
E.FLAGS['T'] = ['--node-weight', '2', '--centreline-pos-weight', '3', '--weight-decay', '1e-3', '--save-every', '2']
ENTRY = E.ENTRY


def units(report):
    D, _ = E.modules('new')
    res, ok = {}, True
    import argparse as ap_
    p = ap_.ArgumentParser()
    D.add_node_idea_arguments(p)
    a = p.parse_args([])
    c1 = (D.NODE_WEIGHT, D.CENTRELINE_POS_WEIGHT, D.WEIGHT_DECAY) == (1.0, 5.0, 1e-4) and \
        (a.node_weight, a.centreline_pos_weight, a.weight_decay, a.save_every) == (1.0, 5.0, 1e-4, 0)
    res['1_defaults'] = dict(passed=c1)
    ok &= c1
    tmp = Path(__file__).parent  # unused out_dir (only read with --evaluate-only)
    vals = {}
    for argv, want in (([], (1.0, 5.0, 1e-4)), (['--node-weight', '2', '--centreline-pos-weight', '3', '--weight-decay', '1e-3'], (2.0, 3.0, 1e-3))):
        b = p.parse_args(argv)
        b.evaluate_only, b.init_from = False, None
        D.configure_node_ideas(b, tmp)
        vals[' '.join(argv) or 'default'] = (D.NODE_WEIGHT, D.CENTRELINE_POS_WEIGHT, D.WEIGHT_DECAY)
        ok &= vals[' '.join(argv) or 'default'] == want
    res['2_configure'] = dict(passed=vals == {'default': (1.0, 5.0, 1e-4), '--node-weight 2 --centreline-pos-weight 3 --weight-decay 1e-3': (2.0, 3.0, 1e-3)}, values=vals)
    torch.manual_seed(0)
    out = torch.randn(2, 37, 8, 8, 8)
    line_t = (torch.rand(2, 1, 8, 8, 8) > 0.8).float()
    D.CENTRELINE_POS_WEIGHT, D.CENTRELINE_LOSS = 3.0, 'bce'
    got3 = D.centreline_objective(None, out, line_t)
    ref3 = F.binary_cross_entropy_with_logits(out[:, 4:5].float(), line_t, pos_weight=torch.tensor(3.0))
    D.CENTRELINE_POS_WEIGHT = 5.0
    got5 = D.centreline_objective(None, out, line_t)
    ref5 = F.binary_cross_entropy_with_logits(out[:, 4:5].float(), line_t, pos_weight=torch.tensor(5.0, device=line_t.device))
    c3 = torch.equal(got3, ref3) and torch.equal(got5, ref5) and not torch.equal(got3, got5)
    res['3_centreline_pos_weight'] = dict(passed=c3, pw3=float(got3), pw5=float(got5))
    ok &= c3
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
        no_ckpt = not (n / ENTRY / 'chk' / 'checkpoints').exists()
        c = lo == ln and t_ok and fo == fn and no_ckpt
        res[f'default_stage{stage}_bit_identical'] = dict(passed=c, log_equal=lo == ln, tensors_equal=t_ok, differing=bad[:10],
                                                         final_equal=fo == fn, no_checkpoints=no_ckpt, steps=len(lo))
        ok &= c
        d = out / f's{stage}_T' / ENTRY / 'chk'
        args = torch.load(d / 'model.pt', map_location='cpu')['args']
        args_ok = (args.get('node_weight'), args.get('centreline_pos_weight'), args.get('weight_decay'), args.get('save_every')) == ('2.0', '3.0', '0.001', '2')
        ck2, ck4 = d / 'checkpoints' / 'model-000002.pt', d / 'checkpoints' / 'model-000004.pt'
        ck_ok = ck2.exists() and not ck4.exists()
        differs = ck_ok and not E.same_tensors(ck2, d / 'model.pt')[0]
        lt, ld = E.rows(out / f's{stage}_T'), ln
        first_ok = bool(lt) and bool(ld) and lt[0]['node'] == ld[0]['node']
        c = args_ok and ck_ok and differs and first_ok
        res[f'T_stage{stage}'] = dict(passed=c, args_recorded=args_ok, checkpoint_at_2_only=ck_ok, checkpoint_differs_from_final=differs,
                                      first_step_node_loss_equal=first_ok, first_T=lt[0] if lt else None, first_default=ld[0] if ld else None)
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
