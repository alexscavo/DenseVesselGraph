#!/usr/bin/env python3
"""CPU checks of the two opt-in objective changes of 15 Dec 2026 (docs/research/end_fixes_20261215.md):
A --node-classes (junction / end / other heat channels) and B --centreline-loss tversky_ds, both norm-matched.

Run as separate processes (cluster/jean_zay/check_end_fixes_cpu.slurm):
  train --stage 1|2 --side old|new --out DIR [--flags A|B|AB] [--init PATH]
      The trainer's own main() on CPU: IXI-t1-iso0469, --smoke (8 training, 4 monitor, 4 validation patches), 4 updates
      (2 warm-up), batch 2, no augmentation, workers 0, --sigma-radius-scale 0.5. Stage 1: from scratch. Stage 2: the
      stage-2 recipe (lr 3e-4, --radius-controls 6) from --init (default: the control's stage-1 model).
      old = the trainers before the edits (experiments/end_fixes_20261215/code_before), new = current.
  units --report JSON
      1 unet_decoder: final_conv(u1) == unet(x) exactly.
      2 A forward: channel 0 == logit(clamp(max_c sigmoid(z_c) * class_scale_c)); channels 1.. == unet(x) channels 1..;
        per-class operating points: {s >= T_REF} == union_c {sigmoid(z_c) >= T_REF / class_scale_c}.
      3 A targets on real training patches: every GT node is a positive of exactly one class channel; the positive voxels
        of the three channels together == those of the single-channel target; class_focal with one channel == focal().
      4 NormMatch: after a measurement, lambda * ||grad_trunk new|| == ||grad_trunk ref|| (relative 1e-4); lambda constant.
      5 B: default centreline_objective == the inline BCE of the old trainers (bit for bit); tversky_ds levels have the
        shapes 64, 32, 16, 8; Tversky of perfect logits ~ 0; deep-supervision weights sum to 1.
  compare --out DIR --report JSON
      default path, both stages: training.jsonl (every logged value except wall seconds / memory), every model.pt tensor
      and final.json of old and new identical; A / B / AB runs: lambdas logged, end-fixes.json written, A calibration
      thresholds on the grid with class_scale = T_REF / t; stage 2 from an A / B stage 1 inherits the flags and loads the
      class / side heads (not fresh).
Exit code 1 on any failure.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
BEFORE = ROOT / 'experiments/end_fixes_20261215/code_before'
RUNS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030/IXI-t1-iso0469')
CTRL_S1 = RUNS / 'spline6_unet_wide_t1_iso_sig_r1211'
ENTRY = 'IXI-t1-iso0469'
FLAGS = {'A': ['--node-classes'], 'B': ['--centreline-loss', 'tversky_ds'], 'AB': ['--node-classes', '--centreline-loss', 'tversky_ds']}


def modules(side):
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
    if side == 'old':  # each import may put scripts/ back at the front of sys.path: re-insert the old copies before each
        import importlib
        for name in ('node_heatmap_probe_20261030', 'dense_graph_20261030', 'dense_graph_traced_20261030'):
            sys.path.insert(0, str(BEFORE))
            importlib.import_module(name)
    import dense_graph_traced_20261030 as T
    import dense_graph_20261030 as D
    import node_heatmap_probe_20261030 as NHP
    assert (Path(NHP.__file__).parent == BEFORE) == (side == 'old'), NHP.__file__
    plan = ROOT / 'experiments/multidataset_continuous/plan.json'  # the old copies derive PLAN from their own folder
    for mod in (NHP, D, T):
        if hasattr(mod, 'PLAN'):
            mod.PLAN = plan
    assert (Path(T.__file__).parent == BEFORE) == (side == 'old'), T.__file__
    assert (Path(D.__file__).parent == BEFORE) == (side == 'old'), D.__file__
    return D, T


def train(stage, side, out, flags, init):
    D, T = modules(side)
    torch.set_num_threads(8)
    common = ['--dataset', ENTRY, '--output', str(out), '--run-name', 'chk', '--smoke', '--updates', '4', '--warmup-gt', '2',
              '--batch', '2', '--eval-batch', '2', '--workers', '0', '--no-augment', '--sigma-radius-scale', '0.5']
    extra = FLAGS.get(flags, [])
    if stage == 1:
        sys.argv = ['dense_graph_20261030.py'] + common + ['--backbone', 'unet_wide'] + extra
        print('ARGV', ' '.join(sys.argv), '| module', D.__file__, flush=True)
        D.main()
    else:
        sys.argv = ['dense_graph_traced_20261030.py'] + common + ['--lr', '3e-4', '--init-from', str(init or CTRL_S1 / 'model.pt'),
                                                                  '--radius-controls', '6', '--radius-weight', '1.0'] + extra
        print('ARGV', ' '.join(sys.argv), '| module', T.__file__, flush=True)
        T.main()


def units(report):
    D, T = modules('new')
    import node_heatmap_probe_20261030 as NHP
    torch.set_num_threads(8)
    res, ok = {}, True
    torch.manual_seed(0)
    x = torch.randn(2, 1, 64, 64, 64)
    # 1 decoder
    m = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32).eval()
    with torch.no_grad():
        ref = m.unet(x)
        u = D.unet_decoder(m.unet, x)
        dec = m.unet.final_conv(u[3])
    c1 = torch.equal(ref, dec) and [t.shape[1] for t in u] == [208, 104, 56, 56] and [t.shape[-1] for t in u] == [8, 16, 32, 64]
    res['1_unet_decoder'] = dict(passed=c1, max_abs_diff=float((ref - dec).abs().max()), channels=[t.shape[1] for t in u])
    ok &= c1
    # 2 A forward
    D.NODE_CLASSES, D.CENTRELINE_LOSS = True, 'bce'
    torch.manual_seed(1)
    mA = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32).eval()
    with torch.no_grad():
        mA.class_head.weight.normal_(0, 0.5)
        mA.class_scale.copy_(torch.tensor([1.5, 3.0, 0.75]))
        out = mA.forward_image(x)
        z = mA.last_class_logits.float()
        s = (z.sigmoid() * mA.class_scale.view(1, -1, 1, 1, 1)).amax(1, keepdim=True).clamp(1e-6, 1 - 1e-6)
        raw = mA.unet(x)
    c2a = torch.allclose(out[:, :1].float(), torch.logit(s), atol=1e-5) and torch.equal(out[:, 1:], raw[:, 1:])
    t_ref = D.CLASS_T_REF
    lhs = out[:, :1].float().sigmoid() >= t_ref - 1e-6
    rhs = torch.zeros_like(lhs)
    for c in range(3):
        rhs |= z[:, c:c + 1].sigmoid() >= t_ref / mA.class_scale[c] - 1e-6
    agree = float((lhs == rhs).float().mean())
    c2 = c2a and agree > 0.99999
    res['2_A_forward'] = dict(passed=c2, channel0_ok=c2a, threshold_equivalence=agree, voxels_above=int(lhs.sum()))
    ok &= c2
    # 3 A targets on real patches
    ds = NHP.make_dataset(ENTRY, json.loads(D.PLAN.read_text())['datasets'][ENTRY]['monitor_train'][:16], augment=False)
    NHP.RADIUS_SIGMA = 0.5
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=0, collate_fn=NHP.collate)
    c3, info = True, []
    for images, nodes, edges, geometry in loader:
        heat_t = NHP.targets(nodes, geometry, 'cpu')[0]
        ch = D.class_heat_targets(nodes, edges, geometry, 'cpu')
        pos1, posc = heat_t.eq(1), ch.eq(1)
        per = posc.sum(1)
        same_union = torch.equal(pos1[:, 0], per > 0)
        overlap = int((per > 1).sum())
        n_nodes = sum(len(n) for n in nodes)
        n_cls = [sum(int((D.node_class_ids(n, e) == c).sum()) for n, e in zip(nodes, edges)) for c in range(3)]
        logits = torch.randn_like(heat_t)
        f1, fc = NHP.focal(logits, heat_t), D.class_focal(logits, heat_t)
        c3 &= same_union and overlap <= 2 and sum(n_cls) == n_nodes and torch.allclose(f1, fc, rtol=1e-6)
        info.append(dict(same_union=same_union, voxels_in_two_channels=overlap, nodes=n_nodes, per_class=n_cls,
                         focal=float(f1), class_focal_one_channel=float(fc), pos_single=int(pos1.sum()), pos_classes=int(posc.sum())))
    res['3_A_targets'] = dict(passed=c3, batches=info)
    ok &= c3
    # 4 NormMatch
    D.NORM_MATCH_EVERY = 25
    nm = D.NormMatch('test')
    torch.manual_seed(2)
    mN = D.DenseGraph('spline', 6, backbone='unet', feature_channels=32)
    o = mN.unet(x[:1, :, :32, :32, :32])
    refl = (o[:, 4] ** 2).mean()
    new = 3.0 * refl + 0.2 * (o[:, 0] ** 2).mean()  # lambda well inside the clamp range
    scaled = nm(mN, new, refl)
    trunk = D.trunk_parameters(mN)
    gs, gr = D.grad_norm(scaled, trunk), D.grad_norm(refl, trunk)
    c4a = abs(gs / gr - 1) < 1e-4 and nm.calls == 1 and abs(float(scaled) - nm.lam * float(new)) < 1e-6 * max(1.0, float(scaled)) \
        and nm.last['clamped_total'] == 0
    nm2 = D.NormMatch('test2')  # a ratio outside the range is clamped and counted
    nm2(mN, refl * 1000.0, refl)
    c4b = abs(nm2.lam - D.NORM_MATCH_CLAMP[0]) < 1e-12 and nm2.last['clamped_total'] == 1
    c4 = c4a and c4b
    res['4_norm_match'] = dict(passed=c4, lam=nm.lam, grad_scaled=gs, grad_ref=gr, clamp_case=dict(lam=nm2.lam, last=nm2.last))
    ok &= c4
    # 5 B
    D.NODE_CLASSES, D.CENTRELINE_LOSS = False, 'bce'
    line_t = (torch.rand(2, 1, 64, 64, 64) < 0.02).float()
    outB = torch.randn(2, 37, 64, 64, 64)
    inline = torch.nn.functional.binary_cross_entropy_with_logits(outB[:, 4:5].float(), line_t, pos_weight=torch.tensor(5.0, device='cpu'))
    c5a = torch.equal(D.centreline_objective(None, outB, line_t), inline)
    D.CENTRELINE_LOSS = 'tversky_ds'
    mB = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32)
    oB = mB.forward_image(x)
    shapes = [oB.shape[-1]] + [t.shape[-1] for t in mB.last_ds_logits]
    perfect = D.tversky((line_t * 2 - 1) * 30, line_t)
    lossB = D.centreline_objective(mB, oB, x.new_zeros(2, 1, 64, 64, 64).copy_(line_t))
    c5 = c5a and shapes == [64, 32, 16, 8] and float(perfect) < 1e-3 and abs(sum(D.DS_WEIGHTS) / sum(D.DS_WEIGHTS) - 1) < 1e-9 \
        and math.isfinite(float(lossB)) and D.NORM['centreline'].lam is not None
    res['5_B'] = dict(passed=c5, default_bitwise=c5a, shapes=shapes, tversky_perfect=float(perfect), loss=float(lossB),
                      lam=D.NORM['centreline'].lam)
    ok &= c5
    D.CENTRELINE_LOSS = 'bce'
    res['all_passed'] = bool(ok)
    Path(report).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str), flush=True)
    return ok


def rows(d):
    out = []
    for line in (Path(d) / ENTRY / 'chk' / 'training.jsonl').read_text().splitlines():
        r = json.loads(line)
        out.append({k: v for k, v in r.items() if k not in ('seconds', 'max_memory_gb')})
    return out


def same_tensors(a, b):
    sa, sb = torch.load(a, map_location='cpu')['model'], torch.load(b, map_location='cpu')['model']
    if set(sa) != set(sb):
        return False, sorted(set(sa) ^ set(sb))
    bad = [k for k in sa if not torch.equal(sa[k], sb[k])]
    return not bad, bad


def compare(out, report):
    out = Path(out)
    res, ok = json.loads(Path(report).read_text()) if Path(report).exists() else {}, True
    for stage in (1, 2):
        o, n = out / f's{stage}_old', out / f's{stage}_new'
        lo, ln = rows(o), rows(n)
        t_ok, bad = same_tensors(o / ENTRY / 'chk' / 'model.pt', n / ENTRY / 'chk' / 'model.pt')
        fo = json.loads((o / ENTRY / 'chk' / 'final.json').read_text())
        fn = json.loads((n / ENTRY / 'chk' / 'final.json').read_text())
        c = lo == ln and t_ok and fo == fn and not (n / ENTRY / 'chk' / 'end-fixes.json').exists()
        res[f'default_stage{stage}_bit_identical'] = dict(passed=c, log_equal=lo == ln, tensors_equal=t_ok, differing=bad[:10],
                                                         final_equal=fo == fn, steps=len(lo))
        ok &= c
    for fl in ('A', 'B', 'AB'):
        for stage in (1, 2):
            d = out / f's{stage}_{fl}' / ENTRY / 'chk'
            log = rows(out / f's{stage}_{fl}')
            ef = json.loads((d / 'end-fixes.json').read_text()) if (d / 'end-fixes.json').exists() else None
            keys = (['node_lambda'] if 'A' in fl else []) + (['centreline_lambda'] if 'B' in fl else [])
            lam_ok = bool(log) and all(all(k in r and math.isfinite(r[k]) and r[k] > 0 for k in keys) for r in log)
            c = ef is not None and lam_ok
            item = dict(lambdas_logged=lam_ok, end_fixes=ef is not None, last=log[-1] if log else None)
            if 'A' in fl and ef is not None:
                cal = ef['calibration']
                th = {k: v['threshold'] for k, v in cal['classes'].items()}
                grid_ok = all(t in [round(x, 2) for x in __import__('numpy').arange(0.05, 0.71, 0.05)] for t in th.values())
                scale_ok = all(abs(s - cal['t_ref'] / th[k]) < 1e-9 for s, k in zip(cal['class_scale'], ('junction', 'end', 'other')))
                buf = torch.load(d / 'model.pt', map_location='cpu')['model']['class_scale'].tolist()
                buf_ok = all(abs(a - b) < 1e-6 for a, b in zip(buf, cal['class_scale']))
                c &= grid_ok and scale_ok and buf_ok
                item.update(thresholds=th, class_scale=cal['class_scale'], saved_buffer=buf, buffer_matches=buf_ok)
            if stage == 2:
                ws = json.loads((d / 'warm-start.json').read_text())
                heads = [k for k in ('class_head.weight', 'class_head.bias', 'class_scale') if 'A' in fl] + \
                        [k for k in ('ds_heads.0.weight', 'ds_heads.2.bias') if 'B' in fl]
                loaded = all(k not in ws['fresh'] for k in heads)
                args = torch.load(d / 'model.pt', map_location='cpu')['args']
                inherit = (args.get('node_classes') == 'True') == ('A' in fl) and (args.get('centreline_loss') == 'tversky_ds') == ('B' in fl)
                c &= loaded and inherit
                item.update(heads_loaded=loaded, flags_inherited=inherit, fresh=ws['fresh'])
            item['passed'] = bool(c)
            res[f'{fl}_stage{stage}'] = item
            ok &= c
    res['all_passed'] = bool(ok) and res.get('all_passed', True)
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
        train(a.stage, a.side, a.out, a.flags, a.init)
    elif a.cmd == 'units':
        sys.exit(0 if units(a.report) else 1)
    else:
        sys.exit(0 if compare(a.out, a.report) else 1)


if __name__ == '__main__':
    main()
