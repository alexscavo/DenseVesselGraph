#!/usr/bin/env python3
"""CPU checks of the two opt-in flags added to scripts/dense_graph_traced_20261030.py for the stage-1 ablations
(14 Dec 2026; docs/research/stage1_ablations_20261214.md): --warmup-knn-only (arm A1) and --warm-start-carry-heads (A2).

Run as separate processes (cluster/jean_zay/check_stage1_ablations_cpu.slurm):
  train --side old|new --out DIR [--warmup-knn-only]
      The trainer's own main() on CPU: IXI-t1-iso0469, --smoke (8 training patches, 4 monitor, 4 validation), 4 updates
      (warm-up = first 2, GT nodes; then GT + predicted peaks), batch 2, no augmentation, workers 0, the stage-2 recipe
      (--init-from the control's stage-1 model, --radius-controls 6, --sigma-radius-scale 0.5, lr 3e-4).
      old = the trainer as it was before the edits (experiments/stage1_ablations_20261214/code_before), new = current.
  units --report JSON
      1 carry heads: a random dense_graph_20261030 stage-1 model with --interior 22 (K24 geometry head) is carried into a
        stage-2 model (fixed24, radius head): heads.22.* and edge_head.0.weight are loaded (not fresh), the first-layer
        weights equal the stage-1 ones plus a zero last column, and on random features each carried head gives the
        stage-1 head's output (any arc-length value).
      2 carry heads refuses a K8 stage-1 checkpoint (the control's) for a fixed24 model.
      3 default warm start (flag off) on the control's stage-1 model reproduces the control's stage-2 warm-start.json
        (loaded count and fresh list).
      4 warm-up candidates without tracing: patch_candidates(cand, metric, {}) == D.candidate_pairs (16-NN), and
        build_paths gives straight chords, none traced.
  compare OLD NEW KNN --report JSON
      default path: training.jsonl (every logged value except wall seconds / memory), every model.pt tensor,
      warm-start.json and final.json of old and new must be identical (bit for bit);
      --warmup-knn-only: traced_pair_fraction == 0 on the warm-up updates (1-2) and > 0 after; the default run's warm-up
      updates are traced (> 0), i.e. today's warm-up traces the GT-node candidates on the predicted centreline.
Exit code 1 on any failure.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
BEFORE = ROOT / 'experiments/stage1_ablations_20261214/code_before'
RUNS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030/IXI-t1-iso0469')
CTRL_S1 = RUNS / 'spline6_unet_wide_t1_iso_sig_r1211'
CTRL_S2 = RUNS / 'traced_unet_wide_t1_iso_sig_r1211'
ENTRY = 'IXI-t1-iso0469'


def modules(side):
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
    if side == 'old':
        sys.path.insert(0, str(BEFORE))
    import dense_graph_traced_20261030 as T  # first: importing D puts scripts/ back at the front of sys.path
    import dense_graph_20261030 as D
    assert (Path(T.__file__).parent == BEFORE) == (side == 'old'), T.__file__
    return D, T


def train(side, out, knn_only):
    D, T = modules(side)
    torch.set_num_threads(8)
    sys.argv = ['dense_graph_traced_20261030.py', '--dataset', ENTRY, '--output', str(out), '--run-name', 'chk', '--smoke',
                '--updates', '4', '--warmup-gt', '2', '--batch', '2', '--eval-batch', '2', '--workers', '0', '--no-augment',
                '--lr', '3e-4', '--init-from', str(CTRL_S1 / 'model.pt'), '--radius-controls', '6', '--radius-weight', '1.0',
                '--sigma-radius-scale', '0.5'] + (['--warmup-knn-only'] if knn_only else [])
    print('ARGV', ' '.join(sys.argv), '| module', T.__file__, flush=True)
    T.main()


def units(report):
    D, T = modules('new')
    torch.set_num_threads(8)
    res, ok = {}, True
    # stage-2 recipe MODE (as main() sets it for a new run with --radius-controls 6)
    T.MODE.update(k_rule='fixed24', single_head=True, radius_k=6, radius_bias=math.log(2.0), compress_tol=0.5)
    # 1 carry heads from a K24 stage-1 model
    torch.manual_seed(0)
    s1 = D.DenseGraph('spline', 22, backbone='unet_wide', feature_channels=32)
    with torch.no_grad():  # the last geometry layer starts at zero: give it values so that the carry is visible
        s1.geometry_head[2].weight.normal_(0, 0.02)
        s1.geometry_head[2].bias.normal_(0, 0.02)
    ck = Path(report).with_suffix('.stage1_k24.pt')
    torch.save(dict(model=s1.state_dict()), ck)
    s2 = T.TracedDenseGraph(backbone='unet_wide', feature_channels=32)
    rep = T.warm_start(s2, ck, 'cpu', carry_heads=True)
    ck.unlink()
    want = ['edge_head.0.weight', 'heads.22.0.bias', 'heads.22.0.weight', 'heads.22.2.bias', 'heads.22.2.weight']
    in_loaded = all(k in rep['loaded_names'] for k in want) and not any(k in rep['fresh'] for k in want)
    W = s1.edge_head[0].in_features
    sd = s2.state_dict()
    cols = (torch.equal(sd['heads.22.0.weight'][:, :W], s1.geometry_head[0].weight) and bool((sd['heads.22.0.weight'][:, W] == 0).all())
            and torch.equal(sd['edge_head.0.weight'][:, :W], s1.edge_head[0].weight) and bool((sd['edge_head.0.weight'][:, W] == 0).all())
            and torch.equal(sd['heads.22.2.weight'], s1.geometry_head[2].weight) and torch.equal(sd['edge_head.2.weight'], s1.edge_head[2].weight))
    g = torch.Generator().manual_seed(3)
    x = torch.randn(64, W, generator=g)
    arc = torch.rand(64, 1, generator=g) * 3
    with torch.no_grad():
        dg = (s2.heads['22'](torch.cat([x, arc], 1)) - s1.geometry_head(x)).abs().max().item()
        de = (s2.edge_head(torch.cat([x, arc], 1)) - s1.edge_head(x)).abs().max().item()
    c1 = in_loaded and cols and dg < 1e-5 and de < 1e-5 and s2.edge_head[0].in_features == W + 1
    res['1_carry_heads_k24'] = dict(passed=c1, carried=rep['carried'], fresh=rep['fresh'], loaded=rep['loaded'],
                                    first_layer_columns_match=cols, max_abs_diff_geometry=dg, max_abs_diff_edge=de,
                                    stage1_width=W, stage2_width=s2.edge_head[0].in_features)
    ok &= c1
    # 2 carry heads refuses a K8 stage-1 checkpoint
    try:
        T.warm_start(T.TracedDenseGraph(backbone='unet_wide', feature_channels=32), CTRL_S1 / 'model.pt', 'cpu', carry_heads=True)
        c2, msg = False, 'no error'
    except AssertionError as e:
        c2, msg = True, str(e)
    res['2_carry_refuses_k8'] = dict(passed=c2, message=msg)
    ok &= c2
    # 3 default warm start == the control's recorded stage-2 warm start
    m3 = T.TracedDenseGraph(backbone='unet_wide', feature_channels=32)
    rep3 = T.warm_start(m3, CTRL_S1 / 'model.pt', 'cpu')
    rec = json.loads((CTRL_S2 / 'warm-start.json').read_text())
    c3 = rep3['loaded'] == rec['loaded'] and rep3['fresh'] == rec['fresh'] and set(rep3) == {'source', 'loaded', 'fresh'}
    res['3_default_warm_start_as_control'] = dict(passed=c3, loaded=rep3['loaded'], fresh=rep3['fresh'], recorded=rec)
    ok &= c3
    # 4 warm-up candidates without tracing
    g = torch.Generator().manual_seed(5)
    cand = torch.rand(30, 3, generator=g) * 63
    metric = torch.diag(torch.tensor([0.469, 0.469, 0.469]))
    pairs = T.patch_candidates(cand, metric, {})
    knn = D.candidate_pairs(cand @ metric.T)
    paths, traced = T.build_paths(cand, pairs, {}, None, None)
    s = torch.linspace(0, 1, T.SAMPLES)[None, :, None]
    chord = cand[pairs[:, 0]][:, None] * (1 - s) + cand[pairs[:, 1]][:, None] * s
    c4 = torch.equal(pairs, knn) and not bool(traced.any()) and torch.equal(paths, chord)
    res['4_warmup_candidates_knn_only'] = dict(passed=c4, pairs=len(pairs), knn_pairs=len(knn), traced=int(traced.sum()))
    ok &= c4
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


def compare(old, new, knn, report):
    rd = Path(old) / ENTRY / 'chk', Path(new) / ENTRY / 'chk', Path(knn) / ENTRY / 'chk'
    res = {}
    ro, rn, rk = rows(old), rows(new), rows(knn)
    res['training_jsonl_identical'] = ro == rn and len(ro) == 4
    so = torch.load(rd[0] / 'model.pt', map_location='cpu')['model']
    sn = torch.load(rd[1] / 'model.pt', map_location='cpu')['model']
    diff = [k for k in so if k not in sn or not torch.equal(so[k], sn[k])] + [k for k in sn if k not in so]
    res['model_tensors_identical'] = not diff
    res['model_tensor_differences'] = diff[:20]
    res['n_tensors'] = len(so)
    res['warm_start_json_identical'] = (rd[0] / 'warm-start.json').read_text() == (rd[1] / 'warm-start.json').read_text()
    fo, fn = json.loads((rd[0] / 'final.json').read_text()), json.loads((rd[1] / 'final.json').read_text())
    res['final_json_identical'] = fo == fn
    tf = lambda rr: [r['traced_pair_fraction'] for r in rr]  # noqa: E731
    res['traced_fraction_default'] = tf(rn)
    res['traced_fraction_warmup_knn_only'] = tf(rk)
    res['default_warmup_traces'] = all(v > 0 for v in tf(rn)[:2])
    res['knn_only_warmup_untraced_then_traced'] = all(v == 0 for v in tf(rk)[:2]) and all(v > 0 for v in tf(rk)[2:])
    res['knn_only_predicted_candidates'] = [r['predicted_candidates'] for r in rk]
    keys = ('training_jsonl_identical', 'model_tensors_identical', 'warm_start_json_identical', 'final_json_identical',
            'default_warmup_traces', 'knn_only_warmup_untraced_then_traced')
    res['all_passed'] = all(res[k] for k in keys)
    prev = json.loads(Path(report).read_text()) if Path(report).exists() else {}
    prev['compare_old_new'] = res
    Path(report).write_text(json.dumps(prev, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return res['all_passed']


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--side', choices=('old', 'new'), required=True)
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--warmup-knn-only', action='store_true')
    u = sub.add_parser('units')
    u.add_argument('--report', required=True)
    c = sub.add_parser('compare')
    c.add_argument('old')
    c.add_argument('new')
    c.add_argument('knn')
    c.add_argument('--report', required=True)
    a = ap.parse_args()
    if a.cmd == 'train':
        assert not (a.side == 'old' and a.warmup_knn_only)
        train(a.side, a.out, a.warmup_knn_only)
    elif a.cmd == 'units':
        sys.exit(0 if units(a.report) else 1)
    else:
        sys.exit(0 if compare(a.old, a.new, a.knn, a.report) else 1)


if __name__ == '__main__':
    main()
