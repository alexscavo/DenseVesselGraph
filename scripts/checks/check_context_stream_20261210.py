#!/usr/bin/env python3
"""CPU checks of the T2 context stream (10 Dec 2026; scripts/context_stream_20261210.py, --context-stream).

Run as three processes (cluster/jean_zay/check_context_stream_cpu.slurm):
  --side old --out F   the code as it was before the T2 edits (experiments/t2pilot_20261210/code_before: the six edited
                       files, imported in place of the current ones) computes a fixed set of outputs;
  --side new --out F   the current code computes the same outputs, with every new option at its default, plus the
                       context-stream unit checks below;
  --compare OLD NEW    every saved tensor must be bit-identical.
Default-path outputs (identical required):
  * DenseGraph (spline, unet_wide) built after the same seed: every state-dict tensor; forward_image on a fixed input;
    decoding_output with flip averaging;
  * the trained joint-radius stage-2 model (traced_unet_wide_long_radius_r1208): T.predict rows (nodes, scores, pairs,
    edge scores, curves) on 4 validation patches with the adopted decoding (flip-averaged heat and edges, NMS 5);
  * SyntheticMRIDataset items (augmented: quarter turns + flips + image noise, seeded; and unaugmented) from the radius
    cache (no context files) and, with --cache, from the T2 cache with the context stream off (keys present but unread).
Context-stream checks (new side; fail = exit 1):
  1 unet_features(unet, x) followed by final_conv == unet(x) exactly (MONAI BasicUNet forward reproduced);
  2 context_to_fine: a context map equal to its own index along each axis becomes (i + 94.5) / 4 on fine voxel i;
  3 a context model: output and auxiliary logit shapes, gradients reach the context U-Net, the widened final conv,
    a non-context model rejects 2-channel input and a context model 1-channel input;
  4 configure_node_ideas: the flag from --context-stream, inherited from an --init-from checkpoint, and read back for
    --evaluate-only; loader flag set with it;
  with --cache (the T2 cache): 5 loader with the context stream on, augmented (quarter turns + flips, image noise off):
    the 4^3 block average of the fine channel equals the central 16^3 of the context channel (<= 2e-3), and GT nodes
    land on the coarse GT centreline (context_line voxel within one context voxel) as often as without augmentation;
    6 the decoder's window input (predict_volume_grid GridPatches(context=True)) equals the loader's unaugmented input
    bit for bit on stored patches of one patient.
"""
import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BEFORE = ROOT / 'experiments/t2pilot_20261210/code_before'
RUNS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030')
JOINT = RUNS / 'PARSE-simp2/traced_unet_wide_long_radius_r1208'
RADIUS_ROOT = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/radius_cache_20261208')
FG = 0.33335259556770325


def setup(side):
    sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
    if side == 'old':
        import data.loaders  # noqa: F401  (package first; then the old loader module replaces the current one)
        spec = importlib.util.spec_from_file_location('data.loaders.synthetic_mri', BEFORE / 'synthetic_mri.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules['data.loaders.synthetic_mri'] = mod
        spec.loader.exec_module(mod)
        data.loaders.synthetic_mri = mod  # the package attribute too (from data.loaders import synthetic_mri)
        sys.path.insert(0, str(BEFORE))  # dense_graph / traced / node_heatmap_probe / predict_volume_grid / decoder
    import dense_graph_20261030 as D
    import dense_graph_traced_20261030 as T
    import node_heatmap_probe_20261030 as NHP
    from data.loaders import synthetic_mri as SM
    assert (Path(D.__file__).parent == BEFORE) == (side == 'old'), D.__file__
    assert (Path(SM.__file__).parent == BEFORE) == (side == 'old'), SM.__file__
    return D, T, NHP, SM


def dataset(SM, root, split, ids, augment, flip=False, context=None):
    from data.loaders.discovery import discover_synthetic_mri
    by = {r.sample_id: r for r in discover_synthetic_mri(Path(root), split)}
    ds = SM.SyntheticMRIDataset([by[i] for i in ids], augment=augment, zoom_range=None, spline_controls=8, foreground_mean=FG, flip=flip)
    ds.sdf_target = False
    if context is not None:  # as make_dataset does on the new side
        ds.context_stream = context
    return ds


def items(ds, seed):
    ds.rng = random.Random(seed)
    if ds.intensity_transform is not None and hasattr(ds.intensity_transform, 'set_random_state'):
        ds.intensity_transform.set_random_state(seed=seed)
    out = []
    for k in range(len(ds)):
        img, seg, nodes, edges, geom, _ = ds[k]
        d = dict(image=img[0], seg=seg[0], nodes=nodes[0], edges=edges[0])
        d.update({f'g_{key}': v for key, v in (geom[0] or {}).items() if torch.is_tensor(v)})
        out.append(d)
    return out


def ids_of(root, split, n):
    return sorted(p.stem for p in (Path(root) / split / 'spline').glob('*.npz'))[:n]


def default_outputs(side, cache):
    D, T, NHP, SM = setup(side)
    res = {}
    torch.manual_seed(0)
    m = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32).eval()
    res['densegraph_state'] = {k: v.clone() for k, v in m.state_dict().items()}
    x = torch.randn(2, 1, 64, 64, 64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        out = m.forward_image(x)
        D.FLIP_AVERAGE = True
        dec = D.decoding_output(m, x, out)
        D.FLIP_AVERAGE = False
    res['densegraph_out'], res['densegraph_flipavg'] = out, dec
    # the trained joint-radius model, adopted patch decoding
    final = json.loads((JOINT / 'final.json').read_text())
    T.apply_saved_mode(final)
    from argparse import Namespace
    ns = Namespace(evaluate_only=True, backbone=None, sigma=None, nms=None)
    D.configure_node_ideas(ns, JOINT)
    D.resolve_heat(ns, JOINT)
    D.NMS, D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = 5, True, True
    model = T.TracedDenseGraph(gap_features=False, two_hop=False, passthrough=False, backbone='unet_wide', feature_channels=32)
    model.load_state_dict(torch.load(JOINT / 'model.pt', map_location='cpu')['model'])
    model.eval()
    vids = ids_of(RADIUS_ROOT, 'val', 64)
    pick =[i for i in vids if len(np.load(RADIUS_ROOT / 'val' / 'spline' / f'{i}.npz')['nodes']) >= 6][:4]
    ds = dataset(SM, RADIUS_ROOT, 'val', pick, augment=False)
    rows = T.predict(model, ds, 'cpu', 0.3, 0, batch=2)
    for k, r in enumerate(rows):
        for key in ('nodes', 'node_scores', 'pairs', 'edge_scores', 'curves'):
            if r.get(key) is not None:
                res[f'predict_{k}_{key}'] = torch.as_tensor(np.asarray(r[key]))
    D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = False, False
    res['predict_ids'] = pick
    # loader items
    tids = ids_of(RADIUS_ROOT, 'train', 400)[::50]
    for name, root in (('radius', RADIUS_ROOT),) + ((('t2cache', Path(cache)),) if cache else ()):
        rt = [i for i in tids if (Path(root) / 'train' / 'spline' / f'{i}.npz').exists()] or ids_of(root, 'train', 400)[::50]
        for aug, flip in ((False, False), (True, False), (True, True)):
            ds = dataset(SM, root, 'train', rt[:6], augment=aug, flip=flip, context=False if side == 'new' else None)
            for k, d in enumerate(items(ds, 7)):
                for key, v in d.items():
                    res[f'loader_{name}_{int(aug)}{int(flip)}_{k}_{key}'] = v
    return res, (D, T, NHP, SM)


def fail(msg):
    print('CHECK FAILED:', msg, flush=True)
    raise SystemExit(1)


def context_checks(mods, cache):
    D, T, NHP, SM = mods
    from monai.networks.nets import BasicUNet
    report = {}
    # 1. BasicUNet forward reproduced
    torch.manual_seed(3)
    u = BasicUNet(spatial_dims=3, in_channels=1, out_channels=37, features=D.WIDTHS['unet_wide']).eval()
    x = torch.randn(1, 1, 32, 32, 32)
    with torch.no_grad():
        same = torch.equal(u.final_conv(D.unet_features(u, x)), u(x))
    report['unet_features_reproduces_forward'] = same
    if not same:
        fail('unet_features + final_conv != BasicUNet.forward')
    # 2. context_to_fine alignment
    k = torch.arange(64, dtype=torch.float32)
    c = torch.stack([k[:, None, None].expand(64, 64, 64), k[None, :, None].expand(64, 64, 64), k[None, None, :].expand(64, 64, 64)])[None]
    f = D.context_to_fine(c)
    want = (k + 94.5) / 4
    err = max(float((f[0, 0] - want[:, None, None]).abs().max()), float((f[0, 1] - want[None, :, None]).abs().max()),
              float((f[0, 2] - want[None, None, :]).abs().max()))
    report['context_to_fine_max_err'] = err
    if not (tuple(f.shape) == (1, 3, 64, 64, 64) and err < 1e-5):
        fail(f'context_to_fine misaligned (shape {tuple(f.shape)}, max err {err})')
    # 3. a context model
    D.CONTEXT_STREAM = True
    torch.manual_seed(0)
    m = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32)
    D.CONTEXT_STREAM = False
    plain = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32)
    xin = torch.randn(2, 2, 64, 64, 64)
    out = m.forward_image(xin)
    shapes = dict(out=tuple(out.shape), aux=tuple(m.last_context_logit.shape), final_conv=tuple(m.unet.final_conv.weight.shape))
    report['context_model'] = dict(shapes=shapes, parameters=sum(p.numel() for p in m.parameters()),
                                   context_parameters=sum(p.numel() for p in m.context_unet.parameters()),
                                   plain_parameters=sum(p.numel() for p in plain.parameters()))
    if shapes != dict(out=(2, 37, 64, 64, 64), aux=(2, 1, 64, 64, 64), final_conv=(37, 84, 1, 1, 1)):
        fail(f'context model shapes {shapes}')
    if abs(float(m.unet.final_conv.bias[0]) + 4.6) > 1e-6:
        fail('heat bias not -4.6 on the widened final conv')
    geom = [dict(context_line=(torch.rand(64, 64, 64) < 0.01).float()) for _ in range(2)]
    loss = D.context_aux_loss(m, geom, 'cpu') + out[:, :1].mean()
    loss.backward()
    g_ctx = sum(float(p.grad.abs().sum()) for p in m.context_unet.parameters() if p.grad is not None)
    g_fc = float(m.unet.final_conv.weight.grad[:, 56:].abs().sum())
    report['context_grad'] = dict(context_unet=g_ctx, final_conv_context_columns=g_fc)
    if not (g_ctx > 0 and g_fc > 0):
        fail('no gradient into the context stream')
    for model, bad in ((plain, torch.randn(1, 2, 64, 64, 64)), (m, torch.randn(1, 1, 64, 64, 64))):
        try:
            with torch.no_grad():
                model.forward_image(bad)
        except (RuntimeError, ValueError):
            continue
        fail(f'model accepted an input of the wrong channel count {tuple(bad.shape)}')
    with torch.no_grad():  # flip averaging flips both channels: averaging must run
        D.FLIP_AVERAGE = True
        m.eval()
        dec = D.decoding_output(m, xin[:1], m.forward_image(xin[:1]))
        D.FLIP_AVERAGE = False
    report['context_flip_average_shape'] = tuple(dec.shape)
    # 4. configure_node_ideas
    import tempfile
    from argparse import Namespace
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        torch.save(dict(model={}, args={'context_stream': 'True'}), tmp / 'model.pt')
        base = dict(vote=False, terminal_bag_mm=0.0, exit_nodes='keep', offset_mode='ball', offset_dense_weight=0.25, offset_head=False,
                    context_weight=0.5)
        D.configure_node_ideas(Namespace(evaluate_only=True), tmp)
        r1 = (D.CONTEXT_STREAM, NHP.CONTEXT_STREAM)
        ns = Namespace(evaluate_only=False, init_from=tmp / 'model.pt', context_stream=False, **base)
        D.configure_node_ideas(ns, tmp)
        r2 = (D.CONTEXT_STREAM, NHP.CONTEXT_STREAM, ns.context_stream)
        ns = Namespace(evaluate_only=False, init_from=None, context_stream=False, **base)
        D.configure_node_ideas(ns, tmp)
        r3 = (D.CONTEXT_STREAM, NHP.CONTEXT_STREAM)
        ns = Namespace(evaluate_only=False, init_from=None, context_stream=True, **base)
        D.configure_node_ideas(ns, tmp)
        r4 = (D.CONTEXT_STREAM, NHP.CONTEXT_STREAM)
    D.CONTEXT_STREAM = NHP.CONTEXT_STREAM = False
    report['configure'] = dict(evaluate_only=r1, inherited=r2, off=r3, on=r4)
    if not (r1 == (True, True) and r2 == (True, True, True) and r3 == (False, False) and r4 == (True, True)):
        fail(f'configure_node_ideas flags {report["configure"]}')
    if not cache:
        return report
    # 5. loader with the context stream on the T2 cache
    cache = Path(cache)
    import context_stream_20261210 as CS
    ids = ids_of(cache, 'train', 100000)
    rng = np.random.default_rng(0)
    pick = [ids[i] for i in sorted(rng.choice(len(ids), min(24, len(ids)), replace=False))]
    res5 = {}
    for aug, flip in ((False, False), (True, False), (True, True)):
        ds = dataset(SM, cache, 'train', pick, augment=aug, flip=flip, context=True)
        ds.intensity_transform = (lambda im: im) if aug else None
        diffs, hit, tot = [], 0, 0
        for seed in range(3 if aug else 1):
            ds.rng = random.Random(100 + seed)
            for kk in range(len(ds)):
                img, _, nodes, _, geom, _ = ds[kk]
                im = img[0] + FG
                if tuple(im.shape) != (2, 64, 64, 64) or 'context_line' not in geom[0]:
                    fail(f'loader output {tuple(im.shape)} {sorted(geom[0])}')
                blk = im[0].reshape(16, 4, 16, 4, 16, 4).mean(dim=(1, 3, 5))
                diffs.append(float((blk - im[1][CS.CENTRE, CS.CENTRE, CS.CENTRE]).abs().max()))
                v = nodes[0][:, :3].numpy() * 64
                if len(v):
                    kc = np.floor((v + CS.MARGIN + 0.5) / CS.FACTOR).astype(int)
                    line = geom[0]['context_line'].numpy()
                    near = np.zeros(len(kc), bool)
                    for o in np.ndindex(3, 3, 3):
                        q = np.clip(kc + np.asarray(o) - 1, 0, 63)
                        near |= line[tuple(q.T)] > 0
                    hit += int(near.sum())
                    tot += len(near)
        res5[f'aug{int(aug)}_flip{int(flip)}'] = dict(centre_vs_block_max=max(diffs), gt_nodes_on_context_line=hit / max(1, tot), gt_nodes=tot)
    report['loader_context'] = res5
    base = res5['aug0_flip0']['gt_nodes_on_context_line']
    for key, r in res5.items():
        if r['centre_vs_block_max'] > 2e-3:
            fail(f'{key}: fine / context disagree after augmentation ({r["centre_vs_block_max"]})')
        if r['gt_nodes_on_context_line'] < 0.95 or abs(r['gt_nodes_on_context_line'] - base) > 0.02:
            fail(f'{key}: GT nodes on the context line {r["gt_nodes_on_context_line"]:.3f} (unaugmented {base:.3f})')
    # 6. decoder window input == loader input
    import csv
    import nibabel as nib
    import predict_volume_grid_20261112 as P
    index = {r['sample_id']: r for r in csv.DictReader((CS.INDEX).open())}
    patient = index[pick[0]]['patient_id']
    mine = [i for i in ids if index[i]['patient_id'] == patient][:6]
    vol = P.normalise(nib.load(str(CS.SRC / 'raw' / f'{patient}.nii.gz')), 'window_-1000_700_v1')
    starts = [tuple(int(index[i][k]) for k in ('start_d', 'start_h', 'start_w')) for i in mine]
    gp = P.GridPatches(vol, starts, np.eye(3), patient, context=True)
    ds = dataset(SM, cache, 'train', mine, augment=False, context=True)
    equal = [bool(torch.equal(gp.image(k), ds[k][0][0])) for k in range(len(mine))]
    report['decoder_input_equals_loader'] = dict(patient=patient, patches=len(mine), equal=equal)
    if not all(equal):
        fail(f'GridPatches(context=True) differs from the loader: {equal}')
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--side', choices=('old', 'new'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--cache', help='the T2 cache (or its smoke build) for the loader checks')
    ap.add_argument('--compare', nargs=2, type=Path)
    ap.add_argument('--report', type=Path)
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.compare:
        old, new = (torch.load(p) for p in a.compare)
        keys = sorted(set(old) | set(new))
        bad = []
        n = 0
        for k in keys:
            if k not in old or k not in new:
                bad.append((k, 'missing'))
                continue
            x, y = old[k], new[k]
            if isinstance(x, dict):
                for kk in sorted(set(x) | set(y)):
                    n += 1
                    if kk not in x or kk not in y or not torch.equal(x[kk], y[kk]):
                        bad.append((f'{k}.{kk}', 'differs'))
            elif torch.is_tensor(x):
                n += 1
                if not torch.equal(x, y):
                    bad.append((k, 'differs'))
            elif x != y:
                bad.append((k, 'differs'))
        print(f'compared {n} tensors in {len(keys)} entries: {len(bad)} differ', flush=True)
        rep = json.loads(a.report.read_text()) if a.report and a.report.exists() else {}
        rep['default_path_identical'] = dict(tensors=n, entries=len(keys), differ=bad[:50])
        if a.report:
            a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')
        if bad:
            fail(f'default path changed: {bad[:10]}')
        print('DEFAULT PATH IDENTICAL', flush=True)
        return
    res, mods = default_outputs(a.side, a.cache)
    torch.save(res, a.out)
    print(f'{a.side}: {len(res)} outputs saved to {a.out}', flush=True)
    if a.side == 'new':
        rep = context_checks(mods, a.cache)
        print(json.dumps(rep, indent=1, default=str), flush=True)
        if a.report:
            a.report.write_text(json.dumps(rep, indent=1, default=str) + '\n')
        print('CONTEXT CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
