#!/usr/bin/env python3
"""Inputs for a volume-level edge head (2 Dec 2026, GPU; docs/research/parse_dvg_20261128.md, "New edge head"). The
patch model is frozen. Each volume is decoded exactly as Direction 1 (scripts/direction1_volume_decode_20261202.py:
averaged maps, nodes once at the node threshold, whole-volume tracing), and for EVERY traced candidate pair (no 16-NN
fallback; no score floor) this writes what an edge head reads:
  corridor   the 32 averaged feature channels sampled in the 24 x 11 x 11 tube along the path (fp16), the input of the
             frozen corridor CNN;
  extra      the 71 scalars the frozen edge head adds (chord length / 64, chord direction / 64, features and heat at the
             two nodes, arc length / 64), in its order;
  gap        5 statistics of the AVERAGED centreline probability along the path (T.gap_statistics: mean, min, share
             < 0.5, longest run < 0.5, mean log traversal cost), never seen by the frozen head;
  frozen_logit / curves_mm   the frozen edge head's logit and the frozen geometry head's curve (compressed as the run).
Check (first volume): the frozen logit recomputed from the stored corridor + extra equals the one computed in place.
usage: d1_pairs_dump_20261202.py <entry> <run> --out DIR [--split val|train] [--first K] [--subjects N] [--node-threshold T]
"""
import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import direction1_volume_decode_20261202 as D1  # noqa: E402
import fused_volume_decode_20261130 as FV  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
from node_heatmap_probe_20261030 import PLAN  # noqa: E402
from oracle_geometry_20261030 import to_mm  # noqa: E402

SIZE = 64


def crop_grid(shape, pts):
    lo = torch.minimum(pts.amin(0).floor().long().clamp_min(0), shape - 2)
    hi = torch.maximum(torch.minimum(pts.amax(0).ceil().long() + 2, shape), lo + 2)
    return lo, hi


@torch.no_grad()
def pair_inputs(model, feat, heat, prob, paths):
    """(corridor (P,C,L,S,S), extra (P,71), gap (P,5)) read from the averaged volume maps, as D1.path_features."""
    a, b = paths[:, 0], paths[:, -1]
    p24 = T.resample(paths, T.L)
    t, u, w = T.frames(p24)
    o = torch.linspace(-model.radius, model.radius, T.S, device=paths.device)
    pts = p24[:, :, None, None] + o[None, None, :, None, None] * u[:, :, None, None] + o[None, None, None, :, None] * w[:, :, None, None]
    shape = torch.tensor(feat.shape[1:], device=paths.device)
    lo, hi = crop_grid(shape, torch.cat([pts.reshape(-1, 3), paths.reshape(-1, 3)], 0))
    box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
    crop = feat[(slice(None),) + box].float()
    hc, pc = heat[box].float()[None], prob[box].float()
    den = (hi - lo - 1).float()
    g = ((pts - lo) / den * 2 - 1).flip(-1)
    corridor = F.grid_sample(crop[None], g[None].reshape(1, -1, T.S, T.S, 3), align_corners=True)
    corridor = corridor.view(crop.shape[0], len(paths), T.L, T.S, T.S).transpose(0, 1)
    ge = ((torch.stack([a, b], 1) - lo) / den * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
    point = F.grid_sample(torch.cat([crop, hc], 0)[None], ge, align_corners=True).view(crop.shape[0] + 1, len(paths), 2)
    d = b - a
    arc = (paths[:, 1:] - paths[:, :-1]).norm(dim=-1).sum(-1, keepdim=True)
    extra = torch.cat([d.norm(dim=-1, keepdim=True) / SIZE, d / SIZE, point[:-1].permute(1, 2, 0).reshape(len(paths), -1), point[-1], arc / SIZE], -1)
    gp = ((paths - lo) / den * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
    pp = F.grid_sample(pc[None, None], gp, align_corners=True).view(len(paths), -1)
    low = pp < T.TAU
    run = torch.zeros(len(paths), device=pp.device)
    best = torch.zeros_like(run)
    for j in range(pp.shape[1]):
        run = (run + 1) * low[:, j]
        best = torch.maximum(best, run)
    gap = torch.stack([pp.mean(1), pp.min(1).values, low.float().mean(1), best / pp.shape[1], torch.log(1.0 / (pp + 0.05)).mean(1)], 1)
    return corridor, extra, gap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--split', choices=('val', 'train'), default='val')
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--node-threshold', type=float, default=0.2)
    ap.add_argument('--nms', type=int, default=5)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)  # inference only
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)
    D.NMS, D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = a.nms, True, False
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    source_root, maximum_stride, normalization = Path(gen['source_root']), gen['maximum_stride'], gen['normalization']
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    patients = sorted({index[i]['patient_id'] for i in plan['val_ids' if a.split == 'val' else 'train_ids']})
    patients = patients[a.first:a.first + a.subjects] if a.subjects else patients[a.first:]
    device = 'cuda'
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32)).to(device)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location=device)['model'])
    model.eval()
    a.out.mkdir(parents=True, exist_ok=True)
    t_node = round(a.node_threshold, 4)
    print(f'{a.entry} {a.run}: {a.split} {len(patients)} volumes {patients}, node {t_node}, nms {a.nms}, {torch.cuda.get_device_name(0)} '
          f'on {platform.node()}', flush=True)
    checked = False
    for patient in patients:
        t0 = time.perf_counter()
        raw = nib.load(str(source_root / 'raw' / f'{patient}.nii.gz'))
        A = raw.affine[:3, :3]
        metric = (A @ np.diag([SIZE] * 3)).astype(np.float32)
        volume = P.normalise(raw, normalization)
        axes = P.grid_starts(volume.shape, 'overlap', maximum_stride)
        starts = [(d, h, w) for d in axes[0] for h in axes[1] for w in axes[2]]
        heat_nodes, heat_feat, off, prob, feat = D1.fuse(model, volume, starts, metric, patient, a, device)
        nodes, node_scores = FV.global_nodes(heat_nodes, off, t_node, a.nms)
        lo, m, dist, label, weight, sweeps = D1.regions(prob, nodes)
        con = D1.contacts(m, dist, label, weight)
        pairs = torch.tensor(sorted(con), dtype=torch.long, device=device).reshape(-1, 2)
        paths, traced = D1.build_paths(nodes, pairs, con, dist, label, lo)
        del m, dist, label, weight
        torch.cuda.empty_cache()
        Am = torch.as_tensor(A, dtype=torch.float32, device=device)
        n = len(pairs)
        cor = np.zeros((n, feat.shape[0], T.L, T.S, T.S), np.float16)
        ext = np.zeros((n, 71), np.float32)
        gap = np.zeros((n, 5), np.float32)
        logit = np.zeros(n, np.float32)
        curves = np.zeros((n, T.SAMPLES, 3), np.float32)
        for idx in D1.chunks(paths):
            ix = torch.tensor(idx, device=device)
            p = paths[ix]
            c, e, g = pair_inputs(model, feat, heat_feat, prob, p)
            x = torch.cat([model.corridor(c).flatten(1), e], -1)
            interior = T.choose_interior(to_mm(p, Am[None].expand(len(p), 3, 3)), traced[ix], T.voxel_size(Am))
            cv = model.path_curves(x, p, interior, traced[ix])
            if T.MODE['compress_tol']:
                cv, _ = T.compress_curves(cv, T.MODE['compress_tol'], interior)
            lg = model.edge_head(x).squeeze(-1)
            if not checked:  # the in-place path_features of Direction 1 must give the same logit
                ref = model.edge_head(D1.path_features(model, feat, heat_feat, p)).squeeze(-1)
                diff = float((ref - lg).abs().max())
                print(f'CHECK {patient}: frozen logit from stored inputs vs Direction 1 path_features, max abs diff {diff:.2e}', flush=True)
                if diff > 1e-3:
                    raise SystemExit('CHECK FAILED')
                checked = True
            ii = np.asarray(idx)
            cor[ii] = c.half().cpu().numpy()
            ext[ii] = e.cpu().numpy()
            gap[ii] = g.cpu().numpy()
            logit[ii] = lg.cpu().numpy()
            curves[ii] = (cv @ Am.T).cpu().numpy()
        np.savez(a.out / f'{patient}.npz', corridor=cor, extra=ext, gap=gap, frozen_logit=logit, curves_mm=curves, pairs=pairs.cpu().numpy(),
                 nodes_mm=(nodes @ Am.T).cpu().numpy(), node_scores=node_scores.cpu().numpy(), A=A, node_threshold=t_node)
        print(f'{patient}: {len(nodes)} nodes, {n} traced pairs ({int((logit > np.log(0.7 / 0.3)).sum())} frozen >= 0.70), sweeps {sweeps}, '
              f'{time.perf_counter() - t0:.0f} s, file {(a.out / f"{patient}.npz").stat().st_size / 1e6:.0f} MB', flush=True)
        del heat_nodes, heat_feat, off, prob, feat
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
