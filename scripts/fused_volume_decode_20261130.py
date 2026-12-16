#!/usr/bin/env python3
"""Option 1 (30 Nov 2026, GPU): decode whole volumes from the AVERAGED outputs of the overlapping patches, instead of
decoding every patch and stitching the pieces (docs/research/parse_dvg_20261128.md, "Connectivity"). No retraining:
the trained model, its node / edge heads and its tracing code are used unchanged; only what they are fed changes.

1. Fuse. The model runs on every position of the dataset's overlap grid (same normalisation and crops as
   scripts/predict_volume_grid_20261112.py). Its outputs are averaged into whole-volume maps with the usual
   sliding-window weights (a Gaussian centred on each patch, sigma = 64/8 voxels, normalised by the summed weights):
   node heat (probability), sub-voxel offsets, centreline probability and the 32 feature channels. Every patch that
   sees a voxel contributes to it (the stitcher keeps only the patch whose core contains it).
2. Nodes, once. Peaks of the fused heat over the whole volume (window NMS^3, heat >= the node threshold), positioned
   with the fused offsets: one global id each.
3. Edges, in windows. The volume is tiled by 64^3 windows that share their face slices (starts 0, 63, 126, ...);
   each window is a crop of the fused maps and is decoded by the model's own stage 2 code (T.traced_pairs,
   T.patch_candidates, T.build_paths, model.path_features / path_curves / edge_head, T.choose_interior,
   T.compress_curves) with the global nodes inside it as seeds, plus CROSSING POINTS where the fused centreline
   (probability >= T.TAU) crosses its internal faces: one per 2D connected component of the face slice, at its
   probability-weighted centroid. A crossing point is computed once from the shared face slice, so the two windows on
   either side get the same point with the same id: pieces join by identity, without any matching or tolerance.
   Edges with score >= the edge threshold are kept; a pair proposed by two windows (nodes on a shared face) keeps the
   mean logit.
Output, one pickle per volume: nodes (mm; protected = global node, unprotected = crossing point), kept edges
(a, b, score, 64-sample curve in mm), counts and timings. Assembly, the 2 mm cleaning and scoring are on CPU
(scripts/fused_volume_score_20261130.py), exactly as for the stitched graphs.
Known risk (why it is measured, not assumed): the edge head was trained on patches whose boundary nodes sit on the
patch face; a crossing point sits mid-vessel in every patch that saw it, so edges ending there may score differently.
usage: fused_volume_decode_20261130.py <entry> <run> --out DIR [--subjects N] [--nms K] [--flip-nodes] [--split val]
"""
import argparse
import csv
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate  # noqa: E402
from oracle_geometry_20261030 import to_mm  # noqa: E402

SIZE, STEP = 64, 63  # windows share one face slice
SIGMA = SIZE / 8


def gauss_cube(device):
    x = torch.arange(SIZE, device=device, dtype=torch.float32) - (SIZE - 1) / 2
    g = torch.exp(-x ** 2 / (2 * SIGMA ** 2))
    cube = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return (cube / cube.max()).clamp_min(1e-4)


@torch.no_grad()
def fuse(model, volume, starts, metric, patient, a, device):
    shape = volume.shape
    g = gauss_cube(device)
    wsum = torch.zeros(shape, device=device)
    for d, h, w in starts:
        wsum[d:d + SIZE, h:h + SIZE, w:w + SIZE] += g
    heat = torch.zeros(shape, device=device)
    prob = torch.zeros(shape, device=device)
    off = torch.zeros((3,) + tuple(shape), device=device)
    feat = torch.zeros((model.fc,) + tuple(shape), device=device, dtype=torch.float16)
    ds = P.GridPatches(volume, starts, metric, patient)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, collate_fn=collate)
    k = 0
    for images, _, _, _ in loader:
        images = images.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model.forward_image(images)
            out = D.decoding_output(model, images, out)  # flip-averaged node heat only with --flip-nodes
        out = out.float()
        for b in range(len(images)):
            d, h, w = starts[k]
            k += 1
            sl = (slice(d, d + SIZE), slice(h, h + SIZE), slice(w, w + SIZE))
            wt = g / wsum[sl]
            heat[sl] += wt * out[b, 0].sigmoid()
            off[(slice(None),) + sl] += wt * out[b, 1:4]
            prob[sl] += wt * out[b, 4].sigmoid()
            feat[(slice(None),) + sl] += (wt * out[b, 5:]).half()
    return heat, off, prob, feat


@torch.no_grad()
def global_nodes(heat, off, threshold, nms):
    keep = (heat == F.max_pool3d(heat[None, None], nms, 1, nms // 2)[0, 0]) & (heat >= threshold)
    idx = keep.nonzero()
    pos = idx.float() + off[:, idx[:, 0], idx[:, 1], idx[:, 2]].T
    hi = torch.tensor(heat.shape, device=heat.device, dtype=torch.float32) - 0.5
    return pos.clamp(min=-0.5).minimum(hi), heat[keep]


def window_starts(n):
    return list(range(0, max(n - 1, 1), STEP))


def crossings(prob, wins):
    """Crossing points on every internal shared face slice: (axis, face index, positions (m,3) voxels)."""
    out = []
    p = prob.cpu().numpy()
    for ax in range(3):
        for f in wins[ax][1:]:
            sl = np.take(p, f, axis=ax)
            lab, n = ndimage.label(sl >= T.TAU, structure=np.ones((3, 3)))
            if not n:
                continue
            idx = np.arange(1, n + 1)
            wsum = ndimage.sum(sl, lab, idx)
            cs = [ndimage.sum(sl * c, lab, idx) / wsum for c in np.indices(sl.shape)]
            pts = np.zeros((n, 3))
            other = [k for k in range(3) if k != ax]
            pts[:, ax] = f
            pts[:, other[0]], pts[:, other[1]] = cs[0], cs[1]
            out.append((ax, f, pts))
    return out


def crop(x, ws):
    """x [..., D, H, W] -> [..., 64, 64, 64] starting at ws, zero-padded beyond the volume."""
    sh = x.shape[-3:]
    sl = tuple(slice(s, min(s + SIZE, n)) for s, n in zip(ws, sh))
    c = x[(Ellipsis,) + sl]
    pad = []
    for s, n in reversed(list(zip(ws, sh))):
        pad += [0, SIZE - (min(s + SIZE, n) - s)]
    return F.pad(c, pad) if any(pad) else c


@torch.no_grad()
def decode_windows(model, heat, prob, feat, nodes_vox, cross_vox, A, a, device):
    """Stage 2 of the model in every window that holds >= 2 seeds; returns {(i, j): [logits], curve} on global ids."""
    shape = heat.shape
    wins = [window_starts(n) for n in shape]
    allp = torch.cat([nodes_vox, cross_vox.to(device)], 0) if len(cross_vox) else nodes_vox
    metric = torch.as_tensor(A, dtype=torch.float32, device=device)
    jobs = []
    for d in wins[0]:
        for h in wins[1]:
            for w in wins[2]:
                ws = torch.tensor([d, h, w], device=device, dtype=torch.float32)
                inside = ((allp >= ws - 0.5) & (allp <= ws + SIZE - 0.5)).all(1)
                ids = inside.nonzero().squeeze(1)
                if len(ids) >= 2:
                    assert len(ids) < 1024, f'window {(d, h, w)}: {len(ids)} seeds (T.traced_pairs keys hold < 1024)'
                    jobs.append(((d, h, w), ids))
    edges, n_cand = {}, 0
    for k0 in range(0, len(jobs), a.batch):
        chunk = jobs[k0:k0 + a.batch]
        pb = torch.stack([crop(prob, ws) for ws, _ in chunk])
        seeds = [allp[ids] - torch.tensor(ws, device=device, dtype=torch.float32) for ws, ids in chunk]
        contacts, dist, label = T.traced_pairs(pb, seeds)
        for b, (ws, ids) in enumerate(chunk):
            p = seeds[b]
            fb, hb = crop(feat, ws).float(), crop(heat, ws)[None]
            pairs = T.patch_candidates(p, metric, contacts[b])
            if not len(pairs):
                continue
            paths, traced = T.build_paths(p, pairs, contacts[b], dist[b], label[b])
            x = model.path_features(fb, hb, paths, pb[b])
            interior = T.choose_interior(to_mm(paths, metric[None].expand(len(paths), 3, 3)), traced, T.voxel_size(metric))
            curves = model.path_curves(x, paths, interior, traced)
            if T.MODE['compress_tol']:
                curves, _ = T.compress_curves(curves, T.MODE['compress_tol'], interior)
            logit = model.edge_head(x).squeeze(-1).double().cpu().numpy()
            n_cand += len(pairs)
            gid = ids.cpu().numpy()
            cv = (curves + torch.tensor(ws, device=device, dtype=torch.float32)).cpu().numpy()
            for q, (i, j) in enumerate(pairs.cpu().numpy()):
                key = (int(gid[i]), int(gid[j]))
                c = cv[q] if key[0] < key[1] else cv[q][::-1]
                key = (min(key), max(key))
                if key in edges:
                    edges[key][0].append(float(logit[q]))
                else:
                    edges[key] = ([float(logit[q])], c)
    return edges, len(jobs), n_cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--split', choices=('val', 'train'), default='val')
    ap.add_argument('--subjects', type=int, default=0)
    ap.add_argument('--nms', type=int, default=None, help="node NMS window; default the run's trained window")
    ap.add_argument('--flip-nodes', action='store_true', help='node heat averaged over the 8 flips before fusing')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)
    assert not (T.MODE['two_hop'] or T.MODE['passthrough'] or T.MODE['roles']), T.MODE
    nms = int(final.get('nms', D.NMS_DEFAULT)) if a.nms is None else int(a.nms)
    D.NMS, D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = nms, bool(a.flip_nodes), False
    node_t, edge_t = final['thresholds']['node'], final['thresholds']['edge']  # the run's own (training monitor)
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    source_root, maximum_stride, normalization = Path(gen['source_root']), gen['maximum_stride'], gen['normalization']
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    patients = sorted({index[i]['patient_id'] for i in plan['val_ids' if a.split == 'val' else 'train_ids']})
    patients = patients[:a.subjects] if a.subjects else patients
    device = 'cuda'
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32)).to(device)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location=device)['model'])
    model.eval()
    a.out.mkdir(parents=True, exist_ok=True)
    print(f'{a.entry} {a.run}: {a.split} {len(patients)} volumes, nms {nms}, flip nodes {a.flip_nodes}, thresholds {node_t}/{edge_t}, '
          f'sigma {SIGMA}, {torch.cuda.get_device_name(0)} on {platform.node()}', flush=True)
    for patient in patients:
        t0 = time.perf_counter()
        raw = nib.load(str(source_root / 'raw' / f'{patient}.nii.gz'))
        A = raw.affine[:3, :3]
        metric = (A @ np.diag([SIZE] * 3)).astype(np.float32)
        volume = P.normalise(raw, normalization)
        axes = P.grid_starts(volume.shape, 'overlap', maximum_stride)
        starts = [(d, h, w) for d in axes[0] for h in axes[1] for w in axes[2]]
        heat, off, prob, feat = fuse(model, volume, starts, metric, patient, a, device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        nodes, scores = global_nodes(heat, off, node_t, nms)
        wins = [window_starts(n) for n in heat.shape]
        cr = crossings(prob, wins)
        cross = torch.tensor(np.concatenate([c[2] for c in cr]) if cr else np.zeros((0, 3)), dtype=torch.float32)
        t2 = time.perf_counter()
        edges, n_win, n_cand = decode_windows(model, heat, prob, feat, nodes, cross, A, a, device)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        allv = np.concatenate([nodes.cpu().numpy(), cross.numpy()]) if len(cross) else nodes.cpu().numpy()
        kept = []
        for (i, j), (logits, c) in edges.items():
            s = 1 / (1 + np.exp(-np.mean(logits)))
            if s >= edge_t:
                kept.append((i, j, float(s), len(logits), c @ A.T))
        doc = dict(patient=patient, entry=a.entry, run=a.run, A=A.tolist(), nms=nms, flip_nodes=a.flip_nodes, thresholds=dict(node=node_t, edge=edge_t),
                   sigma=SIGMA, nodes_mm=allv @ A.T, protected=np.r_[np.ones(len(nodes), bool), np.zeros(len(cross), bool)],
                   node_scores=scores.cpu().numpy(), edges=kept, n_global=int(len(nodes)), n_crossing=int(len(cross)), windows=n_win,
                   candidates=n_cand, pairs_scored=len(edges), pairs_two_windows=int(sum(len(v[0]) > 1 for v in edges.values())),
                   seconds=dict(fuse=t1 - t0, nodes_crossings=t2 - t1, windows=t3 - t2), positions=len(starts), shape=list(volume.shape))
        (a.out / f'{patient}.pkl').write_bytes(pickle.dumps(doc))
        print(f'{patient}: {len(starts)} positions, {len(nodes)} nodes, {len(cross)} crossing points, {n_win} windows, {n_cand} candidates, '
              f'{len(kept)} kept edges ({doc["pairs_two_windows"]} pairs seen by two windows); fuse {t1 - t0:.0f} s, '
              f'nodes {t2 - t1:.0f} s, windows {t3 - t2:.0f} s', flush=True)
        del heat, off, prob, feat
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
