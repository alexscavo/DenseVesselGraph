#!/usr/bin/env python3
"""Direction 1 (2 Dec 2026, GPU): stitch the MAPS, decode the graph ONCE on the whole volume (docs/research/
parse_dvg_20261128.md, "New stitching approaches"). The patch model is frozen: its U-Net, edge head and geometry head
are used unchanged; no retraining, no new parameters.

Option 1 (30 Nov) already averaged the patch outputs into whole-volume maps and found nodes once, but it then decoded
edges in 64^3 windows joined by "crossing points" on the window faces, and those crossing points were the weak link.
Here nothing is decoded per window:
1. Fuse. The model runs on every overlap-grid position (as scripts/predict_volume_grid_20261112.py). Its outputs are
   averaged into volume maps with Gaussian sliding-window weights (sigma 8 voxels, as option 1): node heat averaged
   over the 8 axis flips (the adopted node decoding), the single-pass heat (what the edge head reads at the two
   endpoints, as in T.predict), sub-voxel offsets, centreline probability, the 32 feature channels.
2. Nodes, once: peaks of the flip-averaged heat in a 5^3 window above the node threshold (the adopted NMS).
3. Candidates, once: the model's own stage-2 rule on the WHOLE volume. Geodesic Voronoi regions of all nodes inside
   the averaged centreline mask (probability >= T.TAU, plus T.SEED_RADIUS balls around the nodes, step cost
   1 / (p + 0.05)), computed by the same Bellman-Ford relaxation as T.geodesic_regions; two nodes are a traced pair
   when their regions touch (cheapest contact kept), plus the 16 nearest neighbours (in mm) as the model's own
   fallback (MODE['knn_fallback'] of the run). Paths read back by steepest descent as T.build_paths.
4. Scores and curves: features sampled along each path from the averaged feature maps (T.TracedDenseGraph.
   path_features, with crops of the volume maps instead of a 64^3 patch: same corridor, same scalar features with the
   same 64-voxel units), the frozen edge head (P(edge)) and geometry head (curve), output compression of the run.
Every candidate with P(edge) >= KEEP is saved with its score, so the edge threshold is chosen at scoring time, and the
whole decode is repeated for each node threshold of --node-thresholds (thresholds are chosen on training volumes by
scripts/stitch_select_20261202.py; validation only measures).
Differences from the adopted per-patch decoding, kept by design for this first test: edge logits are single pass (the
adopted decoding averages them over 8 flips; a volume version needs 7 more fusions), so any gain is conservative.
Also written: the averaged centreline probability of each volume (uint8, p * 255) for the centreline-guided stitcher.
Check (--check): on one patch with >= 2 nodes, the whole-volume functions run on that 64^3 patch alone must reproduce
T.traced_pairs (same pairs, costs, contacts) and model.path_features (max abs difference) exactly.
usage: direction1_volume_decode_20261202.py <entry> <run> --out DIR [--split val|train] [--first K] [--subjects N]
       [--node-thresholds t ...] [--check] [--save-controls]
--save-controls (7 Dec 2026, opt-in): each saved candidate also keeps the B-spline controls its curve is made of
(controls_mm, NaN-padded, and n_controls; T.path_curves / T.compress_curves with return_controls / controls_in), so the
graph can be exported with the model's own controls (scripts/fuse_decode_export_20261207.py). Nothing else changes.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import fused_volume_decode_20261130 as FV  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate  # noqa: E402
from oracle_geometry_20261030 import to_mm  # noqa: E402

SIZE = 64
NODE_GRID = (0.1, 0.15, 0.2, 0.25, 0.3)
KEEP = 0.05          # candidates saved with P(edge) >= KEEP
HEAT_FLOOR = 0.02    # --save-heat: lowest peak score saved (15 Dec 2026)
MAX_SWEEPS = 4000    # whole-volume relaxation cap (early stop when stable; T uses 320 inside a 64^3 patch)
DESCEND_STEPS = 4096
CHUNK, CROP_VOXELS = 512, 3.0e7
STEPS = [float(np.linalg.norm(o)) for o in T.OFFSETS]
HALF_STEPS = [float(np.linalg.norm(o)) for o in T.HALF]


@torch.no_grad()
def fuse(model, volume, starts, metric, patient, a, device, crop_size=(SIZE, SIZE, SIZE), pad=(0, 0, 0)):
    """As FV.fuse, plus the single-pass heat (edge-head input) next to the flip-averaged node heat.
    When caches were generated with non-zero patch padding (e.g. SyntheticMRI crop_size=54, pad=5), feed identical
    padded 64^3 patches and fuse only each window's unpadded interior [pad:pad+crop_size] into the volume."""
    crop_size = tuple(int(x) for x in crop_size)
    pad = tuple(int(x) for x in pad)
    assert all(c > 0 and p >= 0 and c + 2 * p == SIZE for c, p in zip(crop_size, pad)), (crop_size, pad)
    assert not (model.context_stream and any(pad)), 'context_stream with non-zero patch padding is not supported'
    cd, ch, cw = crop_size
    pd, ph, pw = pad
    in_sl = (slice(pd, pd + cd), slice(ph, ph + ch), slice(pw, pw + cw))
    shape = volume.shape
    g = FV.gauss_cube(device)[in_sl]
    wsum = torch.zeros(shape, device=device)
    for d, h, w in starts:
        wsum[d:d + cd, h:h + ch, w:w + cw] += g
    heat_nodes = torch.zeros(shape, device=device)
    heat_feat = torch.zeros(shape, device=device)
    prob = torch.zeros(shape, device=device)
    off = torch.zeros((3,) + tuple(shape), device=device)
    cpu_feat = bool(getattr(a, 'cpu_feat', False))
    if cpu_feat:
        d_step = max((starts[i + 1][0] - starts[i][0] for i in range(len(starts) - 1) if starts[i + 1][0] > starts[i][0]), default=0)
        slab_len = min(shape[0], cd + d_step + 16)
        slab = torch.zeros((model.fc, slab_len, shape[1], shape[2]), device=device, dtype=torch.float16)
        slab_d0 = 0
        # num_workers=0 avoids fork() COW duplication of the 32-ch CPU feature tensor across DataLoader workers.
        feat = torch.zeros((model.fc,) + tuple(shape), dtype=torch.float16)
    else:
        feat = torch.zeros((model.fc,) + tuple(shape), device=device, dtype=torch.float16)
    ds = P.GridPatches(volume, starts, metric, patient, context=model.context_stream, crop_size=crop_size, pad=pad)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=(0 if cpu_feat else a.workers), collate_fn=collate)
    k = 0
    for images, _, _, _ in loader:
        images = images.to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            raw = model.forward_image(images)
            dec = D.decoding_output(model, images, raw)  # channel 0 = flip-averaged heat logit with D.FLIP_AVERAGE
        raw, dec = raw.float(), dec.float()
        raw_in = raw[(slice(None), slice(None)) + in_sl]
        dec_in = dec[(slice(None), slice(None)) + in_sl]
        off_src = dec_in if D.OFFSET_MODE in D.TIP_MODES else raw_in
        for b in range(len(images)):
            d, h, w = starts[k]
            k += 1
            sl = (slice(d, d + cd), slice(h, h + ch), slice(w, w + cw))
            wt = g / wsum[sl]
            heat_nodes[sl] += wt * dec_in[b, 0].sigmoid()
            heat_feat[sl] += wt * raw_in[b, 0].sigmoid()
            off[(slice(None),) + sl] += wt * off_src[b, 1:4]  # tip_graph: flip-averaged offsets
            prob[sl] += wt * raw_in[b, 4].sigmoid()
            if cpu_feat:
                if d + cd > slab_d0 + slab_len:
                    done = d - slab_d0
                    for d0 in range(0, done, 16):
                        d1 = min(done, d0 + 16)
                        feat[:, slab_d0 + d0:slab_d0 + d1].copy_(slab[:, d0:d1].cpu())
                    rem = slab_len - done
                    if rem > 0 and done > 0:
                        slab[:, :rem].copy_(slab[:, done:].clone())
                    slab[:, max(0, rem):].zero_()
                    slab_d0 = d
                slab[:, d - slab_d0:d - slab_d0 + cd, h:h + ch, w:w + cw] += (wt * raw_in[b, 5:]).half()
            else:
                feat[(slice(None),) + sl] += (wt * raw_in[b, 5:]).half()
    if cpu_feat:
        rem = shape[0] - slab_d0
        for d0 in range(0, max(0, rem), 16):
            d1 = min(rem, d0 + 16)
            feat[:, slab_d0 + d0:slab_d0 + d1].copy_(slab[:, d0:d1].cpu())
        del slab
    del wsum
    return heat_nodes, heat_feat, off, prob, feat


def shifted(x, o, fill):
    """y[v] = x[v + o] (fill outside), for a 3D tensor and an integer offset o."""
    p = F.pad(x[None, None], (1, 1, 1, 1, 1, 1), value=fill)[0, 0]
    D_, H_, W_ = x.shape
    return p[1 + o[0]:1 + o[0] + D_, 1 + o[1]:1 + o[1] + H_, 1 + o[2]:1 + o[2] + W_]


@torch.no_grad()
def regions(prob, seeds, anchors=None):
    """Geodesic Voronoi regions of all seeds (N,3 voxels) in the bounding box of the centreline mask, as
    T.geodesic_regions (same mask, ball, costs, update rule and offset order) for one volume of any size.
    anchors (N,3) or None: the nodes' heat-peak voxels; the segments anchor -> seed join the mask (T.MODE['bridge'])."""
    dev, shape = prob.device, torch.tensor(prob.shape, device=prob.device)
    mask = torch.ones_like(prob, dtype=torch.bool) if T.MODE['soft'] else prob >= T.TAU
    v = torch.minimum(seeds.round().clamp_min(0), shape - 1).long()
    ball = torch.tensor(T.BALL, device=dev)
    around = torch.minimum((v[:, None] + ball[None]).clamp_min(0), shape - 1).reshape(-1, 3)
    mask[around[:, 0], around[:, 1], around[:, 2]] = True
    if anchors is not None and len(anchors):
        br = torch.minimum(T.bridge_points(seeds, anchors).clamp_min(0), shape - 1)
        mask[br[:, 0], br[:, 1], br[:, 2]] = True
    nz = mask.nonzero()
    lo, hi = nz.min(0).values, nz.max(0).values + 1
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    m, p = mask[box].contiguous(), prob[box].contiguous()
    del mask, nz
    dist = torch.full(m.shape, float('inf'), device=dev)
    label = torch.full(m.shape, -1.0, device=dev)
    vl = v - lo
    dist[vl[:, 0], vl[:, 1], vl[:, 2]] = 0.0
    label[vl[:, 0], vl[:, 1], vl[:, 2]] = torch.arange(len(v), device=dev, dtype=torch.float32)
    weight = torch.where(m, 1.0 / (p + 0.05), torch.full_like(p, float('inf')))
    del p
    sweeps = 0
    for it in range(MAX_SWEEPS):
        pd = F.pad(dist[None, None], (1, 1, 1, 1, 1, 1), value=float('inf'))[0, 0]
        pl = F.pad(label[None, None], (1, 1, 1, 1, 1, 1), value=-1.0)[0, 0]
        best = torch.full_like(dist, float('inf'))
        blab = torch.full_like(label, -1.0)
        D_, H_, W_ = dist.shape
        for o, s in zip(T.OFFSETS, STEPS):
            sl = (slice(1 + o[0], 1 + o[0] + D_), slice(1 + o[1], 1 + o[1] + H_), slice(1 + o[2], 1 + o[2] + W_))
            c = pd[sl] + s * weight
            better = c < best  # strict: the first minimal offset wins, as argmin over the stacked offsets in T
            best = torch.where(better, c, best)
            blab = torch.where(better, pl[sl], blab)
        del pd, pl
        update = (best < dist - 1e-6) & m
        sweeps = it + 1
        if it % 8 == 0 and not update.any():
            break
        dist = torch.where(update, best, dist)
        label = torch.where(update, blab, label)
        del best, blab, update
    return lo, m, dist, label, weight, sweeps


@torch.no_grad()
def contacts(m, dist, label, weight):
    """{(i, j): (cost, (p, q))} for touching regions, p owned by the lower id (box voxels), as T.traced_pairs."""
    dev = dist.device
    keys, costs, ps, qs = [], [], [], []
    n = int(label.max().item()) + 1
    for o, s in zip(T.HALF, HALF_STEPS):
        nl, nd = shifted(label, o, -1.0), shifted(dist, o, float('inf'))
        nm = shifted(m.float(), o, 0.0) > 0
        ok = m & nm & (label >= 0) & (nl >= 0) & (nl != label) & torch.isfinite(dist) & torch.isfinite(nd)
        idx = ok.nonzero()
        if len(idx) == 0:
            continue
        x, y, z = idx.unbind(1)
        la, lb = label[x, y, z].long(), nl[x, y, z].long()
        q = idx + torch.tensor(o, device=dev)
        swap = (la > lb)[:, None]
        lo_, hi_ = torch.minimum(la, lb), torch.maximum(la, lb)
        keys.append(lo_ * n + hi_)
        costs.append(dist[x, y, z] + nd[x, y, z] + s * weight[x, y, z])
        ps.append(torch.where(swap, q, idx))
        qs.append(torch.where(swap, idx, q))
    out = {}
    if not keys:
        return out
    keys, costs, ps, qs = torch.cat(keys), torch.cat(costs), torch.cat(ps), torch.cat(qs)
    order = torch.argsort(costs)
    order = order[torch.argsort(keys[order], stable=True)]
    keys, ps, qs, costs = keys[order], ps[order], qs[order], costs[order]
    first = torch.ones_like(keys, dtype=torch.bool)
    first[1:] = keys[1:] != keys[:-1]
    for key, p, q, c in zip(keys[first].tolist(), ps[first].tolist(), qs[first].tolist(), costs[first].tolist()):
        out[divmod(key, n)] = (c, (tuple(p), tuple(q)))
    return out


@torch.no_grad()
def descend(dist, label, start, target, steps=DESCEND_STEPS):
    """T.descend inside a box of any shape."""
    dev = dist.device
    hi = torch.tensor(dist.shape, device=dev) - 1
    pos = start.clone()
    offs = torch.tensor(T.OFFSETS, device=dev)
    trace = [pos.clone()]
    for _ in range(steps):
        nb = torch.minimum((pos[:, None] + offs[None]).clamp_min(0), hi)
        d = dist[nb[..., 0], nb[..., 1], nb[..., 2]]
        lab = label[nb[..., 0], nb[..., 1], nb[..., 2]]
        d = torch.where(lab == target[:, None], d, torch.full_like(d, float('inf')))
        best, arg = d.min(1)
        here = dist[pos[:, 0], pos[:, 1], pos[:, 2]]
        move = best < here
        if not move.any():
            break
        pos = torch.where(move[:, None], nb[torch.arange(len(pos), device=dev), arg], pos)
        trace.append(pos.clone())
    return torch.stack(trace, 1).float()


@torch.no_grad()
def build_paths(nodes, pairs, con, dist, label, lo):
    """T.build_paths for global node positions; contacts and fields in box coordinates (offset lo)."""
    a, b = nodes[pairs[:, 0]], nodes[pairs[:, 1]]
    s = torch.linspace(0, 1, T.SAMPLES, device=nodes.device)[None, :, None]
    paths = a[:, None] * (1 - s) + b[:, None] * s
    traced = torch.zeros(len(pairs), dtype=torch.bool, device=nodes.device)
    rows = [k for k, (i, j) in enumerate(pairs.tolist()) if (i, j) in con]
    for r0 in range(0, len(rows), 2048):
        rr = rows[r0:r0 + 2048]
        ends = [con[tuple(pairs[k].tolist())][1] for k in rr]
        va = torch.tensor([e[0] for e in ends], device=nodes.device)
        vb = torch.tensor([e[1] for e in ends], device=nodes.device)
        ta = descend(dist, label, va, pairs[rr, 0].float()) + lo
        tb = descend(dist, label, vb, pairs[rr, 1].float()) + lo
        if T.MODE['exact_ends']:  # 18 Dec 2026 (audit #5): as the run was trained (final.json mode; absent = False)
            ta, tb = T.exact_ends(ta, a[rr]), T.exact_ends(tb, b[rr])
        full = torch.cat([ta.flip(1), tb], 1)
        full[:, 0], full[:, -1] = a[rr], b[rr]
        p = T.smooth(T.resample(full, T.SAMPLES))
        p[:, 0], p[:, -1] = a[rr], b[rr]
        paths[rr] = p
        traced[rr] = True
    return paths, traced


def path_features(model, feat, heat, paths):
    """model.path_features with the corridor read from a crop of the volume maps (any size) around the paths."""
    a, b = paths[:, 0], paths[:, -1]
    p24 = T.resample(paths, T.L)
    t, u, w = T.frames(p24)
    o = torch.linspace(-model.radius, model.radius, T.S, device=paths.device)
    pts = p24[:, :, None, None] + o[None, None, :, None, None] * u[:, :, None, None] + o[None, None, None, :, None] * w[:, :, None, None]
    allp = torch.cat([pts.reshape(-1, 3), a, b], 0)
    vol = torch.tensor(feat.shape[1:], device=paths.device)
    lo = torch.minimum(allp.amin(0).floor().long().clamp_min(0), vol - 2)
    hi = torch.maximum(torch.minimum(allp.amax(0).ceil().long() + 2, vol), lo + 2)
    box = tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))
    crop = feat[(slice(None),) + box].to(paths.device).float()
    hc = heat[box].float()[None]
    den = (hi - lo - 1).float()
    grid = ((pts - lo) / den * 2 - 1).flip(-1)
    corridor = F.grid_sample(crop[None], grid[None].reshape(1, -1, T.S, T.S, 3), align_corners=True)
    corridor = corridor.view(crop.shape[0], len(paths), T.L, T.S, T.S).transpose(0, 1)
    g = ((torch.stack([a, b], 1) - lo) / den * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
    point = F.grid_sample(torch.cat([crop, hc], 0)[None], g, align_corners=True).view(crop.shape[0] + 1, len(paths), 2)
    d = b - a
    arc = (paths[:, 1:] - paths[:, :-1]).norm(dim=-1).sum(-1, keepdim=True)
    parts = [model.corridor(corridor).flatten(1), d.norm(dim=-1, keepdim=True) / SIZE, d / SIZE,
             point[:-1].permute(1, 2, 0).reshape(len(paths), -1), point[-1], arc / SIZE]
    assert not model.gap_features and not model.two_hop, 'gap / two-hop features are not supported here'
    return torch.cat(parts, -1)


def chunks(paths):
    """Groups of pair indices that are close in space (sorted on a 32-voxel grid), bounded in count and crop size."""
    mid = paths[:, T.SAMPLES // 2].cpu().numpy()
    order = np.lexsort(np.floor(mid / 32).T[::-1])
    lo_all, hi_all = paths.amin(1).cpu().numpy() - 20, paths.amax(1).cpu().numpy() + 20
    out, cur, lo, hi = [], [], None, None
    for k in order.tolist():
        nlo = lo_all[k] if lo is None else np.minimum(lo, lo_all[k])
        nhi = hi_all[k] if hi is None else np.maximum(hi, hi_all[k])
        if cur and (len(cur) >= CHUNK or float(np.prod(np.maximum(nhi - nlo, 1))) > CROP_VOXELS):
            out.append(cur)
            cur, nlo, nhi = [], lo_all[k], hi_all[k]
        cur.append(k)
        lo, hi = nlo, nhi
    if cur:
        out.append(cur)
    return out


SAVE_RADIUS = False  # 10 Dec 2026, opt-in (--save-radius): runs with a radius head also save radius_mm (n, 64) of kept candidates
BIDIRECTIONAL_EDGES = False  # 12 Dec 2026, opt-in (--bidirectional-edges): average (a->b, b->a) edge logits and log-radius
TRACED_ONLY = False  # 16 Dec 2026, opt-in (--traced-only): no 16-NN fallback candidates (the scorer drops them anyway)
_RADIUS = {}


@torch.no_grad()
def score_pairs(model, feat, heat, paths, traced, A, with_controls=False):
    """with_controls (7 Dec 2026, opt-in, --save-controls): also return the controls (voxels, NaN-padded to the widest
    head) and the control count of every curve, exactly those the curve is made of; scores and curves unchanged."""
    metric = torch.as_tensor(A, dtype=torch.float32, device=paths.device)
    scores = torch.zeros(len(paths), device=paths.device)
    curves = torch.zeros(len(paths), T.SAMPLES, 3, device=paths.device)
    if with_controls:
        controls = torch.full((len(paths), max(model.interiors) + 2, 3), float('nan'), device=paths.device)
        counts = torch.zeros(len(paths), dtype=torch.long, device=paths.device)
    rad = torch.zeros(len(paths), T.SAMPLES, device=paths.device) if SAVE_RADIUS and T.MODE.get('radius_k') else None
    for idx in chunks(paths):
        idx = torch.tensor(idx, device=paths.device)
        p, tr = paths[idx], traced[idx]
        x = path_features(model, feat, heat, p)
        x_rev = path_features(model, feat, heat, p.flip(1)) if BIDIRECTIONAL_EDGES else None
        if rad is not None:  # radius head: log radius in voxels at the 64 curve samples -> mm (mean voxel edge, as in training)
            if BIDIRECTIONAL_EDGES:
                rad[idx] = (0.5 * (model.path_radius(x) + model.path_radius(x_rev).flip(1))).exp() * T.voxel_size(metric)
            else:
                rad[idx] = model.path_radius(x).exp() * T.voxel_size(metric)
        interior = T.choose_interior(to_mm(p, metric[None].expand(len(p), 3, 3)), tr, T.voxel_size(metric))
        if with_controls:
            c, ctrl = model.path_curves(x, p, interior, tr, return_controls=True)
            m = interior
            if T.MODE['compress_tol']:
                c, m, ctrl = T.compress_curves(c, T.MODE['compress_tol'], interior, controls_in=ctrl)
            controls[idx], counts[idx] = ctrl, m + 2
        else:
            c = model.path_curves(x, p, interior, tr)
            if T.MODE['compress_tol']:
                c, _ = T.compress_curves(c, T.MODE['compress_tol'], interior)
        if BIDIRECTIONAL_EDGES:
            scores[idx] = (0.5 * (model.edge_head(x) + model.edge_head(x_rev))).sigmoid().squeeze(-1)
        else:
            scores[idx] = model.edge_head(x).squeeze(-1).sigmoid()
        curves[idx] = c
    _RADIUS['last'] = rad
    if with_controls:
        return scores, curves, controls, counts
    return scores, curves


@torch.no_grad()
def global_nodes_anchored(heat, off, threshold, nms):
    """FV.global_nodes (same order, same positions) plus each node's heat-peak voxel (T.MODE['bridge'])."""
    keep = (heat == F.max_pool3d(heat[None, None], nms, 1, nms // 2)[0, 0]) & (heat >= threshold)
    idx = keep.nonzero()
    pos = idx.float() + off[:, idx[:, 0], idx[:, 1], idx[:, 2]].T
    hi = torch.tensor(heat.shape, device=heat.device, dtype=torch.float32) - 0.5
    return pos.clamp(min=-0.5).minimum(hi), heat[keep], idx.float()


@torch.no_grad()
def decode(model, heat_nodes, heat_feat, off, prob, feat, A, t, nms, save_controls=False):
    """save_controls (7 Dec 2026, opt-in): adds controls_mm (kept candidates, NaN-padded (n, Kmax, 3) float32, mm =
    voxel controls @ A.T) and n_controls (n,) next to curves_mm; curves_mm = basis(n_controls) @ controls (voxels) @ A.T."""
    t0 = time.perf_counter()
    anchors = None
    if T.MODE['bridge']:
        nodes, node_scores, anchors = global_nodes_anchored(heat_nodes, off, t, nms)
        if D.OFFSET_MODE in D.TIP_MODES:  # 4 Dec 2026: merge nodes moved onto each other
            nodes, node_scores, anchors = D.dedup_shifted(nodes, node_scores, anchors, torch.as_tensor(A, dtype=torch.float32))
    else:
        nodes, node_scores = FV.global_nodes(heat_nodes, off, t, nms)
    Am = torch.as_tensor(A, dtype=torch.float32, device=nodes.device)
    if len(nodes) == 0:
        extra = {} if anchors is None else dict(moved_mm=np.zeros((0,), dtype=np.float32))
        if SAVE_RADIUS and T.MODE.get('radius_k'):
            _RADIUS['last'] = torch.zeros(0, T.SAMPLES, device=nodes.device)
            extra.update(radius_mm=np.zeros((0, T.SAMPLES), dtype=np.float32))
        else:
            _RADIUS['last'] = None
        if save_controls:
            extra.update(controls_mm=np.zeros((0, max(model.interiors) + 2, 3), dtype=np.float32),
                         n_controls=np.zeros((0,), dtype=np.int64))
        return dict(**extra, node_threshold=t, nodes_mm=(nodes @ Am.T).cpu().numpy(), node_scores=node_scores.cpu().numpy(),
                    pairs=np.zeros((0, 2), dtype=np.int64), scores=np.zeros((0,), dtype=np.float32),
                    traced=np.zeros((0,), dtype=bool), curves_mm=np.zeros((0, T.SAMPLES, 3), dtype=np.float32),
                    candidates=0, contacts=0, knn_pairs=0, traced_pairs=0, sweeps=0, box=[0, 0, 0],
                    seconds=dict(regions=time.perf_counter() - t0, paths=0.0, scores=0.0))
    lo, m, dist, label, weight, sweeps = regions(prob, nodes, anchors)
    con = contacts(m, dist, label, weight)
    t1 = time.perf_counter()
    keys = set(con)
    n_knn = 0
    if T.MODE['knn_fallback'] and not TRACED_ONLY:
        knn = D.candidate_pairs(nodes @ torch.as_tensor(A, dtype=torch.float32, device=nodes.device).T)
        n_knn = len(knn)
        keys |= {tuple(p) for p in knn.tolist()}
    pairs = torch.tensor(sorted(keys), dtype=torch.long, device=nodes.device).reshape(-1, 2)
    paths, traced = build_paths(nodes, pairs, con, dist, label, lo)
    del m, dist, label, weight
    torch.cuda.empty_cache()
    t2 = time.perf_counter()
    if save_controls:
        scores, curves, controls, counts = score_pairs(model, feat, heat_feat, paths, traced, A, with_controls=True)
    else:
        scores, curves = score_pairs(model, feat, heat_feat, paths, traced, A)
    t3 = time.perf_counter()
    keep = scores >= KEEP
    extra = {} if anchors is None else dict(moved_mm=((nodes - anchors) @ Am.T).norm(dim=1).cpu().numpy())  # node - its peak
    if _RADIUS.get('last') is not None:
        extra.update(radius_mm=_RADIUS['last'][keep].cpu().numpy().astype(np.float32))
    if save_controls:
        extra.update(controls_mm=(controls[keep] @ Am.T).cpu().numpy().astype(np.float32), n_controls=counts[keep].cpu().numpy())
    return dict(**extra, node_threshold=t, nodes_mm=(nodes @ Am.T).cpu().numpy(), node_scores=node_scores.cpu().numpy(),
                pairs=pairs[keep].cpu().numpy(), scores=scores[keep].cpu().numpy(), traced=traced[keep].cpu().numpy(),
                curves_mm=(curves[keep] @ Am.T).cpu().numpy().astype(np.float32), candidates=int(len(pairs)), contacts=len(con),
                knn_pairs=n_knn, traced_pairs=int(traced.sum()), sweeps=sweeps, box=lo.tolist(),
                seconds=dict(regions=t1 - t0, paths=t2 - t1, scores=t3 - t2))


@torch.no_grad()
def check(model, volume, starts, metric, patient, A, nms, t, device, crop_size=(SIZE, SIZE, SIZE), pad=(0, 0, 0)):
    """Whole-volume functions on one 64^3 patch alone == the model's own patch functions."""
    ds = P.GridPatches(volume, starts, metric, patient, context=model.context_stream, crop_size=crop_size, pad=pad)
    for k in range(len(starts)):
        img = ds.image(k)[None].to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model.forward_image(img)
        out = out.float()
        pk = D.peaks(out, t, nms, anchors=T.MODE['bridge'])[0]
        if D.OFFSET_MODE in D.TIP_MODES:
            pk = D.dedup_shifted(pk[0], pk[1], pk[2], torch.as_tensor(A, dtype=torch.float32))
        found, anc = pk[0], (pk[2] if T.MODE['bridge'] else None)
        if len(found) < 4:
            continue
        prob, feats, heat = out[0, 4].sigmoid(), out[0, 5:], out[0, :1].sigmoid()
        ref, rdist, rlabel = T.traced_pairs(prob[None], [found], None if anc is None else [anc])
        lo, m, dist, label, weight, _ = regions(prob, found, anc)
        mine = contacts(m, dist, label, weight)
        mine = {k_: (c, (tuple(int(x) + int(l) for x, l in zip(p, lo)), tuple(int(x) + int(l) for x, l in zip(q, lo)))) for k_, (c, (p, q)) in mine.items()}
        same_keys = set(ref[0]) == set(mine)
        dc = max((abs(ref[0][k_][0] - mine[k_][0]) for k_ in ref[0]), default=0.0) if same_keys else float('nan')
        same_vox = same_keys and all(ref[0][k_][1] == mine[k_][1] for k_ in ref[0])
        pairs = T.patch_candidates(found, torch.as_tensor(A, dtype=torch.float32, device=device), ref[0])
        rpaths, rtr = T.build_paths(found, pairs, ref[0], rdist[0], rlabel[0])
        mpaths, mtr = build_paths(found, pairs, {k_: (c, (tuple(int(x) - int(l) for x, l in zip(p, lo)), tuple(int(x) - int(l) for x, l in zip(q, lo))))
                                                 for k_, (c, (p, q)) in mine.items()}, dist, label, lo)
        dp = float((rpaths - mpaths).abs().max())
        x_ref = model.path_features(feats, heat, rpaths, prob)
        x_mine = path_features(model, feats, heat[0], rpaths)
        dx = float((x_ref - x_mine).abs().max())
        dh = float((x_ref - path_features(model, feats.half(), heat[0], rpaths)).abs().max())
        s_ref, s_h = model.edge_head(x_ref).sigmoid(), model.edge_head(path_features(model, feats.half(), heat[0], rpaths)).sigmoid()
        s_mine = model.edge_head(x_mine).sigmoid()
        scale = float(x_ref.abs().max())
        ds = float((s_ref - s_mine).abs().max())
        print(f'CHECK patch {starts[k]}: {len(found)} nodes, {len(ref[0])} traced pairs, same pairs {same_keys}, max cost diff {dc:.2e}, '
              f'same contact voxels {same_vox}, max path diff {dp:.2e} voxel, max feature diff {dx:.2e} (feature scale {scale:.3g}), '
              f'max P(edge) diff {ds:.2e}; with fp16-stored feature maps (as in the fusion): max feature diff {dh:.2e}, max P(edge) diff '
              f'{float((s_ref - s_h).abs().max()):.2e}', flush=True)
        # features: float32 rounding scales with their magnitude (3 Dec 2026: IXI features reach larger values than
        # PARSE's), so the tolerance is relative to the largest feature, plus the quantity the decoder uses, P(edge)
        # P(edge): 5e-4 since 3 Dec 2026 evening (IXI offset-head smoke: 1.09e-4 from float32 feature rounding, same pairs,
        # contacts and paths; decisions use thresholds 0.05 apart)
        if not (same_keys and dc < 1e-3 and same_vox and dp < 1e-4 and dx < 1e-3 * max(1.0, scale) and ds < 5e-4):
            raise SystemExit('CHECK FAILED: whole-volume functions differ from the patch functions')
        return
    raise SystemExit('CHECK: no patch with >= 4 nodes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--split', choices=('val', 'train'), default='val')
    ap.add_argument('--first', type=int, default=0, help='skip the first K patients of the split (sorted)')
    ap.add_argument('--subjects', type=int, default=0, help='then take N patients; 0 = all')
    ap.add_argument('--patients', nargs='+', help='these patients of the split only (overrides --first / --subjects)')
    ap.add_argument('--node-thresholds', type=float, nargs='+', default=list(NODE_GRID))
    ap.add_argument('--nms', type=int, default=5)
    ap.add_argument('--no-flip-nodes', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--save-radius', action='store_true', help='10 Dec 2026, opt-in: runs with a radius head also save radius_mm '
                    '(predicted radius at the 64 curve samples of every kept candidate)')
    ap.add_argument('--normalization', help='9 Dec 2026, opt-in: override the cache\'s recorded normalisation (e.g. legacy_mad_clip_v1_nonzero '
                    'for skull-stripped volumes); default unchanged')
    ap.add_argument('--source-root', type=Path, help='7 Dec 2026: read raw/<patient>.nii.gz from this folder instead of the entry\'s '
                    'source root (e.g. a resampled copy); default unchanged')
    ap.add_argument('--maps-only', action='store_true', help='write only <patient>-centreline.npz (the averaged centreline map); no tracing')
    ap.add_argument('--save-heat', action='store_true', help='15 Dec 2026, opt-in (node-recall step 0): also write <patient>-heat.npz = the '
                    'flip-averaged node heat (uint8, p * 255) and every NMS peak >= HEAT_FLOOR (positions mm, scores, peak voxels), '
                    'the same peaks as the decoder\'s nodes at any threshold >= HEAT_FLOOR. Nothing else changes')
    ap.add_argument('--save-controls', action='store_true', help='7 Dec 2026: also save each kept curve\'s B-spline controls (controls_mm, '
                    'n_controls), for scripts/fuse_decode_export_20261207.py; everything else unchanged')
    ap.add_argument('--bidirectional-edges', action='store_true', help='12 Dec 2026, opt-in: average (a->b, b->a) edge logits before sigmoid and '
                    'log-radius before exp; curves unchanged')
    ap.add_argument('--traced-only', action='store_true', help='16 Dec 2026, opt-in (audit fix): do not add the run\'s 16-NN fallback '
                    'candidates. Every evaluated graph is traced-only (stitch_select_20261202.graph_d1(..., traced_only=True)), '
                    'and the fallback pairs were ~90%% of the scored pairs. Traced pairs, their tracing batches and paths are the '
                    'same; recorded as doc["traced_only"]')
    ap.add_argument('--cpu-feat', action='store_true', help='12 Dec 2026, opt-in: keep the 32-channel fp16 feature map in host RAM via a rolling GPU slab '
                    'so huge volumes (e.g. 0.355 mm PARSE) fit in 80 GB VRAM')
    a = ap.parse_args()
    global SAVE_RADIUS, BIDIRECTIONAL_EDGES, TRACED_ONLY
    SAVE_RADIUS = bool(a.save_radius)
    BIDIRECTIONAL_EDGES = bool(a.bidirectional_edges)
    TRACED_ONLY = bool(a.traced_only)
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)
    assert not (T.MODE['two_hop'] or T.MODE['passthrough'] or T.MODE['roles'] or T.MODE['gap_features']), T.MODE
    D.NMS, D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = a.nms, not a.no_flip_nodes, False
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    source_root, maximum_stride, normalization = Path(gen['source_root']), gen['maximum_stride'], gen['normalization']
    crop_size = tuple(int(x) for x in gen.get('crop_size', (SIZE, SIZE, SIZE)))
    pad = tuple(int(x) for x in gen.get('pad', (0, 0, 0)))
    assert all(c > 0 and p >= 0 and c + 2 * p == SIZE for c, p in zip(crop_size, pad)), (crop_size, pad)
    source_root = a.source_root or source_root  # 7 Dec 2026: opt-in override (resampled copies); default unchanged
    normalization = a.normalization or normalization  # 9 Dec 2026: opt-in override; default unchanged
    if (original / 'patch_index.csv').exists():
        index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
        patients = sorted({index[i]['patient_id'] for i in plan['val_ids' if a.split == 'val' else 'train_ids']})
    else:  # 9 Dec 2026: the cache's patch index was purged (TopBrain MRA); patient ids from the plan ids (sample_<patient>_<index>)
        assert a.patients, f'{original}/patch_index.csv is missing: give --patients explicitly'
        patients = sorted({i.split('_')[1] for i in plan['val_ids' if a.split == 'val' else 'train_ids']})
    patients = patients[a.first:a.first + a.subjects] if a.subjects else patients[a.first:]
    if a.patients:
        missing = sorted(set(a.patients) - set(patients))
        assert not missing, f'not in the {a.split} split: {missing}'
        patients = sorted(a.patients)
    device = 'cuda'
    run_args = torch.load(run_dir / 'model.pt', map_location='cpu').get('args', {})  # 3-4 Dec 2026: the run's offset head / mode
    D.OFFSET_HEAD, D.OFFSET_MODE = run_args.get('offset_head') == 'True', run_args.get('offset_mode', 'ball')
    D.CONTEXT_STREAM = run_args.get('context_stream') == 'True'  # 10 Dec 2026 (T2): each window also gets its context crop
    D.NODE_CLASSES = run_args.get('node_classes') == 'True'  # 15 Dec 2026 (A): class heads; channel 0 = calibrated max over classes
    D.CENTRELINE_LOSS = run_args.get('centreline_loss', 'bce')  # 15 Dec 2026 (B): side heads exist in the checkpoint (unused here)
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32)).to(device)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location=device)['model'])
    model.eval()
    assert not (model.context_stream and any(pad)), 'context_stream with non-zero patch padding is not supported'
    a.out.mkdir(parents=True, exist_ok=True)
    thresholds = [round(t, 4) for t in a.node_thresholds]
    print(f'{a.entry} {a.run}: {a.split} {len(patients)} volumes {patients}, nms {a.nms}, flip nodes {not a.no_flip_nodes}, node thresholds '
          f'{thresholds}, keep P(edge) >= {KEEP}, bidir {BIDIRECTIONAL_EDGES}, crop_size {list(crop_size)}, pad {list(pad)}, '
          f'MODE {T.MODE}, context stream {model.context_stream}, {torch.cuda.get_device_name(0)} on {platform.node()}', flush=True)
    for n_done, patient in enumerate(patients):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        raw = nib.load(str(source_root / 'raw' / f'{patient}.nii.gz'))
        A = raw.affine[:3, :3]
        metric = (A @ np.diag([SIZE] * 3)).astype(np.float32)
        volume = P.normalise(raw, normalization)
        if a.cpu_feat:
            del raw
        vol_shape = tuple(volume.shape)
        axes = P.grid_starts(vol_shape, 'overlap', maximum_stride, crop_size=crop_size)
        starts = [(d, h, w) for d in axes[0] for h in axes[1] for w in axes[2]]
        if a.check and n_done == 0:
            mid = len(starts) // 2
            check(model, volume, starts[mid:] + starts[:mid], metric, patient, A, a.nms, 0.3, device, crop_size=crop_size, pad=pad)
        heat_nodes, heat_feat, off, prob, feat = fuse(model, volume, starts, metric, patient, a, device, crop_size=crop_size, pad=pad)
        if a.cpu_feat:
            del volume
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        q = (prob.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        np.savez_compressed(a.out / f'{patient}-centreline.npz', prob_u8=q, A=A, shape=np.asarray(vol_shape))
        if a.save_heat:  # 15 Dec 2026, opt-in: peaks exactly as FV.global_nodes, at a low floor
            hp, hs = FV.global_nodes(heat_nodes, off, HEAT_FLOOR, a.nms)
            hk = (heat_nodes == F.max_pool3d(heat_nodes[None, None], a.nms, 1, a.nms // 2)[0, 0]) & (heat_nodes >= HEAT_FLOOR)
            np.savez_compressed(a.out / f'{patient}-heat.npz', heat_u8=(heat_nodes.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
                                peaks_mm=(hp @ torch.as_tensor(A, dtype=torch.float32, device=hp.device).T).cpu().numpy(),
                                peak_scores=hs.cpu().numpy(), peak_vox=hk.nonzero().cpu().numpy().astype(np.int32),
                                floor=HEAT_FLOOR, nms=a.nms, A=A, shape=np.asarray(vol_shape))
        if a.maps_only:
            print(f'{patient}: shape {vol_shape}, {len(starts)} positions, map only, fuse {t1 - t0:.0f} s, '
                  f'peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
            del heat_nodes, heat_feat, off, prob, feat
            torch.cuda.empty_cache()
            continue
        per = {}
        for t in thresholds:
            r = decode(model, heat_nodes, heat_feat, off, prob, feat, A, t, a.nms, save_controls=a.save_controls)
            per[t] = r
            print(f'{patient} node {t:g}: {len(r["nodes_mm"])} nodes, {r["contacts"]} traced + {r["knn_pairs"]} 16-NN -> {r["candidates"]} candidates, '
                  f'{len(r["scores"])} saved (>= {KEEP}), {int((r["scores"] >= 0.8).sum())} >= 0.8; sweeps {r["sweeps"]}; '
                  + ', '.join(f'{k} {v:.0f} s' for k, v in r['seconds'].items()), flush=True)
            torch.cuda.empty_cache()
        doc = dict(patient=patient, entry=a.entry, run=a.run, A=A.tolist(), shape=list(vol_shape), nms=a.nms, flip_nodes=not a.no_flip_nodes,
                   keep=KEEP, positions=len(starts), mode=dict(T.MODE), per_threshold=per, fuse_seconds=t1 - t0,
                   peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
        if any(pad):
            doc.update(crop_size=list(crop_size), pad=list(pad))
        if BIDIRECTIONAL_EDGES:
            doc['bidirectional_edges'] = True
        if TRACED_ONLY:
            doc['traced_only'] = True
        (a.out / f'{patient}.pkl').write_bytes(pickle.dumps(doc))
        print(f'{patient}: shape {vol_shape}, {len(starts)} positions, fuse {t1 - t0:.0f} s, total {time.perf_counter() - t0:.0f} s, '
              f'peak GPU {doc["peak_gpu_gb"]:.1f} GB', flush=True)
        del heat_nodes, heat_feat, off, prob, feat
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
