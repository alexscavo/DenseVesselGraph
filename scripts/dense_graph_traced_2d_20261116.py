#!/usr/bin/env python3
"""2D twin of the dense model, stage 2 (16 Nov 2026): scripts/dense_graph_traced_20261030.py in two dimensions.

The current 3D recipe, in 2D: centreline-traced candidates (geodesic Voronoi partition of the predicted centreline mask
seeded at the nodes; Bellman-Ford over the 8-neighbourhood, cost 1/(p+0.05); two nodes are a candidate iff their
regions touch) united with the 16-NN fallback (straight chord path); path read back by steepest descent, smoothed and
arc-length resampled; corridor (24 x 11 strip in moving frames) and geometry follow the path; one K24 head for every
pair ('fixed24', single head) with residuals around the path (4 px traced / 12 px chord); output compression at 0.5 px
at evaluation; arc-length penalty 0.1 in the geometry loss; offsets supervised in the 3x3 neighbourhood of each GT node
(radius 1.75); stage 2 warm-started from stage 1 (scripts/dense_graph_2d_20261116.py); decoding as in 3D:
--nms, --flip-average (node heat over the 4 axis flips), --flip-average-edges (edge logit over the 4 flips, each scored
in its own frame).

Everything that does not depend on the dimension is IMPORTED from the 3D modules (T = dense_graph_traced_20261030,
D = dense_graph_20261030, D2 = dense_graph_2d_20261116): MODE and its defaults / recorded values, the K rule, output
compression, path resampling and smoothing, candidate union, labels, guide orientation, chamfer, evaluation, threshold
selection, arc-length breakdown, warm start, output naming. Not ported, because not part of the current recipe:
node-role head, two-hop / pass-through, gap features, the 'ratio' / 'fit' K rules (their thresholds are in mm).
Units: 'mm' in the imported code is the native unit of the crop (pixel, or micron for REAVER).
"""
import argparse
import json
import pickle
import random
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from models.spline import cubic_basis  # noqa: E402
from node_heatmap_probe_20261030 import SIGMA, focal  # noqa: E402
from oracle_geometry_20261030 import chamfer, to_mm  # noqa: E402
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import dense_graph_2d_20261116 as D2  # noqa: E402

SIZE, FEAT, L, S, SAMPLES = D2.SIZE, D2.FEAT, T.L, T.S, T.SAMPLES
TAU, SEED_RADIUS = T.TAU, T.SEED_RADIUS
MAX_ITERS = 640  # 3D: 320 for 64^3 patches (longest BRAVA arc ~190 voxels); 128^2 crops allow arcs about twice as long
OFFSETS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
HALF = [o for o in OFFSETS if o > (0, 0)]
BALL = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if i * i + j * j <= SEED_RADIUS ** 2]
FLIP_AVERAGE_EDGES = False


def neighbours(x, fill, offsets=OFFSETS):
    """x [B,H,W] -> [B,len(offsets),H,W] with out[:,k,v] = x[v + offsets[k]]."""
    p = F.pad(x, (1, 1, 1, 1), value=fill)
    return torch.stack([p[:, 1 + a:1 + a + SIZE, 1 + b:1 + b + SIZE] for a, b in offsets], 1)


@torch.no_grad()
def geodesic_regions(prob, seeds):
    """T.geodesic_regions in 2D."""
    mask = torch.ones_like(prob, dtype=torch.bool) if T.MODE['soft'] else prob >= TAU
    dist = torch.full_like(prob, float('inf'))
    label = torch.full_like(prob, -1.0)
    ball = torch.tensor(BALL, device=prob.device)
    for b, s in enumerate(seeds):
        if len(s) == 0:
            continue
        v = s.round().clamp(0, SIZE - 1).long()
        around = (v[:, None] + ball[None]).clamp(0, SIZE - 1).reshape(-1, 2)
        mask[b, around[:, 0], around[:, 1]] = True
        dist[b, v[:, 0], v[:, 1]] = 0.0
        label[b, v[:, 0], v[:, 1]] = torch.arange(len(v), device=prob.device, dtype=prob.dtype)
    weight = torch.where(mask, 1.0 / (prob + 0.05), torch.full_like(prob, float('inf')))
    step = torch.tensor([float(np.linalg.norm(o)) for o in OFFSETS], device=prob.device).view(1, -1, 1, 1)
    for it in range(MAX_ITERS):
        cand = neighbours(dist, float('inf')) + step * weight[:, None]
        best, arg = cand.min(1)
        update = (best < dist - 1e-6) & mask
        if it % 8 == 0 and not update.any():
            break
        new_label = neighbours(label, -1.0).gather(1, arg[:, None]).squeeze(1)
        dist = torch.where(update, best, dist)
        label = torch.where(update, new_label, label)
    return mask, dist, label, weight


@torch.no_grad()
def traced_pairs(prob, seeds):
    """T.traced_pairs in 2D: per crop, dict (i,j) -> (cost, (pixel_i, pixel_j)) for touching geodesic regions."""
    mask, dist, label, weight = geodesic_regions(prob, seeds)
    B, dev = prob.shape[0], prob.device
    out = [dict() for _ in range(B)]
    nl, nd, nm = neighbours(label, -1.0, HALF), neighbours(dist, float('inf'), HALF), neighbours(mask.float(), 0.0, HALF)
    steps = torch.tensor([float(np.linalg.norm(o)) for o in HALF], device=dev)
    half = torch.tensor(HALF, device=dev)
    keys, costs, ps, qs = [], [], [], []
    for k in range(len(HALF)):
        ok = mask & (nm[:, k] > 0) & (label >= 0) & (nl[:, k] >= 0) & (nl[:, k] != label) & torch.isfinite(dist) & torch.isfinite(nd[:, k])
        idx = ok.nonzero()
        if len(idx) == 0:
            continue
        b, x, y = idx.unbind(1)
        la, lb = label[b, x, y].long(), nl[:, k][b, x, y].long()
        p, q = idx[:, 1:], idx[:, 1:] + half[k]
        swap = (la > lb)[:, None]
        lo, hi = torch.minimum(la, lb), torch.maximum(la, lb)
        keys.append((b * 1024 + lo) * 1024 + hi)
        costs.append(dist[b, x, y] + nd[:, k][b, x, y] + steps[k] * weight[b, x, y])
        ps.append(torch.where(swap, q, p))
        qs.append(torch.where(swap, p, q))
    if not keys:
        return out, dist, label
    keys, costs, ps, qs = torch.cat(keys), torch.cat(costs), torch.cat(ps), torch.cat(qs)
    order = torch.argsort(costs)
    order = order[torch.argsort(keys[order], stable=True)]
    keys, ps, qs, costs = keys[order], ps[order], qs[order], costs[order]
    first = torch.ones_like(keys, dtype=torch.bool)
    first[1:] = keys[1:] != keys[:-1]
    for key, p, q, c in zip(keys[first].tolist(), ps[first].tolist(), qs[first].tolist(), costs[first].tolist()):
        bb, rest = divmod(key, 1024 * 1024)
        out[bb][divmod(rest, 1024)] = (c, (tuple(p), tuple(q)))
    return out, dist, label


@torch.no_grad()
def descend(dist_b, label_b, start, target_label, steps=512):
    """T.descend in 2D (more steps: crops are 128 wide)."""
    pos = start.clone()
    offs = torch.tensor(OFFSETS, device=dist_b.device)
    trace = [pos.clone()]
    for _ in range(steps):
        nb = (pos[:, None] + offs[None]).clamp(0, SIZE - 1)
        d = dist_b[nb[..., 0], nb[..., 1]]
        lab = label_b[nb[..., 0], nb[..., 1]]
        d = torch.where(lab == target_label[:, None], d, torch.full_like(d, float('inf')))
        best, arg = d.min(1)
        here = dist_b[pos[:, 0], pos[:, 1]]
        move = best < here
        if not move.any():
            break
        pos = torch.where(move[:, None], nb[torch.arange(len(pos), device=pos.device), arg], pos)
        trace.append(pos.clone())
    return torch.stack(trace, 1).float()


def build_paths(cand, pairs, contacts, dist_b, label_b):
    """T.build_paths in 2D (no two-hop rows)."""
    a, b = cand[pairs[:, 0]], cand[pairs[:, 1]]
    s = torch.linspace(0, 1, SAMPLES, device=cand.device)[None, :, None]
    paths = a[:, None] * (1 - s) + b[:, None] * s
    traced = torch.zeros(len(pairs), dtype=torch.bool, device=cand.device)
    rows = [k for k, (i, j) in enumerate(pairs.tolist()) if (i, j) in contacts]
    if rows:
        ends = [contacts[tuple(pairs[k].tolist())][1] for k in rows]
        va = torch.tensor([e[0] for e in ends], device=cand.device)
        vb = torch.tensor([e[1] for e in ends], device=cand.device)
        ta = descend(dist_b, label_b, va, pairs[rows, 0].float())
        tb = descend(dist_b, label_b, vb, pairs[rows, 1].float())
        full = torch.cat([ta.flip(1), tb], 1)
        full[:, 0], full[:, -1] = a[rows], b[rows]
        p = T.smooth(T.resample(full, SAMPLES))
        p[:, 0], p[:, -1] = a[rows], b[rows]
        paths[rows] = p
        traced[rows] = True
    return paths, traced


def frames(path):
    """Moving frames (t, u) along paths (P,n,2): tangent by central differences, normal = tangent turned by a quarter."""
    t = torch.cat([path[:, 1:2] - path[:, :1], path[:, 2:] - path[:, :-2], path[:, -1:] - path[:, -2:-1]], 1)
    t = F.normalize(t, dim=-1)
    return t, torch.stack([-t[..., 1], t[..., 0]], -1)


class TracedDenseGraph2D(D2.DenseGraph2D):
    """T.TracedDenseGraph in 2D, current recipe: arc-length feature, one head per fixed-K rule."""

    def __init__(self, radius=12.0, backbone='unet', feature_channels=32):
        super().__init__('spline', 6, radius, backbone, feature_channels)
        for key in ('two_hop', 'passthrough', 'roles', 'gap_features'):
            assert not T.MODE[key], f'{key} is not ported to 2D (not part of the current recipe)'
        assert T.fixed_interior() is not None, "2D supports the 'fixed<K>' rules only (the current recipe is fixed24)"
        width = self.edge_head[0].in_features + 1  # + arc length
        self.edge_head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1))
        del self.geometry_head
        self.heads = nn.ModuleDict()
        extra = T.fixed_interior()
        self.interiors = (extra,) if T.MODE.get('single_head') else T.INTERIOR + ((extra,) if extra not in T.INTERIOR else ())
        for m in self.interiors:
            head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 2 * m))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            self.heads[str(m)] = head
            basis, greville = cubic_basis(m + 2, SAMPLES)
            self.register_buffer(f'basis{m}', basis)
            self.register_buffer(f'greville{m}', greville[1:-1])

    def path_features(self, volume, heat, paths):
        a, b = paths[:, 0], paths[:, -1]
        p24 = T.resample(paths, L)
        t, u = frames(p24)
        o = torch.linspace(-self.radius, self.radius, S, device=paths.device)
        grid_pts = p24[:, :, None] + o[None, None, :, None] * u[:, :, None]
        grid = (grid_pts / (SIZE - 1) * 2 - 1).flip(-1)
        corridor = F.grid_sample(volume[None], grid[None].reshape(1, -1, S, 2), align_corners=True)
        corridor = corridor.view(volume.shape[0], len(paths), L, S).transpose(0, 1)
        g = (torch.stack([a, b], 1) / (SIZE - 1) * 2 - 1).flip(-1).view(1, -1, 1, 2)
        point = F.grid_sample(torch.cat([volume, heat], 0)[None], g, align_corners=True).view(volume.shape[0] + 1, len(paths), 2)
        d = b - a
        arc = (paths[:, 1:] - paths[:, :-1]).norm(dim=-1).sum(-1, keepdim=True)
        return torch.cat([self.corridor(corridor).flatten(1), d.norm(dim=-1, keepdim=True) / SIZE, d / SIZE,
                          point[:-1].permute(1, 2, 0).reshape(len(paths), -1), point[-1], arc / SIZE], -1)

    def path_curves(self, x, paths, interior, traced):
        """B-spline around the path; residuals in path frames (12 px chord / 4 px traced)."""
        curves = torch.empty(len(paths), SAMPLES, 2, device=paths.device)
        for m in self.interiors:
            sel = interior == m
            if not sel.any():
                continue
            g = getattr(self, f'greville{m}')
            base = paths[sel]
            idx = (g * (SAMPLES - 1)).round().long()
            t, u = frames(base)
            scale = torch.where(traced[sel], 4.0, self.radius)[:, None, None]
            res = self.heads[str(m)](x[sel]).view(-1, m, 2) * scale
            interior_pts = base[:, idx] + res[..., :1] * t[:, idx] + res[..., 1:] * u[:, idx]
            controls = torch.cat([base[:, :1], interior_pts, base[:, -1:]], 1)
            curves[sel] = getattr(self, f'basis{m}') @ controls
        return curves


def patch_terms(model, feats, heat, cand, gt_px, gt_edges, guides, metric, mapping, contacts, dist_b, label_b):
    """T.patch_terms in 2D (no two-hop / pass-through)."""
    if len(cand) < 2:
        return None
    pairs = T.patch_candidates(cand, metric, contacts)
    if len(pairs) == 0:
        return None
    labels = D.pair_labels(pairs, mapping, gt_edges)
    negatives = torch.nonzero(labels == 0).squeeze(-1)
    if len(negatives) > D.MAX_NEGATIVES:
        keep = torch.cat([torch.nonzero(labels > 0).squeeze(-1), negatives[torch.randperm(len(negatives), device=negatives.device)[:D.MAX_NEGATIVES]]])
        pairs, labels = pairs[keep], labels[keep]
    paths, traced = build_paths(cand, pairs, contacts, dist_b, label_b)
    x = model.path_features(feats, heat, paths)
    logits = model.edge_head(x).squeeze(-1)
    pos = labels.sum()
    edge = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=((len(labels) - pos) / pos.clamp_min(1)).clamp(max=20.0))
    geo = None
    positive = labels.bool()
    if positive.any():
        m = metric[None].expand(int(positive.sum()), 2, 2)
        interior = T.choose_interior(to_mm(paths[positive], m), traced[positive], T.voxel_size(metric))
        curve = model.path_curves(x[positive], paths[positive], interior, traced[positive])
        ref = D.guide_for(pairs[positive], mapping, gt_edges, guides, gt_px)
        curve_mm, ref_mm = to_mm(curve, m), to_mm(ref, m)
        geo = chamfer(curve_mm, ref_mm)
        if T.MODE['arc_penalty']:
            arc_pred = (curve_mm[:, 1:] - curve_mm[:, :-1]).norm(dim=-1).sum(-1)
            arc_ref = (ref_mm[:, 1:] - ref_mm[:, :-1]).norm(dim=-1).sum(-1)
            geo = geo + T.MODE['arc_penalty'] * F.relu(arc_pred - 1.02 * arc_ref - 0.1)
    return edge, geo, traced


def mirror_points(pts, dims):
    """Continuous pixel coordinates (..., 2) into / out of the frame of the input flipped on image dims (subset of (2, 3))."""
    if not dims:
        return pts
    q = pts.clone()
    for d in dims:
        q[..., d - 2] = SIZE - 1 - q[..., d - 2]
    return q


def flip_passes(model, images):
    """The 3 flipped network passes (dims, raw output in the flipped frame), in D2.decoding_output order."""
    return [(dims, model.forward_image(images.flip(dims))) for dims in D2.FLIPS]


def flip_edge_logits(model, flipped, b, paths, logit0):
    """T.flip_edge_logits in 2D: mean edge logit (float64) over the unflipped and the flipped passes, each in its frame."""
    logits = [logit0]
    for dims, o in flipped:
        fk, hk = o[b, FEAT:].float(), o[b, :1].float().sigmoid()
        logits.append(model.edge_head(model.path_features(fk, hk, mirror_points(paths, dims))).squeeze(-1))
    return torch.stack(logits, 1).double().mean(1)


@torch.no_grad()
def predict(model, ds, device, node_threshold, workers, batch=8):
    """T.predict in 2D; rows carry a zero third coordinate and the 3D-format cache path."""
    model.eval()
    rows = []
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=D2.collate)
    offset = 0
    for images, nodes, edges, geometry in loader:
        flipped = [] if FLIP_AVERAGE_EDGES else None
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            out = model.forward_image(images.to(device))
            decoded = D2.decoding_output(model, images.to(device), out, keep=flipped)
            if FLIP_AVERAGE_EDGES and not D.FLIP_AVERAGE:
                flipped = flip_passes(model, images.to(device))
        feats, heat, prob = out[:, FEAT:].float(), out[:, :1].float().sigmoid(), out[:, 3].float().sigmoid()
        found = D2.peaks(decoded, node_threshold)
        contacts, dist, label = traced_pairs(prob, [p for p, _ in found])
        for b, (p, score) in enumerate(found):
            metric = geometry[b]['metric'].to(device) / SIZE
            row = dict(nodes=D2.lift((p / SIZE).cpu().numpy()), node_scores=score.cpu().numpy(), pairs=np.zeros((0, 2), int),
                       edge_scores=None, curves=None, traced=None, interior=None, via=None)
            pairs = T.patch_candidates(p, metric, contacts[b]) if len(p) >= 2 else None
            if pairs is not None and len(pairs):
                paths, traced = build_paths(p, pairs, contacts[b], dist[b], label[b])
                x = model.path_features(feats[b], heat[b], paths)
                interior = T.choose_interior(to_mm(paths, metric[None].expand(len(paths), 2, 2)), traced, T.voxel_size(metric))
                curves = model.path_curves(x, paths, interior, traced)
                if T.MODE['compress_tol']:
                    curves, kept = T.compress_curves(curves, T.MODE['compress_tol'], interior)
                    row['interior_compressed'] = kept.cpu().numpy()
                edge_logit = model.edge_head(x).squeeze(-1)
                if flipped is not None:
                    edge_logit = flip_edge_logits(model, flipped, b, paths, edge_logit)
                row.update(pairs=pairs.cpu().numpy(), edge_scores=edge_logit.sigmoid().cpu().numpy(),
                           curves=D2.lift((curves / SIZE).cpu().numpy()), traced=traced.cpu().numpy(), interior=interior.cpu().numpy())
            record = ds.records[offset + b]
            row.update(sample_id=record.sample_id, cache=str(record.cache))
            rows.append(row)
        offset += len(images)
    model.train()
    return rows


def final_evaluation(model, a, monitor, val_ids, device, out_dir, name='final.json'):
    """T.final_evaluation in 2D (no pass-through)."""
    monitor_ds, val_ds = D2.make_dataset(a.dataset, monitor, augment=False), D2.make_dataset(a.dataset, val_ids, augment=False)
    node_t = D.select_node_threshold(predict(model, monitor_ds, device, min(D.NODE_THRESHOLDS), a.workers, a.eval_batch))
    train_rows = predict(model, monitor_ds, device, node_t, a.workers, a.eval_batch)
    edge_t = D.select_edge_threshold(train_rows, node_t)
    val_rows = predict(model, val_ds, device, node_t, a.workers, a.eval_batch)
    (out_dir / name.replace('.json', '-validation-rows.pkl')).write_bytes(pickle.dumps(val_rows))
    traced_share = float(np.mean(np.concatenate([r['traced'] for r in val_rows if r['traced'] is not None] or [np.zeros(0)])))
    interior = np.concatenate([r['interior'] for r in val_rows if r['interior'] is not None] or [np.zeros(0, int)])
    result = dict(dataset=a.dataset, dims=2, units=D2.plan_entry(a.dataset)['units'], model='traced+adaptive', seed=a.seed,
                  mode=dict(T.MODE), offset_radius=a.offset_radius, backbone=a.backbone, feature_channels=a.feature_channels,
                  updates=a.updates, batch=a.batch, lr=a.lr, augment=not a.no_augment, flip=bool(a.flip),
                  sigma=float(a.sigma or SIGMA), nms=D.NMS, flip_average=D.FLIP_AVERAGE, flip_average_edges=FLIP_AVERAGE_EDGES,
                  thresholds=dict(node=node_t, edge=edge_t, policy='train monitor only; candidates = geodesic contacts' + (' U 16-NN over retained nodes' if T.MODE['knn_fallback'] else ' only')),
                  train_monitor=D.evaluate(train_rows, node_t, edge_t), validation=D.evaluate(val_rows, node_t, edge_t),
                  validation_by_arc_length=T.length_breakdown(val_rows, node_t, edge_t),
                  validation_candidates=dict(traced_fraction=traced_share, interior_histogram={str(m): int((interior == m).sum()) for m in model.interiors}))
    (out_dir / name).write_text(json.dumps(result, indent=1))
    print('FINAL ' + json.dumps(result), flush=True)


def neighbourhood_offsets(nodes, device, radius):
    """T.neighbourhood_offsets in 2D: offset targets at every pixel within `radius` of each GT node's rounded pixel."""
    r = int(np.floor(radius))
    g = torch.arange(-r, r + 1, device=device)
    ball = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).view(-1, 2)
    ball = ball[(ball.float() ** 2).sum(-1) <= radius ** 2]
    B = len(nodes)
    offset = torch.zeros(B, 2, SIZE, SIZE, device=device)
    mask = torch.zeros(B, SIZE, SIZE, dtype=torch.bool, device=device)
    for b, n in enumerate(nodes):
        v = n.to(device) * SIZE
        if not len(v):
            continue
        pix = (v.round().long()[:, None] + ball[None]).view(-1, 2)
        src = v[:, None].expand(-1, len(ball), 2).reshape(-1, 2)
        ok = ((pix >= 0) & (pix < SIZE)).all(1)
        pix, src = pix[ok], src[ok]
        d = (src - pix.float()).norm(dim=-1)
        flat = pix[:, 0] * SIZE + pix[:, 1]
        best = torch.full((SIZE ** 2,), float('inf'), device=device).scatter_reduce(0, flat, d, 'amin')
        win = d <= best[flat]
        pix, src = pix[win], src[win]
        offset[b, :, pix[:, 0], pix[:, 1]] = (src - pix.float()).T
        mask[b, pix[:, 0], pix[:, 1]] = True
    return offset, mask


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=sorted(json.loads(D2.PLAN2D.read_text())['datasets']), required=True)
    p.add_argument('--updates', type=int, default=15000)
    p.add_argument('--warmup-gt', type=int, default=2000)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--train-peak-threshold', type=float, default=0.2)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--eval-batch', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--init-from', type=Path, help='Warm start from a 2D stage-1 checkpoint (matching tensors)')
    p.add_argument('--run-name', default=None)
    p.add_argument('--soft-tracing', action='store_true')
    p.add_argument('--no-knn-fallback', action='store_true')
    p.add_argument('--backbone', choices=D2.BACKBONES, default=None)
    p.add_argument('--offset-radius', type=float, default=1.75)
    p.add_argument('--arc-penalty', type=float, default=0.1)
    p.add_argument('--feature-channels', type=int, default=32)
    p.add_argument('--k-rule', choices=['fixed24', 'fixed32', 'fixed48'], default=None, help="Default 'fixed24' (3D default since 11 Nov 2026)")
    p.add_argument('--compress-tol', type=float, default=None, help='Output compression tolerance in pixels (default 0.5, as 3D)')
    p.add_argument('--seed', type=int, default=364505)
    p.add_argument('--eval-every', type=int, default=0)
    p.add_argument('--no-augment', action='store_true')
    p.add_argument('--sigma', type=float, default=None)
    p.add_argument('--nms', type=int, default=None)
    p.add_argument('--flip', action='store_true')
    p.add_argument('--flip-average', action='store_true')
    p.add_argument('--flip-average-edges', action='store_true')
    p.add_argument('--evaluate-only', action='store_true')
    a = p.parse_args()
    T.MODE.update(arc_penalty=a.arc_penalty, soft=a.soft_tracing, knn_fallback=not a.no_knn_fallback)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out_dir = a.output / a.dataset / (a.run_name or 'traced_adaptive')
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = json.loads((out_dir / 'final.json').read_text()).get('mode', {}) if a.evaluate_only and (out_dir / 'final.json').exists() else {}
    if a.evaluate_only:
        T.MODE['arc_penalty'] = saved.get('arc_penalty', 0.0)
    for key, arg, train_default in (('k_rule', a.k_rule, T.K_RULE_DEFAULT), ('compress_tol', a.compress_tol, T.COMPRESS_TOL_DEFAULT)):
        T.MODE[key] = arg if arg is not None else (saved.get(key, T.MODE_DEFAULTS[key]) if a.evaluate_only else train_default)
    T.MODE['single_head'] = bool(saved.get('single_head', False)) if a.evaluate_only else True
    a.backbone = D.resolve_backbone(a, out_dir)
    heat_record = D.resolve_heat(a, out_dir)
    D.FLIP_AVERAGE = bool(a.flip_average)
    global FLIP_AVERAGE_EDGES
    FLIP_AVERAGE_EDGES = bool(a.flip_average_edges)
    plan = D2.plan_entry(a.dataset)
    train_ids, val_ids, monitor = plan['train_ids'], plan['val_ids'], plan['monitor_train']
    if a.smoke:
        train_ids, val_ids, monitor = train_ids[:8], val_ids[:4], train_ids[:4]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TracedDenseGraph2D(backbone=a.backbone, feature_channels=a.feature_channels).to(device)
    if a.evaluate_only:
        state = torch.load(out_dir / 'model.pt', map_location=device)
        model.load_state_dict(state['model'])
        a.flip = a.flip or state.get('args', {}).get('flip') == 'True'
        name = D.eval_name('final-v2.json', a.nms, heat_record['nms'], D.FLIP_AVERAGE, FLIP_AVERAGE_EDGES)
        if FLIP_AVERAGE_EDGES and ((out_dir / name).exists() or (out_dir / name.replace('.json', '-validation-rows.pkl')).exists()):
            raise SystemExit(f'{out_dir / name} (or its validation rows) exists; not overwriting')
        final_evaluation(model, a, monitor, val_ids, device, out_dir, name=name)
        return
    if a.init_from:
        (out_dir / 'warm-start.json').write_text(json.dumps(D.warm_start(model, a.init_from, device), indent=1))
    train_ds = D2.make_dataset(a.dataset, train_ids, augment=not a.no_augment, flip=a.flip)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.updates, pct_start=0.05)
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=a.updates * a.batch)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                         collate_fn=D2.collate, drop_last=True, persistent_workers=a.workers > 0)
    log = (out_dir / 'training.jsonl').open('a')
    curve_ds = D2.curve_sets(a, plan) if a.eval_every else None
    start, step = time.time(), 0
    for images, nodes, edges, geometry in loader:
        step += 1
        heat_t, offset_t, peak_t, line_t = D2.targets(nodes, geometry, device, sigma=a.sigma)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model.forward_image(images.to(device))
        node_loss = focal(out[:, :1].float(), heat_t)
        if a.offset_radius > 0:
            offset_t, peak_t = neighbourhood_offsets(nodes, device, a.offset_radius)
        m = peak_t.unsqueeze(1).expand_as(offset_t)
        off_loss = F.l1_loss(out[:, 1:3].float()[m], offset_t[m]) if m.any() else out.sum() * 0
        line_loss = F.binary_cross_entropy_with_logits(out[:, 3:4].float(), line_t, pos_weight=torch.tensor(5.0, device=device))
        feats, heat, prob = out[:, FEAT:].float(), out[:, :1].float().sigmoid().detach(), out[:, 3].float().sigmoid().detach()
        sources = [('gt', None)] + ([('pred', D2.peaks(out.detach(), a.train_peak_threshold))] if step > a.warmup_gt else [])
        edge_terms, geo_terms, traced_counts = [], [], []
        for kind, predicted in sources:
            cands, maps = [], []
            for b in range(len(images)):
                metric = geometry[b]['metric'].to(device) / SIZE
                gt_px = nodes[b].to(device) * SIZE
                if kind == 'gt':
                    c = gt_px + torch.randn_like(gt_px) * (0.5 / float(metric[0].norm()))
                    mp = {i: i for i in range(len(gt_px))}
                else:
                    c = predicted[b][0][:D.MAX_PEAKS]
                    mp = D.match(c @ metric.T, gt_px @ metric.T)
                cands.append(c)
                maps.append(mp)
            contacts, dist, label = traced_pairs(prob, cands)
            for b in range(len(images)):
                metric = geometry[b]['metric'].to(device) / SIZE
                res = patch_terms(model, feats[b], heat[b], cands[b], nodes[b].to(device) * SIZE, edges[b].to(device),
                                  geometry[b]['guides'].to(device) * SIZE, metric, maps[b], contacts[b], dist[b], label[b])
                if res is None:
                    continue
                edge_terms.append(res[0])
                if res[1] is not None:
                    geo_terms.append(res[1])
                traced_counts.append(float(res[2].float().mean()))
        edge_loss = torch.stack(edge_terms).mean() if edge_terms else out.sum() * 0
        geo_loss = torch.cat(geo_terms).mean() if geo_terms else out.sum() * 0
        loss = node_loss + off_loss + line_loss + edge_loss + geo_loss
        assert torch.isfinite(loss), 'nonfinite loss'
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or a.smoke:
            row = dict(step=step, seconds=time.time() - start, node=float(node_loss), centerline=float(line_loss), edge=float(edge_loss),
                       max_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0,
                       geometry_mm=float(geo_loss), traced_pair_fraction=float(np.mean(traced_counts)) if traced_counts else 0.0,
                       predicted_candidates=step > a.warmup_gt)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print('STEP ' + json.dumps(row), flush=True)
        if a.eval_every and (step % a.eval_every == 0 or step == a.updates):
            D.log_curve(out_dir, step, start, D.curve_point(predict, model, a, *curve_ds, device))
    torch.save(dict(model=model.state_dict(), args={k: str(v) for k, v in vars(a).items()}), out_dir / 'model.pt')
    final_evaluation(model, a, monitor, val_ids, device, out_dir, name=D.eval_name('final.json', a.nms, a.nms, D.FLIP_AVERAGE, FLIP_AVERAGE_EDGES))


if __name__ == '__main__':
    main()
