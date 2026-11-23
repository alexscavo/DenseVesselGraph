#!/usr/bin/env python3
"""2D twin of the dense model, stage 1 (16 Nov 2026): scripts/dense_graph_20261030.py in two dimensions.

Replaces scripts/dense_graph_2d_20261030.py (a port of the 30 Oct stage 1 that did not follow the later 3D changes).
Rule: everything that does not depend on the dimension is IMPORTED from the 3D module D (candidate rule, matching, edge
labels, guide orientation, evaluation and threshold selection, warm start, learning curves, recorded sigma / NMS /
backbone, output naming), so it cannot drift; only what depends on the dimension is written here, line for line after D:
  - data: crops of experiments/native2d_graphs_20261116/plan2d.json (3D-format caches with a zero third coordinate, built
    by scripts/native2d_graph_caches_20261116.py: re-contracted crops, entries '<dataset>' and '<dataset>-simp2' = GT
    simplified at the 2-unit matching tolerance, as the 3D '-simp2' entries at 2 mm); RGB input x / 255 - 0.5;
    coordinates in array-index order (row, column) like the 3D voxel order;
  - augmentation = the 3D one: random quarter turns (one plane in 2D), optional axis flips (--flip), then the same MONAI
    Gaussian-noise transform as data/loaders/synthetic_mri.py (p 0.35, std 0.015);
  - network: MONAI BasicUNet(spatial_dims=2, in_channels=3), channels: heat, 2 offsets, centreline, F features
    (U-Net wide by default, as 3D since 12 Nov 2026); corridor 24 x 11 strip around the chord, 2D CNN; heads as 3D;
  - targets (heat sigma, offsets, centreline dilated 3x3), peaks (NMS window --nms), flip-averaged node decoding
    (--flip-average: mean heat over the 4 axis-flip combinations, the 2D counterpart of the 8 in 3D).
Units: 'mm' in the imported code is the native unit of the crop (pixel for AV-WIDE / OCTA-Synth, micron for REAVER).
Predicted rows are written with a zero third coordinate, so D.evaluate scores them against the caches unchanged.
No test split exists for the 2D data; thresholds are chosen on the training monitor only.
"""
import argparse
import json
import random
import sys
import time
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
from oracle_geometry_20261030 import chamfer, to_mm, polyline  # noqa: E402
import dense_graph_20261030 as D  # noqa: E402

PLAN2D = ROOT / 'experiments/native2d_graphs_20261116/plan2d.json'
SIZE = 128
FEAT = 4  # heat, offset (row, column), centreline, then F features
L, S = D.L, D.S
BACKBONES = ['unet', 'unet_wide']  # U-KAN / DSCNet blocks exist in 3D only
FLIPS = [(2,), (3,), (2, 3)]  # the 3 flipped passes of the input (B, C, H, W), unflipped pass excluded


# ----------------------------------------------------------------------------- data
def plan_entry(name):
    return json.loads(PLAN2D.read_text())['datasets'][name]


class Record:
    def __init__(self, sample_id, image, cache):
        self.sample_id, self.image, self.cache = sample_id, image, cache


def records(dataset, ids):
    entry = plan_entry(dataset)
    root = Path(entry['root'])
    return [Record(i, entry['images'][i], root / f'{i}.npz') for i in ids]


_NOISE = None


def noise_transform():
    """The image-noise transform of the 3D training loader (synthetic_mri._build_training_intensity_transform)."""
    global _NOISE
    if _NOISE is None:
        from data.loaders.synthetic_mri import _build_training_intensity_transform
        _NOISE = _build_training_intensity_transform(0.35, 0.015, None)
    return _NOISE


def rotate_points(points, k):
    """Index coordinates (..., 2) (row, column) under torch.rot90(image, k, dims=(-2, -1)) of a SIZE x SIZE image:
    one quarter turn maps (r, c) -> (SIZE - 1 - c, r)."""
    for _ in range(k % 4):
        points = torch.stack([SIZE - 1 - points[..., 1], points[..., 0]], -1)
    return points


def rotate_metric(metric, k):
    """Metric (2x2, index units -> native) after k quarter turns: physical = M @ old = M @ R^-1 @ new."""
    r_inv = torch.tensor([[0., 1.], [-1., 0.]], dtype=metric.dtype)  # inverse of new = [[0, -1], [1, 0]] @ old
    for _ in range(k % 4):
        metric = metric @ r_inv
    return metric


class Native2DDataset(torch.utils.data.Dataset):
    """Crops of a plan2d entry: image (3, 128, 128) and the 3D-format cache (third coordinate dropped)."""

    def __init__(self, recs, augment=False, flip=False):
        self.records, self.augment, self.flip = list(recs), bool(augment), bool(flip)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image
        r = self.records[index]
        with Image.open(r.image) as im:
            array = np.asarray(im.convert('RGB'), dtype=np.float32)
        assert array.shape == (SIZE, SIZE, 3)
        image = torch.from_numpy((array / 255. - .5).transpose(2, 0, 1).copy())
        with np.load(r.cache) as z:
            nodes = torch.from_numpy(z['nodes'][:, :2].astype(np.float32))
            edges = torch.from_numpy(z['edges'].reshape(-1, 2).astype(np.int64))
            guides = torch.from_numpy(z['guides'][..., :2].astype(np.float32)).reshape(-1, 64, 2)
            metric = torch.from_numpy(z['metric'][:2, :2].astype(np.float32))
        if self.augment:
            k = random.randint(0, 3)
            image = torch.rot90(image, k, dims=(1, 2))
            nodes = rotate_points(nodes * SIZE, k) / SIZE
            guides = rotate_points(guides * SIZE, k) / SIZE
            metric = rotate_metric(metric, k)
            if self.flip:
                for axis in range(2):
                    if random.random() < 0.5:
                        image = image.flip(1 + axis)
                        nodes, guides, metric = nodes.clone(), guides.clone(), metric.clone()
                        nodes[:, axis] = (SIZE - 1) / SIZE - nodes[:, axis]
                        guides[..., axis] = (SIZE - 1) / SIZE - guides[..., axis]
                        metric[:, axis] = -metric[:, axis]
            image = noise_transform()(image)
        return image, nodes, edges, dict(guides=guides, metric=metric)


def make_dataset(dataset, ids, augment, flip=False):
    return Native2DDataset(records(dataset, ids), augment=augment, flip=flip)


def collate(batch):
    return (torch.stack([torch.as_tensor(b[0]) for b in batch]), [b[1] for b in batch], [b[2] for b in batch],
            [b[3] for b in batch])


# ----------------------------------------------------------------------------- targets / decoding
GRID = None


def targets(nodes, geometry, device, sigma=None):
    """2D node_heatmap_probe_20261030.targets: heat (peak at the rounded pixel), offsets, peak mask, centreline."""
    global GRID
    sigma = SIGMA if sigma is None else float(sigma)
    if GRID is None or GRID.device != torch.device(device):
        axis = torch.arange(SIZE, device=device, dtype=torch.float32)
        GRID = torch.stack(torch.meshgrid(axis, axis, indexing='ij'), -1).view(-1, 2)
    B = len(nodes)
    heat = torch.zeros(B, SIZE ** 2, device=device)
    offset = torch.zeros(B, 2, SIZE, SIZE, device=device)
    peak = torch.zeros(B, SIZE, SIZE, dtype=torch.bool, device=device)
    line = torch.zeros(B, 1, SIZE, SIZE, device=device)
    for b, (n, g) in enumerate(zip(nodes, geometry)):
        v = n.to(device) * SIZE
        if len(v):
            c = v.round().clamp(0, SIZE - 1)
            for chunk in torch.split(c, 32):
                d2 = ((GRID[:, None, :] - chunk[None]) ** 2).sum(-1)
                heat[b] = torch.maximum(heat[b], torch.exp(-d2 / (2 * sigma ** 2)).amax(1))
            i = c.long()
            peak[b, i[:, 0], i[:, 1]] = True
            offset[b, :, i[:, 0], i[:, 1]] = (v - c).T
        guides = g['guides'].to(device) * SIZE
        if len(guides):
            dense = F.interpolate(guides.transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)
            j = dense.reshape(-1, 2).round().clamp(0, SIZE - 1).long()
            line[b, 0, j[:, 0], j[:, 1]] = 1.0
    line = F.max_pool2d(line, 3, 1, 1)
    return heat.view(B, 1, SIZE, SIZE), offset, peak, line


@torch.no_grad()
def decoding_output(model, images, out, keep=None):
    """D.decoding_output in 2D: with D.FLIP_AVERAGE, channel 0 = logit of the sigmoid heat averaged over the 4 axis-flip
    combinations of the input (each flipped back); other channels from the unflipped pass. keep: as in D."""
    if not D.FLIP_AVERAGE:
        return out
    heat = out[:, :1].float().sigmoid()
    for dims in FLIPS:
        flipped = model.forward_image(images.flip(dims))
        if keep is not None:
            keep.append((dims, flipped))
        heat = heat + flipped[:, :1].float().sigmoid().flip(dims)
    out = out.float().clone()
    out[:, :1] = torch.logit((heat / (len(FLIPS) + 1)).clamp(1e-7, 1 - 1e-7))
    return out


@torch.no_grad()
def peaks(out, threshold, nms=None):
    """Heatmap local maxima in an nms x nms window (None = D.NMS) with score >= threshold, highest first (pixels)."""
    k = D.NMS if nms is None else int(nms)
    heat = out[:, :1].float().sigmoid()
    keep = (heat == F.max_pool2d(heat, k, 1, k // 2)) & (heat >= threshold)
    result = []
    for b in range(len(out)):
        idx = keep[b, 0].nonzero()
        off = out[b, 1:3].float()[:, idx[:, 0], idx[:, 1]].T
        score = heat[b, 0][keep[b, 0]]
        order = score.argsort(descending=True)
        result.append(((idx.float() + off).clamp(-0.5, SIZE - 0.5)[order], score[order]))
    return result


def lift(x):
    """(..., 2) -> (..., 3) with a zero third coordinate (rows scored by D.evaluate against the 3D-format caches)."""
    x = np.asarray(x)
    return np.concatenate([x, np.zeros(x.shape[:-1] + (1,), x.dtype)], -1)


# ----------------------------------------------------------------------------- model
def frame(a, b):
    """2D chord frame: d = b - a, unit tangent t, unit normal u (t turned by a quarter)."""
    d = b - a
    t = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    return d, t, torch.stack([-t[..., 1], t[..., 0]], -1)


class DenseGraph2D(nn.Module):
    def __init__(self, mode='spline', interior=6, radius=12.0, backbone='unet', feature_channels=32):
        super().__init__()
        from monai.networks.nets import BasicUNet
        assert backbone in BACKBONES, f'2D backbones: {BACKBONES}'
        self.mode, self.m, self.radius, self.fc = mode, interior, float(radius), int(feature_channels)
        features = D.WIDTHS.get(backbone, (32, 32, 64, 128, 256, 32))
        self.unet = BasicUNet(spatial_dims=2, in_channels=3, out_channels=FEAT + self.fc, features=features)
        with torch.no_grad():
            self.unet.final_conv.bias[0] = -4.6
        self.corridor = nn.Sequential(
            nn.Conv2d(self.fc, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(64, 64, 3, stride=(1, 2), padding=1), nn.GELU())
        width = 64 * 12 * 3 + 3 + 2 * self.fc + 2
        self.edge_head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1))
        self.geometry_head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 2 * interior))
        nn.init.zeros_(self.geometry_head[-1].weight)
        nn.init.zeros_(self.geometry_head[-1].bias)
        if mode == 'spline':
            basis, greville = cubic_basis(interior + 2, 64)
            self.register_buffer('basis', basis)
            self.register_buffer('anchor', greville[1:-1])
        else:
            self.register_buffer('anchor', torch.arange(1, interior + 1) / (interior + 1))

    def forward_image(self, images):
        return self.unet(images)

    def pair_features(self, volume, heat, a, b):
        """Corridor + endpoint features for pairs a->b (pixels, row / column) of one crop."""
        d, t, u = frame(a, b)
        s = torch.linspace(-0.1, 1.1, L, device=a.device)
        o = torch.linspace(-self.radius, self.radius, S, device=a.device)
        p = a[:, None, None] + s[None, :, None, None] * d[:, None, None] + o[None, None, :, None] * u[:, None, None]
        grid = (p / (SIZE - 1) * 2 - 1).flip(-1)
        corridor = F.grid_sample(volume[None], grid[None].reshape(1, -1, S, 2), align_corners=True)
        corridor = corridor.view(volume.shape[0], len(a), L, S).transpose(0, 1)
        ends = torch.stack([a, b], 1)
        g = (ends / (SIZE - 1) * 2 - 1).flip(-1).view(1, -1, 1, 2)
        point = F.grid_sample(torch.cat([volume, heat], 0)[None], g, align_corners=True).view(volume.shape[0] + 1, len(a), 2)
        endpoint = point[:-1].permute(1, 2, 0).reshape(len(a), -1)
        return torch.cat([self.corridor(corridor).flatten(1), d.norm(dim=-1, keepdim=True) / SIZE, d / SIZE,
                          endpoint, point[-1]], -1)

    def curves(self, x, a, b):
        d, t, u = frame(a, b)
        local = self.geometry_head(x).view(len(a), self.m, 2) * self.radius
        interior = a[:, None] + self.anchor[None, :, None] * d[:, None] + local[..., :1] * t[:, None] + local[..., 1:] * u[:, None]
        points = torch.cat([a[:, None], interior, b[:, None]], 1)
        if self.mode == 'chord':
            return torch.stack([a, b], 1)
        return self.basis @ points if self.mode == 'spline' else polyline(points)


def patch_terms(model, feats, heat_map, nodes_px, gt_px, gt_edges, guides, metric, use_pred, jitter_mm, pixel_mm):
    """D.patch_terms in 2D (only the 2x2 metric expand differs)."""
    cand = nodes_px if use_pred else gt_px + torch.randn_like(gt_px) * (jitter_mm / pixel_mm)
    if len(cand) < 2:
        return None
    cand_mm = cand @ metric.T
    pairs = D.candidate_pairs(cand_mm)
    mapping = D.match(cand_mm, gt_px @ metric.T) if use_pred else {i: i for i in range(len(gt_px))}
    labels = D.pair_labels(pairs, mapping, gt_edges)
    negatives = torch.nonzero(labels == 0).squeeze(-1)
    if len(negatives) > D.MAX_NEGATIVES:
        keep = torch.cat([torch.nonzero(labels > 0).squeeze(-1), negatives[torch.randperm(len(negatives), device=negatives.device)[:D.MAX_NEGATIVES]]])
        pairs, labels = pairs[keep], labels[keep]
    x = model.pair_features(feats, heat_map, cand[pairs[:, 0]], cand[pairs[:, 1]])
    logits = model.edge_head(x).squeeze(-1)
    pos = labels.sum()
    edge = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=((len(labels) - pos) / pos.clamp_min(1)).clamp(max=20.0))
    geo = None
    positive = labels.bool()
    if positive.any() and model.mode != 'chord':
        pp = pairs[positive]
        curve = model.curves(x[positive], cand[pp[:, 0]], cand[pp[:, 1]])
        ref = D.guide_for(pp, mapping, gt_edges, guides, gt_px)
        m = metric[None].expand(len(pp), 2, 2)
        geo = chamfer(to_mm(curve, m), to_mm(ref, m))
    return edge, geo


@torch.no_grad()
def predict(model, ds, device, node_threshold, workers, batch=8):
    """D.predict in 2D; rows carry a zero third coordinate and the 3D-format cache path."""
    model.eval()
    rows = []
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate)
    offset = 0
    for images, nodes, edges, geometry in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            out = model.forward_image(images.to(device))
            decoded = decoding_output(model, images.to(device), out)
        feats = out[:, FEAT:].float()
        heat = out[:, :1].float().sigmoid()
        for b, (p, score) in enumerate(peaks(decoded, node_threshold)):
            metric = geometry[b]['metric'].to(device) / SIZE
            pairs = D.candidate_pairs(p @ metric.T)
            probs = curves = None
            if len(pairs):
                x = model.pair_features(feats[b], heat[b], p[pairs[:, 0]], p[pairs[:, 1]])
                probs = model.edge_head(x).squeeze(-1).sigmoid().cpu().numpy()
                curves = lift((model.curves(x, p[pairs[:, 0]], p[pairs[:, 1]]) / SIZE).cpu().numpy())
            record = ds.records[offset + b]
            rows.append(dict(sample_id=record.sample_id, cache=str(record.cache), nodes=lift((p / SIZE).cpu().numpy()),
                             node_scores=score.cpu().numpy(), pairs=pairs.cpu().numpy(), edge_scores=probs, curves=curves))
        offset += len(images)
    model.train()
    return rows


def curve_sets(a, plan):
    """D.curve_sets on a plan2d entry."""
    monitor, val = plan['monitor_train'], plan.get('monitor_val') or plan['val_ids'][:256]
    if a.smoke:
        monitor, val = plan['train_ids'][:4], plan['val_ids'][:4]
    return make_dataset(a.dataset, monitor, augment=False), make_dataset(a.dataset, val, augment=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=sorted(json.loads(PLAN2D.read_text())['datasets']), required=True)  # plan2d entry
    p.add_argument('--mode', choices=['spline', 'polyline', 'chord'], default='spline')
    p.add_argument('--interior', type=int, default=6)
    p.add_argument('--updates', type=int, default=15000)
    p.add_argument('--warmup-gt', type=int, default=2000, help='Updates with GT-node candidates only')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--train-peak-threshold', type=float, default=0.2)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--eval-batch', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--init-from', type=Path, help='Warm start from a 2D dense-model checkpoint (matching tensors)')
    p.add_argument('--run-name', default=None, help='Output subfolder name')
    p.add_argument('--evaluate-only', action='store_true', help='Re-evaluate the saved model.pt')
    p.add_argument('--backbone', choices=BACKBONES, default=None, help='Default as 3D: unet_wide for a new run, else recorded')
    p.add_argument('--feature-channels', type=int, default=32)
    p.add_argument('--seed', type=int, default=364505)
    p.add_argument('--eval-every', type=int, default=0)
    p.add_argument('--no-augment', action='store_true')
    p.add_argument('--flip', action='store_true', help='Add random axis flips to the training augmentation (3D: --flip)')
    p.add_argument('--sigma', type=float, default=None)
    p.add_argument('--nms', type=int, default=None)
    p.add_argument('--extra-nms', type=int, nargs='*', default=[])
    p.add_argument('--eval-at-start', action='store_true')
    p.add_argument('--flip-average', action='store_true')
    a = p.parse_args()
    D.FLIP_AVERAGE = bool(a.flip_average)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out_dir = a.output / a.dataset / (a.run_name or (a.mode + (str(a.interior) if a.mode != 'chord' else '')))
    out_dir.mkdir(parents=True, exist_ok=True)
    a.backbone = D.resolve_backbone(a, out_dir)
    record = D.resolve_heat(a, out_dir)
    trained_nms = record['nms'] if a.evaluate_only else a.nms
    plan = plan_entry(a.dataset)
    train_ids, val_ids, monitor = plan['train_ids'], plan['val_ids'], plan['monitor_train']
    if a.smoke:
        train_ids, val_ids, monitor = train_ids[:8], val_ids[:4], train_ids[:4]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_ds = make_dataset(a.dataset, train_ids, augment=not a.no_augment, flip=a.flip)
    model = DenseGraph2D(a.mode, a.interior, backbone=a.backbone, feature_channels=a.feature_channels).to(device)
    if a.init_from and not a.evaluate_only:
        (out_dir / 'warm-start.json').write_text(json.dumps(D.warm_start(model, a.init_from, device), indent=1))
    if a.evaluate_only:
        state = torch.load(out_dir / 'model.pt', map_location=device)
        model.load_state_dict(state['model'])
        a.flip = a.flip or state.get('args', {}).get('flip') == 'True'
        final_evaluations(model, a, monitor, val_ids, device, out_dir, 'final-v2.json', trained_nms)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.updates, pct_start=0.05)
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=a.updates * a.batch)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    log = (out_dir / 'training.jsonl').open('a')
    curve_ds = curve_sets(a, plan) if a.eval_every else None
    start, step = time.time(), 0
    if a.eval_every and a.eval_at_start:
        D.log_curve(out_dir, 0, start, D.curve_point(predict, model, a, *curve_ds, device))
    for images, nodes, edges, geometry in loader:
        step += 1
        heat_t, offset_t, peak_t, line_t = targets(nodes, geometry, device, sigma=a.sigma)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model.forward_image(images.to(device))
        node_loss = focal(out[:, :1].float(), heat_t)
        m = peak_t.unsqueeze(1).expand_as(offset_t)
        off_loss = F.l1_loss(out[:, 1:3].float()[m], offset_t[m]) if m.any() else out.sum() * 0
        line_loss = F.binary_cross_entropy_with_logits(out[:, 3:4].float(), line_t, pos_weight=torch.tensor(5.0, device=device))
        feats, heat = out[:, FEAT:].float(), out[:, :1].float().sigmoid().detach()
        use_pred = step > a.warmup_gt
        predicted = peaks(out.detach(), a.train_peak_threshold) if use_pred else [(None, None)] * len(images)
        edge_terms, geo_terms = [], []
        for b in range(len(images)):
            metric = geometry[b]['metric'].to(device) / SIZE
            gt_px = nodes[b].to(device) * SIZE
            for pred_mode in ([False, True] if use_pred else [False]):
                cand = predicted[b][0][:D.MAX_PEAKS] if pred_mode else None
                res = patch_terms(model, feats[b], heat[b], cand, gt_px, edges[b].to(device),
                                  geometry[b]['guides'].to(device) * SIZE, metric, pred_mode, 0.5, float(metric[0].norm()))
                if res is None:
                    continue
                edge_terms.append(res[0])
                if res[1] is not None:
                    geo_terms.append(res[1])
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
            row = dict(step=step, seconds=time.time() - start, node=float(node_loss), offset=float(off_loss), centerline=float(line_loss),
                       max_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0,
                       edge=float(edge_loss), geometry_mm=float(geo_loss), predicted_candidates=use_pred)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print('STEP ' + json.dumps(row), flush=True)
        if a.eval_every and (step % a.eval_every == 0 or step == a.updates):
            D.log_curve(out_dir, step, start, D.curve_point(predict, model, a, *curve_ds, device))
    torch.save(dict(model=model.state_dict(), args={k: str(v) for k, v in vars(a).items()}), out_dir / 'model.pt')
    final_evaluations(model, a, monitor, val_ids, device, out_dir, 'final.json', trained_nms)


def final_evaluations(model, a, monitor, val_ids, device, out_dir, base, trained_nms):
    """D.final_evaluations: at the run's window, then at each --extra-nms window."""
    for k in [a.nms] + [k for k in getattr(a, 'extra_nms', []) if k != a.nms]:
        assert k >= 1 and k % 2 == 1, 'decoding windows must be odd positive integers'
        D.NMS = k
        final_evaluation(model, a, monitor, val_ids, device, out_dir, name=D.eval_name(base, k, trained_nms, D.FLIP_AVERAGE))
    D.NMS = a.nms


def final_evaluation(model, a, monitor, val_ids, device, out_dir, name='final.json'):
    """D.final_evaluation with the 2D datasets and predict."""
    import pickle
    monitor_ds = make_dataset(a.dataset, monitor, augment=False)
    val_ds = make_dataset(a.dataset, val_ids, augment=False)
    node_t = D.select_node_threshold(predict(model, monitor_ds, device, min(D.NODE_THRESHOLDS), a.workers, a.eval_batch))
    train_rows = predict(model, monitor_ds, device, node_t, a.workers, a.eval_batch)
    edge_t = D.select_edge_threshold(train_rows, node_t)
    val_rows = predict(model, val_ds, device, node_t, a.workers, a.eval_batch)
    (out_dir / name.replace('.json', '-validation-rows.pkl')).write_bytes(pickle.dumps(val_rows))
    fixed = predict(model, val_ds, device, 0.5, a.workers, a.eval_batch)
    result = dict(dataset=a.dataset, dims=2, units=plan_entry(a.dataset)['units'], mode=a.mode, seed=a.seed, backbone=a.backbone,
                  feature_channels=a.feature_channels, interior=a.interior, updates=a.updates, batch=a.batch, lr=a.lr,
                  augment=not a.no_augment, flip=bool(a.flip), sigma=float(a.sigma or SIGMA), nms=D.NMS,
                  flip_average=D.FLIP_AVERAGE, thresholds=dict(node=node_t, edge=edge_t, policy='train monitor only; candidates = 16-NN over retained nodes'),
                  train_monitor=D.evaluate(train_rows, node_t, edge_t), validation=D.evaluate(val_rows, node_t, edge_t),
                  validation_fixed_0p5=D.evaluate(fixed, 0.5, 0.5))
    (out_dir / name).write_text(json.dumps(result, indent=1))
    print('FINAL ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
