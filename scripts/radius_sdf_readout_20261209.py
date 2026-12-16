#!/usr/bin/env python3
"""SDF channel readout at the GT centreline (9 Dec 2026; docs/research/radius_20261208.md "Is the label the limit?").

The v1 model (traced_unet_wide_long_fc33_sdf_r1208) has a dense SDF channel (last feature channel, target = truncated
signed distance to the segmentation wall / 8 voxels; at a GT centreline point -8 x target = the GT radius label in
voxels: checked, median difference 0.00). Read that channel at every GT guide point (trilinear) and score it as a
radius predictor against the label, length-weighted by size bin, exactly as the radius head is scored. If the dense
channel reads the label much better than the radius head (~0.23 mm), the head is the bottleneck; if it is as bad, the
label is not recoverable from these features / this image at that precision.
Sanity: the TARGET SDF read the same way must give back the label (interpolation error only).
9 Dec: --nearest reads the nearest voxel (the convention under which target = label; trilinear dilutes thin vessels)
and --init-from loads a stage-1 checkpoint into the --run architecture (template).
usage: radius_sdf_readout_20261209.py --run DIR --out JSON [--limit N] [--workers W] [--nearest] [--init-from PT]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_heatmap_probe_20261030 as NHP  # noqa: E402
import radius_head_20261208 as RH  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402

BINS = RH.BINS


def sample(vol, pts):
    """vol (D,H,W), pts (N,3) voxel coords in (D,H,W) order -> (N,) trilinear."""
    n = torch.tensor(vol.shape, device=vol.device, dtype=torch.float32) - 1
    g = (pts / n * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
    return F.grid_sample(vol[None, None].float(), g, mode='bilinear', align_corners=True).view(-1)


def score(G, P, W, pat):
    binidx = np.digitize(G, BINS[1:-1])
    err, rel = np.abs(P - G), np.abs(P - G) / np.maximum(G, 1e-6)
    out = dict(mae_mm=float((err * W).sum() / W.sum()), rel=float((rel * W).sum() / W.sum()),
               bias_mm=float(((P - G) * W).sum() / W.sum()),
               mae_mm_by_bin=[float((err * W)[binidx == i].sum() / max(W[binidx == i].sum(), 1e-12)) for i in range(len(BINS) - 1)],
               rel_by_bin=[float((rel * W)[binidx == i].sum() / max(W[binidx == i].sum(), 1e-12)) for i in range(len(BINS) - 1)],
               length_share_by_bin=[float(W[binidx == i].sum() / W.sum()) for i in range(len(BINS) - 1)])
    return out


@torch.no_grad()
def run_split(model, entry, ids, device, workers, ch, nearest=False):
    ds = NHP.make_dataset(entry, ids, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=workers, collate_fn=lambda b: b)
    G, P, S, W, pat = [], [], [], [], []
    off = 0
    for batch in loader:
        images = torch.stack([b[0][0] for b in batch]).to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model.forward_image(images)
        for k, b in enumerate(batch):
            geo = b[4][0]
            sid = ds.records[off + k].sample_id
            if not len(geo['guides']):
                continue
            pts = (geo['guides'] * T.SIZE).reshape(-1, 3).to(device)
            metric = geo['metric'] / T.SIZE
            vox = T.voxel_size(metric)
            g_mm = (geo['guides'] * T.SIZE) @ metric.T
            length = (g_mm[:, 1:] - g_mm[:, :-1]).norm(dim=-1).sum(-1)
            w = (length[:, None] / T.SAMPLES).expand(-1, T.SAMPLES).reshape(-1)
            G.append(geo['guide_radius_mm'].reshape(-1).numpy())
            if nearest:
                i = pts.round().long().clamp(0, T.SIZE - 1)
                P.append((-8 * out[k, ch][i[:, 0], i[:, 1], i[:, 2]].float() * vox).clamp(min=0).cpu().numpy())
                S.append((-8 * geo['sdf'].to(device)[i[:, 0], i[:, 1], i[:, 2]].float() * vox).cpu().numpy())
            else:
                P.append((-8 * sample(out[k, ch], pts) * vox).clamp(min=0).cpu().numpy())
                S.append((-8 * sample(geo['sdf'].to(device), pts) * vox).cpu().numpy())
            W.append(w.numpy())
            pat += [sid.split('_')[1]] * len(w)
        off += len(batch)
    G, P, S, W = map(np.concatenate, (G, P, S, W))
    return dict(points=len(G), sdf_channel=score(G, P, W, pat), target_sdf_sanity=score(G, S, W, pat)), (G, P, W, np.array(pat))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--entry', default='PARSE-simp2-radius')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--nearest', action='store_true')
    p.add_argument('--init-from', type=Path)
    a = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    NHP.SDF_TARGET = True
    model, final = RH.load_frozen(a.run, device)
    if a.init_from:
        T.warm_start(model, a.init_from, device)
        model.eval()
    ch = 4 + model.fc
    plan = json.loads(NHP.PLAN.read_text())['datasets'][a.entry]
    report = dict(run=str(a.run), init_from=str(a.init_from), nearest=a.nearest, channel=ch, bins_mm=[str(b) for b in BINS])
    for split, ids in (('monitor_train', plan['monitor_train']), ('val', plan['val_ids'])):
        ids = ids[:a.limit] if a.limit else ids
        t0 = time.time()
        report[split], arrays = run_split(model, a.entry, ids, device, a.workers, ch, a.nearest)
        report[split]['seconds'] = time.time() - t0
        np.savez_compressed(a.out.with_name(a.out.stem + f'_{split}.npz'), gt=arrays[0], pred=arrays[1], w=arrays[2], patient=arrays[3])
        print(split, json.dumps(report[split]), flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
