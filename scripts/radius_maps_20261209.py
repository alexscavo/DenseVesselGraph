#!/usr/bin/env python3
"""Radius maps + random-head accuracy (9 Dec 2026; user: "Can I see a predicted radius map/sdf map? ... isn't [the joint
radius head] as good as the random one?").

Part A, accuracy (all validation patches, GT-node edges = source 'gt' and accepted model edges, as radius_head_20261208
scores): the joint head (traced_unet_wide_long_radius_r1208) and the two randomised controls of the viz page
(scripts/radius_viz_where_20261208.py): 'rand_last' = last layer re-initialised (PyTorch default, seed 1), 'rand_all' =
both layers (seed 2). Same features, same edges; plus the constant (training median) baseline from summarise().
Part B, maps: three validation patches (largest GT radius >= 5 mm / 2-3 mm / < 1.5 mm with the most guide length):
CT, segmentation, SDF target, the SDF channel of v1 (traced_unet_wide_long_fc33_sdf_r1208) and of v1b stage 1
(spline6_unet_wide_long_fc33_sdfb_r1209 loaded into the 33-channel template), and per GT centreline point the radius from
GT, the joint head, rand_last and the v1b SDF readout (nearest voxel). Saved to npz; plotted by radius_maps_plot_20261209.py.
usage: radius_maps_20261209.py --out DIR
"""
import argparse
import copy
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_heatmap_probe_20261030 as NHP  # noqa: E402
import radius_head_20261208 as RH  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402

O = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030/PARSE-simp2-radius')
JOINT = O / 'traced_unet_wide_long_radius_r1208'
V1 = O / 'traced_unet_wide_long_fc33_sdf_r1208'
TEMPLATE = O / 'traced_unet_wide_long_fc33_ctl_r1208'
V1B_S1 = O / 'spline6_unet_wide_long_fc33_sdfb_r1209' / 'model.pt'


class Head(nn.Module):
    def __init__(self, rh, basis):
        super().__init__()
        self.rh, self.basis = rh, basis

    def forward(self, x):
        return self.rh(x) @ self.basis.T


@torch.no_grad()
def part_a(device, ids, out):
    model, _ = RH.load_frozen(JOINT, device)
    rl = copy.deepcopy(model.radius_head); torch.manual_seed(1); rl[-1].reset_parameters()
    ra = copy.deepcopy(model.radius_head); torch.manual_seed(2); ra[0].reset_parameters(); ra[-1].reset_parameters()
    heads = dict(joint=Head(model.radius_head, model.radius_basis), rand_last=Head(rl, model.radius_basis),
                 rand_all=Head(ra, model.radius_basis))
    ds = NHP.make_dataset('PARSE-simp2-radius', ids, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=10, collate_fn=NHP.collate)
    rows = {k: [] for k in heads}
    pts = {}  # sample -> list of (ref voxel coords (64,3), gt mm (64,), {head: mm (64,)})
    gt_len, offset, patch_info = {}, 0, []
    for images, nodes, edges, geometry in loader:
        src = RH.forward_sources(model, images, nodes, edges, geometry, device, 0.2, jitter=False)
        for b in range(len(images)):
            sid = ds.records[offset + b].sample_id
            patient = sid.split('_')[1]
            g = geometry[b]['guides'] * T.SIZE @ (geometry[b]['metric'] / T.SIZE).T
            seg_len = float((g[:, 1:] - g[:, :-1]).norm(dim=-1).sum()) if len(g) else 0.0
            gt_len[patient] = gt_len.get(patient, 0.0) + seg_len
            rmax = float(geometry[b]['guide_radius_mm'].max()) if len(g) else 0.0
            patch_info.append((offset + b, sid, rmax, seg_len))
            for kind, per in src.items():
                e = per[b]
                if e is None:
                    continue
                _, g2c = RH.nearest(e['curve'], e['ref'], e['m'])
                vox = T.voxel_size(geometry[b]['metric'].to(device) / T.SIZE)
                ref_mm = T.to_mm(e['ref'], e['m'])
                length = (ref_mm[:, 1:] - ref_mm[:, :-1]).norm(dim=-1).sum(-1).cpu().numpy()
                gt = (e['rad_vox'] * vox).cpu().numpy()
                preds = {}
                for name, h in heads.items():
                    lr = h(e['x'])
                    pred = (lr.gather(1, g2c).exp() * vox).cpu().numpy()
                    mean = (lr.mean(1, keepdim=True).exp() * vox).expand(-1, T.SAMPLES).cpu().numpy()
                    preds[name] = pred
                    for k in range(len(e['ids'])):
                        rows[name].append(dict(sample=sid, patient=patient, source=kind, edge=e['ids'][k], length_mm=float(length[k]),
                                               gt=gt[k], head=pred[k], head_mean=mean[k], score=float(e['score'][k]),
                                               traced=bool(e['traced'][k])))
                if kind == 'gt':
                    pts[sid] = (e['ref'].cpu().numpy(), gt, preds)
        offset += len(images)
    stats = json.loads(RH.CACHE_JSON.read_text())['radius_mm_train']
    report = {name: RH.summarise(r, gt_len, stats['p50'], 0.7) for name, r in rows.items()}
    sub = np.random.default_rng(0)
    scatter = {}
    for name, r in rows.items():
        rs = [x for x in r if x['source'] == 'gt']
        G = np.concatenate([x['gt'] for x in rs]); P = np.concatenate([x['head'] for x in rs])
        W = np.concatenate([np.full(64, x['length_mm'] / 64) for x in rs])
        i = sub.choice(len(G), min(30000, len(G)), replace=False, p=W / W.sum())  # length-weighted sample of points
        scatter[name] = (G[i], P[i])
    return report, scatter, pts, patch_info, model


@torch.no_grad()
def sdf_of(model, img, device):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        out = model.forward_image(img[None].to(device))
    return out[0, 4 + model.fc].float().cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    NHP.SDF_TARGET = True
    plan = json.loads(NHP.PLAN.read_text())['datasets']['PARSE-simp2-radius']
    ids = plan['val_ids'][:a.limit] if a.limit else plan['val_ids']
    report, scatter, pts, info, _ = part_a(device, ids, a.out)
    keep = {k: {s: v for s, v in rep.items() if s in ('gt', 'pred_accepted')} for k, rep in report.items()}
    (a.out / 'random_heads.json').write_text(json.dumps(keep, indent=1))
    for k, rep in keep.items():
        print(k, 'gt MAE %.3f rel %.3f | const %.3f' % (rep['gt']['head']['mae_mm'], rep['gt']['head']['rel'], rep['gt']['constant']['mae_mm']), flush=True)
    np.savez_compressed(a.out / 'scatter.npz', **{f'{k}_{j}': v[j] for k, v in scatter.items() for j in (0, 1)})

    # part B: choose three patches with GT points
    info = [x for x in info if x[1] in pts]
    def best(cond):
        c = [x for x in info if cond(x[2])]
        return max(c, key=lambda x: x[3]) if c else None
    chosen = [best(lambda r: r >= 5), best(lambda r: 2 <= r < 3), best(lambda r: r < 1.5)]
    chosen = [c for c in chosen if c is not None]
    v1, _ = RH.load_frozen(V1, device)
    v1b, _ = RH.load_frozen(TEMPLATE, device)
    ws = T.warm_start(v1b, V1B_S1, device); v1b.eval()
    print('v1b stage-1 tensors loaded', ws['loaded'], flush=True)
    ds = NHP.make_dataset('PARSE-simp2-radius', ids, augment=False)
    for name, c in zip(('thick', 'medium', 'thin'), chosen):
        idx, sid, rmax, _ = c
        b = ds[idx]
        img, seg, geo = b[0][0], b[1][0][0].numpy(), b[4][0]
        vox = T.voxel_size(geo['metric'] / T.SIZE)
        ref, gt, preds = pts[sid]
        sd_v1b = sdf_of(v1b, img, device)
        i = np.clip(np.round(ref.reshape(-1, 3)).astype(int), 0, T.SIZE - 1)
        read_v1b = np.clip(-8 * sd_v1b[i[:, 0], i[:, 1], i[:, 2]] * vox, 0, None).reshape(gt.shape)
        np.savez_compressed(a.out / f'patch_{name}.npz', sid=sid, vox=vox, ct=img[0].numpy(), seg=seg,
                            sdf_target=geo['sdf'].numpy(), sdf_v1=sdf_of(v1, img, device), sdf_v1b=sd_v1b,
                            ref=ref, gt=gt, joint=preds['joint'], rand_last=preds['rand_last'], v1b_read=read_v1b)
        print('patch', name, sid, 'max GT radius %.2f mm' % rmax, flush=True)


if __name__ == '__main__':
    main()
