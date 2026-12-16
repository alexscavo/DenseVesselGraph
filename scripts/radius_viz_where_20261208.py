#!/usr/bin/env python3
"""Where the radius head v0 'looks' (8 Dec 2026; page v2; data script v1: scripts/radius_viz_data_20261208.py).

Descriptive only: validation patches, trained head v0_k6_r1208 on the frozen PARSE model, source 'gt' edges. Same
patch subset and example edges as v1 (radius_viz_data_20261208.select: six strata by the patch's max GT radius, 21
evenly spaced patches per stratum in sample-id order; example edge per bin of the edge's median GT radius = the
median-error edge among >= 4 mm edges). Patches run in the evaluation's batches of 8 (same bf16 U-Net pass, same
paths, same radii as radius_eval); one voxel = 0.5 mm in PARSE.

Image space (per subset edge)
  saliency    d(mean over t of the head's log radius of this edge) / d(input CT patch), through the frozen U-Net (fp32,
              patch alone), the corridor sampling and the head, with the traced path held fixed (the path is a discrete
              choice). |grad| -> share of its total within distance bins of the traced path (3D, voxels).
  randomised  the same for two randomised heads (model-randomisation check, Adebayo et al. 2018): last layer
              re-initialised (PyTorch default init, seed 1), and both layers re-initialised (seed 2). Spearman rank
              correlation of |grad| over the 64^3 voxels, real vs randomised.
  examples    the six example edges: slab MIPs (along the first axis, over the edge's extent +-12 voxels) of the CT,
              |grad| (real / randomised), grad x input; planes perpendicular to the path at t = 0.25 / 0.5 / 0.75
              (+-16 voxels, 1-voxel spacing, the corridor's (u, w) frame) of the CT, |grad|, the centreline map and
              all U-Net feature channels; corridor gradient x input (summed over channels) at its 3D grid points.
  reproducibility  for the example edges: saliency recomputed alone (determinism) and inside the patch's batch of 8.
Feature space (per subset edge; bf16 features exactly as in the evaluation)
  attribution gradient x input of the mean log radius onto the corridor tensor, |.| per U-Net channel (and per ring of
              the cross-section), and onto the endpoint-feature block of x per channel.
  profiles    radial profile of every channel, the CT, the centreline probability and the node heat: mean over 16 rays and
              the 24 path positions, at 0..16 voxels in 0.5-voxel steps.
  ablation    corridor input channel(s) replaced by the subset's mean cross-section of that channel: each channel alone,
              and the top-k channels (by subset attribution share) cumulatively, k = 1..8; head MAE at the GT guide points
              with the radius clamped to [0.125, 32] mm, |log error|, and the length share predicted outside that range.
usage: radius_viz_where_20261208.py --output DIR --small-output DIR [--smoke]
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import radius_viz_data_20261208 as V  # noqa: E402

R, T, D = V.R, V.T, V.D
DIST_EDGES = np.array([0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32, 1e9], dtype=float)  # voxels
RADII = torch.arange(0, 16.001, 0.5)
PLANE = torch.arange(-16, 16.001, 1.0)
TOPK = 8
R_LO, R_HI = 0.125, 32.0  # mm: clamp of the ablated head's radius (see pass 2)


def spearman_t(a, b):
    ra = torch.empty_like(a); ra[a.argsort()] = torch.arange(len(a), device=a.device, dtype=a.dtype)
    rb = torch.empty_like(b); rb[b.argsort()] = torch.arange(len(b), device=b.device, dtype=b.dtype)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


def sample(vol, pts):
    """vol (C,D,H,W), pts (...,3) voxels -> (C, ...)."""
    shape = pts.shape[:-1]
    g = (pts.reshape(1, -1, 1, 1, 3) / (T.SIZE - 1) * 2 - 1).flip(-1)
    return F.grid_sample(vol[None], g, align_corners=True).view(vol.shape[0], *shape)


def radial_profiles(vol, p24, u, w):
    """(P, C, R): mean over 16 rays and the 24 positions of vol at distance RADII from the path."""
    ang = torch.arange(16, device=p24.device) * (2 * np.pi / 16)
    rad = RADII.to(p24.device)
    dirs = torch.cos(ang)[None, None, :, None] * u[:, :, None] + torch.sin(ang)[None, None, :, None] * w[:, :, None]
    pts = p24[:, :, None, None] + rad[None, None, None, :, None] * dirs[:, :, :, None]
    return sample(vol, pts).mean((2, 3)).transpose(0, 1)


def dist_to_path(path, grid):
    """min distance (voxels) of every voxel to the densified path; path (n,3)."""
    dense = T.resample(path[None], 256)[0]
    out = torch.empty(len(grid), device=grid.device)
    for i in range(0, len(grid), 65536):
        out[i:i + 65536] = torch.cdist(grid[i:i + 65536], dense).amin(1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--small-output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    a.small_output.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = 'cuda'
    torch.backends.cudnn.benchmark = False
    ids, examples, strata_sizes, _ = V.select(V.RUN / 'rows_val.npz', a.smoke)
    model, final = R.load_frozen(R.FROZEN, device)
    width = model.edge_head[0].in_features
    head = R.RadiusHead(width, 0.0).to(device)
    head.load_state_dict(torch.load(V.RUN / 'radius_head.pt', map_location=device)['head'])
    head.eval()
    heads = {'real': head}
    torch.manual_seed(1)
    rl = copy.deepcopy(head); rl.net[-1].reset_parameters(); heads['rand_last'] = rl
    torch.manual_seed(2)
    ra = copy.deepcopy(head); ra.net[0].reset_parameters(); ra.net[-1].reset_parameters(); heads['rand_all'] = ra
    for h in heads.values():
        for q in h.parameters():
            q.requires_grad_(False)
    n_params = dict(frozen_model=int(sum(q.numel() for q in model.parameters())), head=int(sum(q.numel() for q in head.parameters())),
                    feature_channels=int(model.fc), unet_norm_layers=sorted({type(m).__name__ for m in model.unet.modules() if 'Norm' in type(m).__name__}))
    print('params', n_params, flush=True)
    C = model.fc
    xlim = np.cumsum([0, 64 * 12 * 3 * 3, 4, 2 * C, 2, 1])
    assert xlim[-1] == width
    val_ids = json.loads(R.PLAN.read_text())['datasets']['PARSE-simp2-radius']['val_ids']
    wanted_ids = set(ids)
    ds = R.make_dataset('PARSE-simp2-radius', val_ids, augment=False)
    ex_keys = {(e['sample'], e['edge']): e['bin'] for e in examples}
    axis = torch.arange(T.SIZE, device=device, dtype=torch.float32)
    vgrid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).view(-1, 3)

    def batches():
        groups = [list(range(i, min(i + 8, len(val_ids)))) for i in range(0, len(val_ids), 8)]
        groups = [g for g in groups if any(val_ids[i] in wanted_ids for i in g)]
        loader = torch.utils.data.DataLoader(ds, batch_sampler=groups, num_workers=a.workers, collate_fn=R.collate)
        for g, batch in zip(groups, loader):
            yield [ds.records[i].sample_id for i in g], batch

    def patch_geometry(images, nodes, edges, geometry):
        """bf16 pass exactly as in the evaluation; per wanted patch: paths and features."""
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.forward_image(images.to(device))
            feats, heat, prob = out[:, 5:].float(), out[:, :1].float().sigmoid(), out[:, 4].float().sigmoid()
            cands = [nodes[b].to(device) * T.SIZE for b in range(len(images))]
            contacts, dist, label = T.traced_pairs(prob, cands, None)
        return feats, heat, prob, cands, contacts, dist, label

    def edges_of(b, feats, heat, prob, cands, contacts, dist, label, edges, geometry):
        metric = geometry[b]['metric'].to(device) / T.SIZE
        gt_vox, gt_edges = cands[b], edges[b].to(device)
        guides, radii = geometry[b]['guides'].to(device) * T.SIZE, geometry[b]['guide_radius_mm'].to(device)
        mapping = {i: i for i in range(len(gt_vox))}
        ref = R.positive_edges(model, feats[b], heat[b], prob[b], gt_vox, mapping, gt_vox, gt_edges, guides, radii, metric,
                               contacts[b], dist[b], label[b])
        if ref is None:
            return None
        with torch.no_grad():
            pairs = T.patch_candidates(gt_vox, metric, contacts[b])
            pairs = pairs[D.pair_labels(pairs, mapping, gt_edges).bool()]
            paths, traced = T.build_paths(gt_vox, pairs, contacts[b], dist[b], label[b])
            corridor, p24, u, w = V.corridor_replica(model, feats[b], paths)
            others = V.other_blocks(feats[b], heat[b], paths)
        assert float((V.assemble(model, corridor, others) - ref['x']).abs().max()) == 0.0
        return dict(ref=ref, paths=paths, corridor=corridor, others=others, p24=p24, u=u, w=w, vox=T.voxel_size(metric))

    rec = {k: [] for k in ('sample', 'patient', 'edge', 'gt_median_mm', 'length_mm', 'chan_abs', 'chan_ring_abs', 'endpoint_chan_abs',
                           'profiles', 'sal_dist_share', 'sal_dist_share_rand_last', 'sal_dist_share_rand_all', 'rho_rand_last',
                           'rho_rand_all', 'rho_mip_rand_last', 'rho_mip_rand_all', 'fp32_vs_bf16_mm', 'sal_total')}
    sum_c, n_c = None, 0
    ex_out = {}
    o = torch.linspace(-model.radius, model.radius, T.S, device=device)
    dcell = (o[:, None] ** 2 + o[None] ** 2).sqrt()
    rings = torch.unique(torch.round(dcell * 1000) / 1000)
    ring_idx = torch.bucketize(dcell, rings - 1e-3, right=True) - 1  # (S,S) -> ring id
    checks = dict(repeat_alone_max_rel=0.0, in_batch_rho_min=1.0, in_batch_max_rel=0.0)
    for sids, (images, nodes, edges, geometry) in batches():
        feats, heat, prob, cands, contacts, dist, label = patch_geometry(images, nodes, edges, geometry)
        for b, sid in enumerate(sids):
            if sid not in wanted_ids:
                continue
            e = edges_of(b, feats, heat, prob, cands, contacts, dist, label, edges, geometry)
            if e is None:
                continue
            ref, paths, P = e['ref'], e['paths'], len(e['paths'])
            # ---- feature space (bf16 features, as evaluated)
            Cc = e['corridor'].detach().clone().requires_grad_(True)
            xo = {k: v.detach().clone().requires_grad_(k == 'endpoint_features') for k, v in e['others'].items()}
            x = torch.cat([model.corridor(Cc).flatten(1)] + [xo[k] for k in V.BLOCKS[1:]], -1)
            lr = head(x)
            gC, gE = torch.autograd.grad(lr.mean(1).sum(), (Cc, xo['endpoint_features']))
            gxi = (gC * Cc.detach()).abs()  # (P,C,L,S,S)
            chan_abs = gxi.sum((2, 3, 4))
            per_cell = gxi.sum(2)  # (P,C,S,S)
            chan_ring = torch.zeros(P, C, len(rings), device=device)
            chan_ring.index_add_(2, ring_idx.flatten(), per_cell.flatten(2))
            ge = (gE * xo['endpoint_features'].detach()).abs().view(P, 2, C).sum(1)
            vol = torch.cat([feats[b], images[b].to(device).float(), prob[b][None], heat[b]], 0)
            with torch.no_grad():
                prof = radial_profiles(vol, e['p24'], e['u'], e['w'])  # (P, C+3, R)
            cs = e['corridor'].double().sum((0, 2))
            sum_c = cs if sum_c is None else sum_c + cs
            n_c += P * T.L
            # head outputs as evaluated
            with torch.no_grad():
                pred, gt, length = V.guide_error(head(ref['x']), dict(curve=ref['curve'], ref=ref['ref'], m=ref['m'], vox=e['vox'], rad_vox=ref['rad_vox']))
            # ---- image space (fp32, patch alone, path fixed)
            img = images[b:b + 1].to(device).float().requires_grad_(True)
            out32 = model.forward_image(img)
            x32 = model.path_features(out32[0, 5:], out32[0, :1].sigmoid(), paths)
            lrs = {k: h(x32).mean(1) for k, h in heads.items()}
            with torch.no_grad():
                r32 = head(x32).mean(1).exp() * e['vox']
                rbf = head(ref['x']).mean(1).exp() * e['vox']
            dists = [dist_to_path(paths[k], vgrid) for k in range(P)]
            share = {k: [] for k in heads}
            rho_l, rho_a, rho_ml, rho_ma, tot = [], [], [], [], []
            de = torch.tensor(DIST_EDGES, device=device, dtype=torch.float32)
            for k in range(P):
                sal = {}
                for name in heads:
                    g, = torch.autograd.grad(lrs[name][k], img, retain_graph=True)
                    sal[name] = g[0, 0]
                for name in heads:
                    s_ = sal[name].abs().flatten()
                    bi = torch.bucketize(dists[k], de[1:-1], right=True)
                    share[name].append((torch.zeros(len(DIST_EDGES) - 1, device=device).index_add_(0, bi, s_) / s_.sum().clamp_min(1e-30)).cpu().numpy())
                tot.append(float(sal['real'].abs().sum()))
                rho_l.append(spearman_t(sal['real'].abs().flatten(), sal['rand_last'].abs().flatten()))
                rho_a.append(spearman_t(sal['real'].abs().flatten(), sal['rand_all'].abs().flatten()))
                rho_ml.append(spearman_t(sal['real'].abs().amax(0).flatten(), sal['rand_last'].abs().amax(0).flatten()))
                rho_ma.append(spearman_t(sal['real'].abs().amax(0).flatten(), sal['rand_all'].abs().amax(0).flatten()))
                key = (sid, int(ref['ids'][k]))
                if key in ex_keys:
                    ex_out[ex_keys[key]] = example_dump(model, head, sid, key[1], k, e, ref, sal, img, feats[b], prob[b], images[b].to(device).float(),
                                                       gC[k] * Cc.detach()[k], pred[k], length[k], images, b, checks, device)
            rec['sample'] += [sid] * P
            rec['patient'] += [sid.split('_')[1]] * P
            rec['edge'] += [int(i) for i in ref['ids']]
            rec['gt_median_mm'].append(gt.median(1).values.cpu().numpy())
            rec['length_mm'].append(length.cpu().numpy())
            rec['chan_abs'].append(chan_abs.detach().cpu().numpy())
            rec['chan_ring_abs'].append(chan_ring.detach().cpu().numpy())
            rec['endpoint_chan_abs'].append(ge.cpu().numpy())
            rec['profiles'].append(prof.cpu().numpy().astype(np.float32))
            rec['sal_dist_share'].append(np.stack(share['real']))
            rec['sal_dist_share_rand_last'].append(np.stack(share['rand_last']))
            rec['sal_dist_share_rand_all'].append(np.stack(share['rand_all']))
            rec['rho_rand_last'].append(np.array(rho_l)); rec['rho_rand_all'].append(np.array(rho_a))
            rec['rho_mip_rand_last'].append(np.array(rho_ml)); rec['rho_mip_rand_all'].append(np.array(rho_ma))
            rec['fp32_vs_bf16_mm'].append((r32 - rbf).cpu().numpy())
            rec['sal_total'].append(np.array(tot))
            del out32, x32, lrs
    t1 = time.time()
    n = sum(len(v) for v in rec['rho_rand_last'])
    print(f'pass 1 {t1 - t0:.0f}s {n} edges; checks {checks}', flush=True)
    cat = {k: (np.concatenate(v) if k not in ('sample', 'patient', 'edge') else np.array(v)) for k, v in rec.items()}
    share = cat['chan_abs'] / cat['chan_abs'].sum(1, keepdims=True)
    order = np.argsort(-share.mean(0))
    mean_c = (sum_c / n_c).float()  # (C,S,S)

    # ---- pass 2: channel ablations
    variants = [f'chan_{c}' for c in range(C)] + [f'top_{k}' for k in range(1, TOPK + 1)] + ['keep_top_6', 'full']
    abl = {v: [] for v in variants}
    for sids, (images, nodes, edges, geometry) in batches():
        feats, heat, prob, cands, contacts, dist, label = patch_geometry(images, nodes, edges, geometry)
        for b, sid in enumerate(sids):
            if sid not in wanted_ids:
                continue
            e = edges_of(b, feats, heat, prob, cands, contacts, dist, label, edges, geometry)
            if e is None:
                continue
            ref = e['ref']
            with torch.no_grad():
                for v in variants:
                    if v == 'full':
                        chans = []
                    elif v.startswith('chan_'):
                        chans = [int(v[5:])]
                    elif v.startswith('top_'):
                        chans = [int(c) for c in order[:int(v[4:])]]
                    else:
                        chans = [int(c) for c in order[6:]]
                    c_ = e['corridor'].clone()
                    for c in chans:
                        c_[:, c] = mean_c[c][None, None]
                    xv = ref['x'].clone()
                    xv[:, :xlim[1]] = model.corridor(c_).flatten(1)
                    pr, gt, length = V.guide_error(head(xv), dict(curve=ref['curve'], ref=ref['ref'], m=ref['m'], vox=e['vox'], rad_vox=ref['rad_vox']))
                    # radius clamped to [0.125 mm, 32 mm] (0.25 voxel .. the 64-voxel patch): a replaced channel can push the
                    # MLP far outside its training range (log r in the tens) and one such edge would dominate the mean.
                    out = ((pr > R_HI) | (pr < R_LO)).float()
                    err = (pr.clamp(R_LO, R_HI) - gt).abs()
                    lerr = (pr.clamp_min(1e-6).log() - gt.clamp_min(1e-6).log()).abs()
                    wpt = (length / T.SAMPLES)[:, None].expand_as(err)
                    bi = torch.bucketize(gt, torch.tensor(V.BINS[1:-1], device=device, dtype=gt.dtype), right=True)
                    abl[v].append(torch.stack([torch.stack([((err * wpt) * (bi == j)).sum(1), (wpt * (bi == j)).sum(1),
                                                            ((lerr * wpt) * (bi == j)).sum(1), ((out * wpt) * (bi == j)).sum(1)], -1)
                                               for j in range(len(V.BINS) - 1)], 1).cpu().numpy())
    t2 = time.time()
    print(f'pass 2 {t2 - t1:.0f}s', flush=True)
    for v in variants:
        cat['abl_' + v] = np.concatenate(abl[v])
    np.savez_compressed(a.output / ('radius_where_edges_smoke.npz' if a.smoke else 'radius_where_edges.npz'), **cat)
    meta = dict(definition=__doc__, ids=ids, examples=examples, strata_sizes=strata_sizes, n_params=n_params, channel_order=order.tolist(),
                dist_edges_vox=DIST_EDGES.tolist(), radii_vox=RADII.tolist(), plane_vox=PLANE.tolist(), rings_vox=rings.tolist(),
                variants=variants, checks=checks, seconds=dict(pass1=t1 - t0, pass2=t2 - t1), examples_out={str(k): v for k, v in ex_out.items()},
                profile_rows=[f'ch{c}' for c in range(C)] + ['ct', 'prob', 'heat'], smoke=a.smoke)
    (a.small_output / ('radius_where_meta_smoke.json' if a.smoke else 'radius_where_meta.json')).write_text(json.dumps(meta) + '\n')
    print(json.dumps(dict(checks=checks, n_params=n_params, edges=n, order=order[:10].tolist(), seconds=meta['seconds'],
                          rho_last=float(np.median(cat['rho_rand_last'])), rho_all=float(np.median(cat['rho_rand_all'])),
                          fp32_vs_bf16=float(np.abs(cat['fp32_vs_bf16_mm']).max()))), flush=True)


def example_dump(model, head, sid, edge, k, e, ref, sal, img, feats_b, prob_b, ct, gxi_corr, pred_k, length_k, images, b, checks, device):
    paths = e['paths']
    path = paths[k]
    curve = ref['curve'][k]
    d_lo = int(max(0, np.floor(float(torch.minimum(path[:, 0].min(), curve[:, 0].min())) - 12)))
    d_hi = int(min(T.SIZE - 1, np.ceil(float(torch.maximum(path[:, 0].max(), curve[:, 0].max())) + 12)))
    sl = slice(d_lo, d_hi + 1)
    gx = sal['real'] * ct[0]
    p24, u, w = e['p24'][k], e['u'][k], e['w'][k]
    planes = {}
    pl = PLANE.to(device)
    for tq in (0.25, 0.5, 0.75):
        li = int(round(tq * (T.L - 1)))
        pts = p24[li][None, None] + pl[:, None, None] * u[li][None, None] + pl[None, :, None] * w[li][None, None]  # (33,33,3)
        vols = torch.stack([ct[0], sal['real'].abs(), sal['rand_last'].abs(), sal['rand_all'].abs(), prob_b, gx], 0)
        vals = sample(vols, pts)
        d = dict(ct=vals[0], sal=vals[1], sal_rand_last=vals[2], sal_rand_all=vals[3], prob=vals[4], gxi=vals[5])
        if tq == 0.5:
            d['channels'] = sample(feats_b, pts)
        planes[str(tq)] = {kk: np.round(vv.detach().cpu().numpy(), 5).tolist() for kk, vv in d.items()}
        planes[str(tq)]['position'] = li
    # corridor grid points (24,11,11,3) and their gradient x input summed over channels
    o = torch.linspace(-model.radius, model.radius, T.S, device=device)
    gpts = p24[:, None, None] + o[None, :, None, None] * u[:, None, None] + o[None, None, :, None] * w[:, None, None]
    # reproducibility: alone again, and inside the full batch of 8
    with torch.enable_grad():
        img2 = images[b:b + 1].to(device).float().requires_grad_(True)
        out2 = model.forward_image(img2)
        g2, = torch.autograd.grad(head(model.path_features(out2[0, 5:], out2[0, :1].sigmoid(), paths[k:k + 1])).mean(), img2)
        allimg = images.to(device).float().requires_grad_(True)
        out3 = model.forward_image(allimg)
        g3, = torch.autograd.grad(head(model.path_features(out3[b, 5:], out3[b, :1].sigmoid(), paths[k:k + 1])).mean(), allimg)
    s0 = sal['real']
    rel = lambda g: float((g - s0).abs().max() / s0.abs().max().clamp_min(1e-30))
    checks['repeat_alone_max_rel'] = max(checks['repeat_alone_max_rel'], rel(g2[0, 0]))
    checks['in_batch_max_rel'] = max(checks['in_batch_max_rel'], rel(g3[b, 0]))
    checks['in_batch_rho_min'] = min(checks['in_batch_rho_min'], spearman_t(s0.abs().flatten(), g3[b, 0].abs().flatten()))
    r_curve = (head(ref['x'][k:k + 1]).exp()[0] * e['vox'])
    f = lambda t_: np.round(t_.detach().cpu().numpy(), 4).tolist()
    return dict(sample=sid, edge=edge, vox=e['vox'], slab=[d_lo, d_hi], length_mm=float(length_k),
                ct_mip=f(ct[0, sl].amax(0)), sal_mip=f(sal['real'][sl].abs().amax(0)), sal_mip_rand_last=f(sal['rand_last'][sl].abs().amax(0)),
                sal_mip_rand_all=f(sal['rand_all'][sl].abs().amax(0)), gxi_sum=f(gx[sl].sum(0)),
                planes=planes, grid_pts=f(gpts.reshape(-1, 3)), grid_gxi=f(gxi_corr.sum(0).reshape(-1)),
                path=f(path), curve=f(curve), r_mm=f(r_curve), guide=f(ref['ref'][k]), guide_r_mm=f(ref['rad_vox'][k] * e['vox']),
                head_at_guides_mm=f(pred_k))


if __name__ == '__main__':
    main()
