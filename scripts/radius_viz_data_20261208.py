#!/usr/bin/env python3
"""Data for the radius-head v0 visualisation page (8 Dec 2026; head: scripts/radius_head_20261208.py).

Descriptive only: validation patches, the trained head v0_k6_r1208 on the frozen PARSE model, source 'gt' (candidate
pairs between the exact GT nodes, the positive ones), no choice of anything is made here.

Patch subset (rule, fixed before looking at any result of this script): from rows_val.npz of the head's evaluation,
per validation patch the max GT guide radius over its 'gt' edges; six strata by that max (mm: <1, 1-2, 2-3, 3-5, 5-8,
>=8); in each stratum the patches sorted by sample id and N_PER evenly spaced ones taken (all if fewer). Example edges
(small multiples): per bin of the edge's median GT radius (same six bins), among 'gt' edges >= 4 mm long, the edge at
the (lower) median of the per-edge head MAE (mean over its 64 GT guide points); their patches are added to the subset.

Dumps, per selected 'gt' edge:
  attribution  gradient x input of the head's mean log radius (mean over the 64 samples) onto the corridor tensor (the
               U-Net feature channels sampled on the 24 x 11 x 11 tube, +-12 voxels, before model.corridor), reduced to
               the 11 x 11 cross-section (|.| and signed, summed over channels and the 24 positions), the 24-position
               profile, and the 32 channels; the same of each of the 6 controls onto the 24 positions (|.|).
               The corridor tensor is recomputed with a replica of path_features' sampling; check: replica x == model x.
  ablation     the head's length-weighted MAE (mm, at the GT guide points as in the evaluation) when a block of x is
               replaced by its mean over the subset's edges, and when the corridor input outside / inside a disc of
               radius rho around the path is replaced by the subset's mean cross-section (per channel and cell).
  widths       ray-cast radius (16 rays, 0.25-voxel steps, median over rays, median over the 24 positions) of the
               centreline probability (first drop below 0.5) and of the image (first drop below half way between the
               centre value and the median of the outer ring): what simple width readouts of the inputs give.
usage: radius_viz_data_20261208.py --output DIR [--smoke]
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
import radius_head_20261208 as R  # noqa: E402

T, D = R.T, R.D
RUN = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208/v0_k6_r1208')
BINS = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf])
N_PER = 21
RHOS = (0.0, 2.4, 4.8, 7.2, 9.6, 12.0)  # voxels: disc radii on the 2.4-voxel corridor grid
BLOCKS = ('corridor', 'chord', 'endpoint_features', 'endpoint_heat', 'arc')


def select(rows_path, smoke):
    z = np.load(rows_path)
    gt = z['source'] == 'gt'
    samples, edges, length, G, H = z['sample'][gt], z['edge'][gt], z['length_mm'][gt], z['gt'][gt], z['head'][gt]
    per = {}
    for s, g in zip(samples, G):
        per[s] = max(per.get(s, 0.0), float(g.max()))
    strata = {}
    for s, m in sorted(per.items()):
        strata.setdefault(int(np.digitize(m, BINS[1:-1])), []).append(s)
    chosen = []
    for k in sorted(strata):
        lst = strata[k]
        n = min(2 if smoke else N_PER, len(lst))
        chosen += [lst[i] for i in np.linspace(0, len(lst) - 1, n).round().astype(int)]
    med = np.median(G, 1)
    err = np.abs(H - G).mean(1)
    examples = []
    for k in range(len(BINS) - 1):
        idx = np.where((np.digitize(med, BINS[1:-1]) == k) & (length >= 4.0))[0]
        if not len(idx):
            continue
        order = idx[np.argsort(err[idx], kind='stable')]
        j = order[(len(order) - 1) // 2]
        examples.append(dict(bin=k, sample=str(samples[j]), edge=int(edges[j]), length_mm=float(length[j]),
                             median_gt_mm=float(med[j]), head_mae_mm=float(err[j]), candidates=int(len(idx))))
    ex_samples = [e['sample'] for e in examples]
    if smoke:
        ex_samples = ex_samples[:2]
    ids = list(dict.fromkeys(chosen + ex_samples))
    strata_sizes = {int(k): len(v) for k, v in strata.items()}
    return ids, examples, strata_sizes, per


def corridor_replica(model, volume, paths):
    p24 = T.resample(paths, T.L)
    t, u, w = T.frames(p24)
    o = torch.linspace(-model.radius, model.radius, T.S, device=paths.device)
    grid_pts = (p24[:, :, None, None] + o[None, None, :, None, None] * u[:, :, None, None] + o[None, None, None, :, None] * w[:, :, None, None])
    grid = (grid_pts / (T.SIZE - 1) * 2 - 1).flip(-1)
    c = F.grid_sample(volume[None], grid[None].reshape(1, -1, T.S, T.S, 3), align_corners=True)
    return c.view(volume.shape[0], len(paths), T.L, T.S, T.S).transpose(0, 1), p24, u, w


def other_blocks(volume, heat, paths):
    a, b = paths[:, 0], paths[:, -1]
    g = (torch.stack([a, b], 1) / (T.SIZE - 1) * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
    point = F.grid_sample(torch.cat([volume, heat], 0)[None], g, align_corners=True).view(volume.shape[0] + 1, len(paths), 2)
    d = b - a
    arc = (paths[:, 1:] - paths[:, :-1]).norm(dim=-1).sum(-1, keepdim=True)
    return dict(chord=torch.cat([d.norm(dim=-1, keepdim=True) / T.SIZE, d / T.SIZE], -1),
                endpoint_features=point[:-1].permute(1, 2, 0).reshape(len(paths), -1), endpoint_heat=point[-1], arc=arc / T.SIZE)


def assemble(model, corridor, others):
    return torch.cat([model.corridor(corridor).flatten(1)] + [others[k] for k in BLOCKS[1:]], -1)


def ray_radius(field, p24, u, w, threshold_fn):
    """Median over 16 rays (and then over the 24 positions) of the first distance (voxels) where field drops below the
    threshold; 12 voxels if it never does. field: (D,H,W)."""
    ang = torch.arange(16, device=p24.device) * (2 * np.pi / 16)
    rad = torch.arange(0, 12.001, 0.25, device=p24.device)
    dirs = torch.cos(ang)[None, None, :, None] * u[:, :, None] + torch.sin(ang)[None, None, :, None] * w[:, :, None]
    pts = p24[:, :, None, None] + rad[None, None, None, :, None] * dirs[:, :, :, None]  # (P, L, 16, R, 3)
    grid = (pts / (T.SIZE - 1) * 2 - 1).flip(-1)
    P, L = p24.shape[:2]
    v = F.grid_sample(field[None, None], grid.reshape(1, -1, 16, len(rad), 3), align_corners=True).view(P, L, 16, len(rad))
    thr = threshold_fn(v)  # (P, L, 1, 1)
    below = v < thr
    below[..., -1] = True
    first = below.float().argmax(-1)
    r = rad[first]  # (P, L, 16)
    return r.median(-1).values.median(-1).values  # (P,)


def image_threshold(v):
    centre = v[..., :1].mean(2, keepdim=True)
    outer = v[..., -1].flatten(2).median(-1).values[..., None, None]
    return outer + 0.5 * (centre - outer)


def patch_edges(model, head, images, nodes, edges, geometry, device, wanted):
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model.forward_image(images.to(device))
        feats, heat, prob = out[:, 5:].float(), out[:, :1].float().sigmoid(), out[:, 4].float().sigmoid()
        cands = [nodes[b].to(device) * T.SIZE for b in range(len(images))]
        contacts, dist, label = T.traced_pairs(prob, cands, None)
    res = []
    for b in range(len(images)):
        if not wanted[b]:
            res.append(None)
            continue
        metric = geometry[b]['metric'].to(device) / T.SIZE
        gt_vox, gt_edges = cands[b], edges[b].to(device)
        guides, radii = geometry[b]['guides'].to(device) * T.SIZE, geometry[b]['guide_radius_mm'].to(device)
        mapping = {i: i for i in range(len(gt_vox))}
        ref = R.positive_edges(model, feats[b], heat[b], prob[b], gt_vox, mapping, gt_vox, gt_edges, guides, radii, metric,
                               contacts[b], dist[b], label[b])
        if ref is None:
            res.append(None)
            continue
        with torch.no_grad():
            pairs = T.patch_candidates(gt_vox, metric, contacts[b])
            pairs = pairs[D.pair_labels(pairs, mapping, gt_edges).bool()]
            paths, traced = T.build_paths(gt_vox, pairs, contacts[b], dist[b], label[b])
            x_model = model.path_features(feats[b], heat[b], paths, prob[b])
            corridor, p24, u, w = corridor_replica(model, feats[b], paths)
            others = other_blocks(feats[b], heat[b], paths)
            x_rep = assemble(model, corridor, others)
            vox = T.voxel_size(metric)
            w_prob = ray_radius(prob[b], p24, u, w, lambda v: 0.5) * vox
            w_img = ray_radius(images[b, 0].to(device).float(), p24, u, w, image_threshold) * vox
        res.append(dict(x=x_model, x_rep=x_rep, x_ref=ref['x'], corridor=corridor, others=others, paths=paths, curve=ref['curve'],
                        ref=ref['ref'], rad_vox=ref['rad_vox'], m=ref['m'], ids=ref['ids'], traced=ref['traced'], vox=vox,
                        w_prob=w_prob, w_img=w_img, image=images[b, 0]))
    return res


def guide_error(lr, e):
    """per-edge (sum of length-weighted |err| mm, weight) and per-point arrays, as in the evaluation."""
    _, g2c = R.nearest(e['curve'], e['ref'], e['m'])
    pred = lr.gather(1, g2c).exp() * e['vox']
    gt = e['rad_vox'] * e['vox']
    ref_mm = T.to_mm(e['ref'], e['m'])
    length = (ref_mm[:, 1:] - ref_mm[:, :-1]).norm(dim=-1).sum(-1)
    return pred, gt, length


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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0)
    ids, examples, strata_sizes, max_r = select(RUN / 'rows_val.npz', a.smoke)
    print(f'{len(ids)} patches; strata {strata_sizes}; examples {examples}', flush=True)
    model, final = R.load_frozen(R.FROZEN, device)
    width = model.edge_head[0].in_features
    head = R.RadiusHead(width, 0.0).to(device)
    head.load_state_dict(torch.load(RUN / 'radius_head.pt', map_location=device)['head'])
    head.eval()
    for q in head.parameters():
        q.requires_grad_(False)
    # Iterate over the full validation list in the evaluation's batches of 8 (same order, same batch composition) so that the
    # bf16 U-Net pass sees the same batches as radius_head_20261208.evaluate; only the selected patches are processed.
    val_ids = json.loads(R.PLAN.read_text())['datasets']['PARSE-simp2-radius']['val_ids']
    wanted_ids = set(ids)
    ds = R.make_dataset('PARSE-simp2-radius', val_ids, augment=False)
    rows_val = np.load(RUN / 'rows_val.npz')
    rv = {(s, int(e)): h for s, e, h, src in zip(rows_val['sample'], rows_val['edge'], rows_val['head'], rows_val['source']) if src == 'gt'}
    ex_keys = {(e['sample'], e['edge']): e['bin'] for e in examples}
    draw_samples = {examples[k]['sample'] for k in range(len(examples)) if examples[k]['bin'] in (3, 5)} if examples else set()

    def batches():
        groups = [list(range(i, min(i + 8, len(val_ids)))) for i in range(0, len(val_ids), 8)]
        groups = [g for g in groups if any(val_ids[i] in wanted_ids for i in g)]
        loader = torch.utils.data.DataLoader(ds, batch_sampler=groups, num_workers=a.workers, collate_fn=R.collate)
        for g, (images, nodes, edges, geometry) in zip(groups, loader):
            sids = [ds.records[i].sample_id for i in g]
            yield sids, images, nodes, edges, geometry

    # ---- pass 1: attribution, per-edge outputs, means for the ablations
    rec = {k: [] for k in ('sample', 'patient', 'edge', 'length_mm', 'vox_mm', 'gt_median_mm', 'head_mean_mm', 'w_prob_mm', 'w_img_mm',
                           'xs_abs', 'xs_signed', 'along_abs', 'along_signed', 'chan_signed', 'ctrl_along_abs', 'controls',
                           'gxi_x_block', 'gxi_corridor_total', 'traced')}
    checks = dict(max_abs_x_replica_vs_model=0.0, max_abs_x_model_vs_positive_edges=0.0, max_abs_head_vs_rows_val=0.0, edges_checked_vs_rows=0,
                  missing_rows=0)
    sum_x, sum_c, n_x, n_c = None, None, 0, 0
    examples_out, patches_out = {}, {}
    xlim = np.cumsum([0, 64 * 12 * 3 * 3, 4, 2 * model.fc, 2, 1])
    assert xlim[-1] == width, (xlim, width)
    for sids, images, nodes, edges, geometry in batches():
        per = patch_edges(model, head, images, nodes, edges, geometry, device, [sid in wanted_ids for sid in sids])
        for b, e in enumerate(per):
            if e is None:
                continue
            sid = sids[b]
            checks['max_abs_x_replica_vs_model'] = max(checks['max_abs_x_replica_vs_model'], float((e['x_rep'] - e['x']).abs().max()))
            checks['max_abs_x_model_vs_positive_edges'] = max(checks['max_abs_x_model_vs_positive_edges'], float((e['x_ref'] - e['x']).abs().max()))
            C = e['corridor'].detach().clone().requires_grad_(True)
            x = assemble(model, C, e['others'])
            ctrl = head.net(x)
            lr = ctrl @ head.basis.T
            gC, = torch.autograd.grad(lr.mean(1).sum(), C, retain_graph=True)
            gxi = gC * C.detach()
            xg = x.detach().clone().requires_grad_(True)
            gx, = torch.autograd.grad((head(xg)).mean(1).sum(), xg)
            gxix = (gx * xg).detach()
            blocks = torch.stack([gxix[:, xlim[i]:xlim[i + 1]].sum(1) for i in range(len(BLOCKS))], 1)
            ctrl_along = []
            for k in range(R.K_R):
                gk, = torch.autograd.grad(ctrl[:, k].sum(), C, retain_graph=k < R.K_R - 1)
                ctrl_along.append((gk * C.detach()).abs().sum((1, 3, 4)))
            pred, gt, length = guide_error(lr.detach(), e)
            n = len(e['ids'])
            for k in range(n):
                key = (sid, int(e['ids'][k]))
                if key in rv:
                    dk = float(np.abs(pred[k].cpu().numpy() - rv[key]).max())
                    checks['max_abs_head_vs_rows_val'] = max(checks['max_abs_head_vs_rows_val'], dk)
                    checks.setdefault('edges_head_diff_over_1e-3mm', 0)
                    checks['edges_head_diff_over_1e-3mm'] += int(dk > 1e-3)
                    checks['edges_checked_vs_rows'] += 1
                else:
                    checks['missing_rows'] += 1
            rec['sample'] += [sid] * n
            rec['patient'] += [sid.split('_')[1]] * n
            rec['edge'] += [int(i) for i in e['ids']]
            rec['length_mm'].append(length.cpu().numpy())
            rec['vox_mm'] += [e['vox']] * n
            rec['gt_median_mm'].append(gt.median(1).values.cpu().numpy())
            rec['head_mean_mm'].append((lr.detach().mean(1).exp() * e['vox']).cpu().numpy())
            rec['w_prob_mm'].append(e['w_prob'].cpu().numpy())
            rec['w_img_mm'].append(e['w_img'].cpu().numpy())
            rec['xs_abs'].append(gxi.abs().sum((1, 2)).cpu().numpy())
            rec['xs_signed'].append(gxi.sum((1, 2)).cpu().numpy())
            rec['along_abs'].append(gxi.abs().sum((1, 3, 4)).cpu().numpy())
            rec['along_signed'].append(gxi.sum((1, 3, 4)).cpu().numpy())
            rec['chan_signed'].append(gxi.sum((2, 3, 4)).cpu().numpy())
            rec['ctrl_along_abs'].append(torch.stack(ctrl_along, 1).cpu().numpy())
            rec['controls'].append(ctrl.detach().cpu().numpy())
            rec['gxi_x_block'].append(blocks.cpu().numpy())
            rec['gxi_corridor_total'].append(gxi.sum((1, 2, 3, 4)).cpu().numpy())
            rec['traced'].append(e['traced'].cpu().numpy())
            xd = e['x'].double()
            sum_x = xd.sum(0) if sum_x is None else sum_x + xd.sum(0)
            n_x += n
            cs = e['corridor'].double().sum((0, 2))  # (C, S, S)
            sum_c = cs if sum_c is None else sum_c + cs
            n_c += n * T.L
            for k in range(n):
                key = (sid, int(e['ids'][k]))
                if key in ex_keys:
                    examples_out[ex_keys[key]] = dict(sample=sid, edge=key[1], controls=ctrl[k].tolist(), log_r_vox=lr[k].tolist(),
                                                      vox_mm=e['vox'], curve_vox=e['curve'][k].tolist(), guide_vox=e['ref'][k].tolist(),
                                                      guide_r_mm=(e['rad_vox'][k] * e['vox']).tolist(), head_at_guides_mm=pred[k].tolist(),
                                                      length_mm=float(length[k]))
            if sid in draw_samples:
                img = e['image'].float()
                patches_out[sid] = dict(mip_hw=img.amax(0).cpu().numpy().round(4).tolist(), vox_mm=e['vox'],
                                        edges=[dict(edge=int(e['ids'][k]), curve_vox=e['curve'][k].cpu().numpy().round(2).tolist(),
                                                    r_mm=(lr[k].detach().exp() * e['vox']).cpu().numpy().round(3).tolist(),
                                                    guide_vox=e['ref'][k].cpu().numpy().round(2).tolist(),
                                                    guide_r_mm=(e['rad_vox'][k] * e['vox']).cpu().numpy().round(3).tolist(),
                                                    head_at_guides_mm=pred[k].cpu().numpy().round(3).tolist())
                                               for k in range(n)])
    t1 = time.time()
    print(f'pass 1 {t1 - t0:.0f}s, {n_x} edges; checks {checks}', flush=True)
    mean_x = (sum_x / n_x).float()
    mean_c = (sum_c / n_c).float()  # (C, S, S)
    o = torch.linspace(-model.radius, model.radius, T.S, device=device)
    dcell = (o[:, None] ** 2 + o[None] ** 2).sqrt()

    # ---- pass 2: ablations (per edge: weighted |err| sum and weight, per GT-radius bin of each guide point)
    variants = ['full'] + [f'mean_{b}' for b in BLOCKS] + ['keep_only_corridor'] + [f'keep_disc_{r}' for r in RHOS] + [f'remove_disc_{r}' for r in RHOS]
    abl = {v: [] for v in variants}
    for sids, images, nodes, edges, geometry in batches():
        per = patch_edges(model, head, images, nodes, edges, geometry, device, [sid in wanted_ids for sid in sids])
        for b, e in enumerate(per):
            if e is None:
                continue
            with torch.no_grad():
                xf = e['x']
                xc = model.corridor(e['corridor']).flatten(1)
                for v in variants:
                    if v == 'full':
                        xv = xf
                    elif v.startswith('mean_'):
                        i = BLOCKS.index(v[5:])
                        xv = xf.clone()
                        xv[:, xlim[i]:xlim[i + 1]] = mean_x[xlim[i]:xlim[i + 1]]
                    elif v == 'keep_only_corridor':
                        xv = mean_x.expand_as(xf).clone()
                        xv[:, :xlim[1]] = xf[:, :xlim[1]]
                    else:
                        rho = float(v.split('_')[-1])
                        inside = (dcell <= rho + 1e-4)
                        keep = inside if v.startswith('keep') else ~inside
                        c = torch.where(keep[None, None, None], e['corridor'], mean_c[None, :, None])
                        xv = xf.clone()
                        xv[:, :xlim[1]] = model.corridor(c).flatten(1)
                    pred, gt, length = guide_error(head(xv), e)
                    err = (pred - gt).abs()
                    wpt = (length / T.SAMPLES)[:, None].expand_as(err)
                    binidx = torch.bucketize(gt, torch.tensor(BINS[1:-1], device=device, dtype=gt.dtype), right=True)
                    sums = torch.stack([torch.stack([((err * wpt) * (binidx == j)).sum(1),
                                                     (wpt * (binidx == j)).sum(1)], -1) for j in range(len(BINS) - 1)], 1)  # (P, bins, 2)
                    abl[v].append(sums.cpu().numpy())
                assert torch.allclose(xc, xf[:, :xlim[1]], atol=1e-4)
    t2 = time.time()
    print(f'pass 2 {t2 - t1:.0f}s', flush=True)
    out = {k: (np.concatenate(v) if k in ('length_mm', 'gt_median_mm', 'head_mean_mm', 'w_prob_mm', 'w_img_mm', 'xs_abs', 'xs_signed', 'along_abs',
                                         'along_signed', 'chan_signed', 'ctrl_along_abs', 'controls', 'gxi_x_block', 'gxi_corridor_total', 'traced')
                else np.array(v)) for k, v in rec.items()}
    for v in variants:
        out['abl_' + v] = np.concatenate(abl[v])
    np.savez_compressed(a.output / 'radius_viz_edges.npz', **out)
    meta = dict(definition=__doc__, run=str(RUN), frozen=str(R.FROZEN), ids=ids, strata_sizes=strata_sizes, n_per=N_PER, bins_mm=[str(x) for x in BINS],
                rhos_vox=RHOS, corridor_offsets_vox=o.tolist(), blocks=BLOCKS, block_widths=np.diff(xlim).tolist(), variants=variants,
                checks=checks, edges=int(n_x), seconds=dict(pass1=t1 - t0, pass2=t2 - t1), examples=examples,
                examples_out={str(k): v for k, v in examples_out.items()}, patches_out=patches_out,
                basis=R.cubic_basis(R.K_R, T.SAMPLES)[0].tolist(), greville=R.cubic_basis(R.K_R, T.SAMPLES)[1].tolist(), smoke=a.smoke)
    name = 'radius_viz_meta_smoke.json' if a.smoke else 'radius_viz_meta.json'
    (a.small_output / name).write_text(json.dumps(meta) + '\n')
    print(json.dumps(dict(checks=checks, edges=n_x, seconds=meta['seconds'])), flush=True)


if __name__ == '__main__':
    main()
