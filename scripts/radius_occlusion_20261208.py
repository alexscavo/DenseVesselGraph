#!/usr/bin/env python3
"""CT occlusion for the radius heads (8 Dec 2026; page v4 of experiments/radius_v0_20261208/viz). Descriptive only.

Models (same recipe and seed): JOINT = traced_unet_wide_long_radius_r1208 with its own radius head (trained jointly);
PROBE = traced_unet_wide_long_ctl_r1208 + the head-only probe radius_v0_20261208/probe_traced_unet_wide_long_ctl_r1208.
Control per model: the same head with its last layer re-initialised (PyTorch default init, seed 1).

Per validation patch (batch 1, bf16 U-Net as in training/evaluation): the unoccluded pass gives the GT-node candidate
pairs, the traced paths and the positive edges; these stay FIXED. Each occluded copy of the CT is run through the U-Net
again and only path_features + head are recomputed on the fixed paths. Replacement = the CT blurred with a Gaussian of
sigma 2 mm (4 voxels; removes fine structure, keeps the local mean). Every batch holds the unoccluded CT (baseline) and an
identical copy ('null', the numerical noise floor) next to the occluded copies; changes are against that batch's baseline.
Output per edge: change of the head's mean (over the 64 samples) log radius.

(a) bands: per selected edge, the voxels at distance [d, d + 0.5 mm) from the edge's traced path, d = 0 .. 11.5 mm (24
    bands); voxel count per band. Edge selection (fixed rule): edges between GT nodes present in the validation rows of
    both models, per bin of the edge's median GT radius (<1, 1-2, 2-3, 3-5, 5-8, >=8 mm), length >= 2 mm, N_PER evenly
    spaced in (sample, edge) order.
(b) cubes: the six example edges of the v1 page; 3-voxel (1.5 mm) cubes on the patch grid whose centre lies within
    max(16, GT median radius + 6 voxels) of the path, one occlusion per cube. Dumped: |delta r| maximum projection, three
    perpendicular planes (25/50/75% along the path, +-16 voxels) of the signed delta, the CT, tubes.
usage: radius_occlusion_20261208.py --output DIR --small-output DIR [--smoke] [--n-per N]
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
import radius_head_20261208 as R  # noqa: E402

T, D = R.T, R.D
RUNS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030/PARSE-simp2-radius')
EVAL = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208')
MODELS = {'joint': (RUNS / 'traced_unet_wide_long_radius_r1208', None, EVAL / 'joint_eval_traced_unet_wide_long_radius_r1208'),
          'probe': (RUNS / 'traced_unet_wide_long_ctl_r1208', EVAL / 'probe_traced_unet_wide_long_ctl_r1208/radius_head.pt',
                    EVAL / 'probe_traced_unet_wide_long_ctl_r1208')}
V1_META = ROOT / 'experiments/radius_v0_20261208/viz/radius_viz_meta.json'
BINS = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf])
NB = 24  # bands of 1 voxel (0.5 mm)
SIGMA = 4.0  # voxels
CUBE = 3
PLANE = torch.arange(-16, 16.001, 1.0)


def select(n_per):
    keys = None
    rows = {}
    for name, (_, _, ev) in MODELS.items():
        z = np.load(ev / 'rows_val.npz')
        g = z['source'] == 'gt'
        k = {(s, int(e)): (float(np.median(gt)), float(L)) for s, e, gt, L in zip(z['sample'][g], z['edge'][g], z['gt'][g], z['length_mm'][g])}
        rows[name] = k
        keys = set(k) if keys is None else keys & set(k)
    ref = rows['probe']
    out = []
    for b in range(len(BINS) - 1):
        cand = sorted(k for k in keys if np.digitize(ref[k][0], BINS[1:-1]) == b and ref[k][1] >= 2.0)
        if not cand:
            continue
        idx = np.linspace(0, len(cand) - 1, min(n_per, len(cand))).round().astype(int)
        out += [(cand[i], b) for i in idx]
    return out


def blur(img, sigma):
    r = int(3 * sigma)
    x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    v = img[None, None]
    for d in range(3):
        shape = [1, 1, 1, 1, 1]; shape[2 + d] = len(k)
        pad = [0, 0, 0, 0, 0, 0]; pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode='replicate'), k.view(shape))
    return v[0, 0]


def dist_to_path(path, grid):
    dense = T.resample(path[None], 256)[0]
    out = torch.empty(len(grid), device=grid.device)
    for i in range(0, len(grid), 65536):
        out[i:i + 65536] = torch.cdist(grid[i:i + 65536], dense).amin(1)
    return out.view(T.SIZE, T.SIZE, T.SIZE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--small-output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--n-per', type=int, default=25)
    p.add_argument('--batch', type=int, default=26)
    p.add_argument('--max-cubes', type=int, default=0, help='smoke: cap on cubes per example edge (0 = all)')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True); a.small_output.mkdir(parents=True, exist_ok=True)
    device = 'cuda'
    t0 = time.time()
    sel = select(2 if a.smoke else a.n_per)
    examples = json.loads(V1_META.read_text())['examples']
    ex_keys = {(e['sample'], int(e['edge'])): e['bin'] for e in examples}
    if a.smoke:
        ex_keys = dict(list(ex_keys.items())[:2])
    want = {}
    for (k, b) in sel:
        want.setdefault(k[0], {})[k[1]] = ('band', b)
    for k, b in ex_keys.items():
        want.setdefault(k[0], {}).setdefault(k[1], ('band', b))
        want[k[0]][k[1]] = want[k[0]][k[1]] + ('cube',)
    ids = sorted(want)
    print(f'{len(sel)} band edges, {len(ex_keys)} cube edges, {len(ids)} patches', flush=True)
    axis = torch.arange(T.SIZE, device=device, dtype=torch.float32)
    vgrid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).view(-1, 3)
    cidx = torch.arange(0, T.SIZE, CUBE, device=device)
    cgrid = torch.stack(torch.meshgrid(cidx, cidx, cidx, indexing='ij'), -1).view(-1, 3)  # cube origins
    results, cubes_out, checks = {}, {}, {}
    for mname, (run, probe_pt, _) in MODELS.items():
        model, final = R.load_frozen(run, device)
        if probe_pt is None:
            assert T.MODE.get('radius_k') == R.K_R
            head = R.JointHead(model)
            rh = copy.deepcopy(model.radius_head)
            torch.manual_seed(1); rh[-1].reset_parameters()
            basis = model.radius_basis
            rand = lambda x, rh=rh, basis=basis: rh(x) @ basis.T
        else:
            head = R.RadiusHead(model.edge_head[0].in_features, 0.0).to(device)
            head.load_state_dict(torch.load(probe_pt, map_location=device)['head'])
            rr = copy.deepcopy(head); torch.manual_seed(1); rr.net[-1].reset_parameters()
            rand = rr
        head.eval()
        n_params = int(sum(q.numel() for q in model.parameters()))
        ds = R.make_dataset('PARSE-simp2-radius', ids, augment=False)
        loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=4, collate_fn=R.collate)
        rec = []
        tm = time.time(); n_img = 0
        for pi, (images, nodes, edges, geometry) in enumerate(loader):
            sid = ds.records[pi].sample_id
            img = images[0, 0].to(device).float()
            with torch.no_grad():
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out = model.forward_image(img[None, None])
                feats, heat, prob = out[:, 5:].float(), out[:, :1].float().sigmoid(), out[:, 4].float().sigmoid()
                metric = geometry[0]['metric'].to(device) / T.SIZE
                gt_vox, gt_edges = nodes[0].to(device) * T.SIZE, edges[0].to(device)
                mapping = {i: i for i in range(len(gt_vox))}
                contacts, dist, label = T.traced_pairs(prob, [gt_vox], None)
                ref = R.positive_edges(model, feats[0], heat[0], prob[0], gt_vox, mapping, gt_vox, gt_edges,
                                       geometry[0]['guides'].to(device) * T.SIZE, geometry[0]['guide_radius_mm'].to(device), metric,
                                       contacts[0], dist[0], label[0])
                if ref is None:
                    continue
                pairs = T.patch_candidates(gt_vox, metric, contacts[0])
                pairs = pairs[D.pair_labels(pairs, mapping, gt_edges).bool()]
                paths, traced = T.build_paths(gt_vox, pairs, contacts[0], dist[0], label[0])
                assert float((model.path_features(feats[0], heat[0], paths, prob[0]) - ref['x']).abs().max()) == 0.0
                vox = T.voxel_size(metric)
                bl = blur(img, SIGMA)
                for ei, eid in enumerate(ref['ids']):
                    if int(eid) not in want[sid]:
                        continue
                    kinds = want[sid][int(eid)]
                    path = paths[ei]
                    dvol = dist_to_path(path, vgrid)
                    gt_med_mm = float((ref['rad_vox'][ei] * vox).median())

                    def run_masks(n, make):
                        """make(i) -> bool volume, i < n; returns dlog (real head), dlog (random head), null rows."""
                        nonlocal n_img
                        dl, dr, nl = [], [], []
                        step = a.batch - 2
                        for s0 in range(0, n, step):
                            ms = [make(i) for i in range(s0, min(n, s0 + step))]
                            batch = torch.stack([img, img] + [torch.where(m, bl, img) for m in ms])[:, None]
                            with torch.autocast('cuda', dtype=torch.bfloat16):
                                o = model.forward_image(batch)
                            f_, h_ = o[:, 5:].float(), o[:, :1].float().sigmoid()
                            xs = torch.cat([model.path_features(f_[i], h_[i], paths[ei:ei + 1]) for i in range(len(batch))])
                            lr, lq = head(xs).mean(1), rand(xs).mean(1)
                            dl.append(lr[2:] - lr[0]); dr.append(lq[2:] - lq[0]); nl.append(torch.stack([lr[1] - lr[0], lq[1] - lq[0]]))
                            n_img += len(batch)
                        return torch.cat(dl), torch.cat(dr), torch.stack(nl)

                    base_lr = float(head(ref['x'][ei:ei + 1]).mean())
                    row = dict(sample=sid, patient=sid.split('_')[1], edge=int(eid), bin=int(kinds[1]), gt_median_mm=gt_med_mm, vox=vox,
                               base_log_r=base_lr, base_r_mm=float(np.exp(base_lr) * vox), length_mm=float(T.to_mm(ref['ref'][ei:ei + 1], ref['m'][ei:ei + 1])
                                                                                                          .diff(dim=1).norm(dim=-1).sum()))
                    if True:  # bands
                        dl, dr, nl = run_masks(NB, lambda k: (dvol >= k) & (dvol < k + 1))
                        row.update(dlog=dl.cpu().numpy(), dlog_rand=dr.cpu().numpy(), null=nl.cpu().numpy(),
                                   counts=np.array([int(((dvol >= k) & (dvol < k + 1)).sum()) for k in range(NB)]))
                    rec.append(row)
                    if 'cube' in kinds:
                        cap = max(16.0, gt_med_mm / vox + 6.0)
                        centres = cgrid.float() + (CUBE - 1) / 2
                        ctr = (cgrid + 1).clamp(max=T.SIZE - 1)
                        keep = dvol[ctr[:, 0], ctr[:, 1], ctr[:, 2]] <= cap
                        orig = cgrid[keep]
                        if a.max_cubes:
                            orig = orig[torch.linspace(0, len(orig) - 1, min(a.max_cubes, len(orig)), device=device).long()]
                        def cube(i):
                            o3 = orig[i].tolist()
                            m = torch.zeros(T.SIZE, T.SIZE, T.SIZE, dtype=torch.bool, device=device)
                            m[o3[0]:o3[0] + CUBE, o3[1]:o3[1] + CUBE, o3[2]:o3[2] + CUBE] = True
                            return m
                        dl, dr, nl = run_masks(len(orig), cube)
                        r_base = np.exp(base_lr) * vox
                        dmm = (r_base * (torch.exp(dl) - 1)).cpu()
                        vol = torch.full((T.SIZE,) * 3, float('nan'))
                        for o3, v in zip(orig.cpu(), dmm):
                            vol[o3[0]:o3[0] + CUBE, o3[1]:o3[1] + CUBE, o3[2]:o3[2] + CUBE] = v
                        p24 = T.resample(path[None], T.L)[0]
                        t_, u_, w_ = T.frames(p24[None])
                        planes = {}
                        lr_full = head(ref['x'][ei:ei + 1])[0]
                        for tq in (0.25, 0.5, 0.75):
                            li = int(round(tq * (T.L - 1)))
                            pts = p24[li][None, None] + PLANE.to(device)[:, None, None] * u_[0, li][None, None] + PLANE.to(device)[None, :, None] * w_[0, li][None, None]
                            ij = pts.round().long()
                            inside = ((ij >= 0) & (ij < T.SIZE)).all(-1)
                            ijc = ij.clamp(0, T.SIZE - 1).cpu()
                            dpl = vol[ijc[..., 0], ijc[..., 1], ijc[..., 2]]
                            dpl[~inside.cpu()] = float('nan')
                            ct = F.grid_sample(img[None, None], (pts / (T.SIZE - 1) * 2 - 1).flip(-1).view(1, 33, 33, 1, 3), align_corners=True).view(33, 33)
                            c = p24[li]
                            gi = int((ref['ref'][ei] - c).norm(dim=-1).argmin()); ci = int((ref['curve'][ei] - c).norm(dim=-1).argmin())
                            planes[str(tq)] = dict(delta=np.round(dpl.numpy(), 4).tolist(), ct=np.round(ct.cpu().numpy(), 3).tolist(),
                                                   gt_r_mm=float(ref['rad_vox'][ei][gi] * vox), head_r_mm=float(lr_full[ci].exp() * vox))
                        curve = ref['curve'][ei]
                        d_lo = int(max(0, np.floor(float(torch.minimum(path[:, 0].min(), curve[:, 0].min())) - 12)))
                        d_hi = int(min(T.SIZE - 1, np.ceil(float(torch.maximum(path[:, 0].max(), curve[:, 0].max())) + 12)))
                        absv = vol.abs()
                        mip = torch.where(torch.isnan(absv), torch.full_like(absv, -1.0), absv).amax(0)
                        f2 = lambda t_: np.round(t_.detach().cpu().numpy(), 3).tolist()
                        cubes_out.setdefault(str(kinds[1]), {})[mname] = dict(
                            sample=sid, edge=int(eid), vox=vox, n_cubes=int(len(orig)), cap_vox=cap, slab=[d_lo, d_hi],
                            ct_mip=f2(img[d_lo:d_hi + 1].amax(0)), dabs_mip=np.round(mip.numpy(), 4).tolist(), planes=planes,
                            path=f2(path), curve=f2(curve), r_mm=f2(lr_full.exp() * vox), guide=f2(ref['ref'][ei]), guide_r_mm=f2(ref['rad_vox'][ei] * vox),
                            null=nl.cpu().numpy().tolist(), base_r_mm=float(r_base), gt_median_mm=gt_med_mm,
                            cube_dlog=np.round(dl.cpu().numpy(), 5).tolist(), cube_origin=orig.cpu().numpy().tolist())
            if pi % 10 == 0:
                el = time.time() - tm
                print(f'{mname} patch {pi + 1}/{len(ids)}: {n_img} images in {el:.0f}s ({1000 * el / max(n_img, 1):.1f} ms/image)', flush=True)
        checks[mname] = dict(images=n_img, seconds=time.time() - tm, n_params=n_params)
        results[mname] = rec
        del model
        torch.cuda.empty_cache()
    sfx = '_smoke' if a.smoke else ''
    for mname, rec in results.items():
        if rec:
            np.savez_compressed(a.output / f'radius_occlusion_{mname}{sfx}.npz', **{k: np.array([r[k] for r in rec]) for k in rec[0]})
    meta = dict(definition=__doc__, selection=[[k[0], k[1], b] for k, b in sel], examples=examples, bands_vox=NB, sigma_vox=SIGMA, cube_vox=CUBE,
                checks=checks, seconds=time.time() - t0, cubes=cubes_out, smoke=a.smoke)
    (a.small_output / f'radius_occlusion_meta{sfx}.json').write_text(json.dumps(meta) + '\n')
    print(json.dumps(dict(checks=checks, seconds=meta['seconds'])), flush=True)


if __name__ == '__main__':
    main()
