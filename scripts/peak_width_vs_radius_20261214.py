#!/usr/bin/env python3
"""A5 of the stage-1 ablations (14 Dec 2026, docs/research/stage1_ablations_20261214.md): does the width of the
predicted node-heatmap blob follow the vessel radius? Measurement only, no training.

For each model (a trained run: its final.json / model.pt), on VALIDATION patches of its plan entry (never test), one
network pass per patch (single pass, no flip averaging; bf16 autocast as at inference), heat = sigmoid(channel 0).
Per GT node of the patch with its GT radius r (geometry['node_radius_mm'], voxel size v = mean metric column norm):
  peak      the highest heat voxel within 2 voxels of the node's rounded voxel; A = its heat. A < 0.1: 'missed'
            (no width), counted per bin.
  half-max  the 26-connected component of {heat >= A / 2} containing the peak, inside a (2H+1)^3 window (H = 16 voxels)
            clipped to the patch; width = equivalent-sphere radius (3 V / 4 pi)^(1/3) voxels; a Gaussian of sigma s gives
            1.177 s. Flagged 'truncated' when the component touches the window or patch boundary, 'merged' when it
            contains another GT node's rounded voxel; the summary uses nodes that are neither (counts reported).
  target    the same measurement on the run's own TRAINING target heatmap (node_heatmap_probe_20261030.targets, sigma
            1.5 voxels, radius scale of the run), which is the reference the prediction is compared with.
  shell     (added after the 64-patch smoke, where the half-max component was truncated for ~70 % of the nodes: blobs
            join the centreline heat along the vessel) a local width that needs no connectivity: mean heat on a sphere of
            radius d around the peak voxel (SHELL_DIRS directions, trilinear), ratio q = mean / A, sigma_d = d / sqrt(-2 ln q)
            voxels (exact for an isotropic Gaussian); d = 2 is the summary width, d = 1 and 3 are also kept. Nodes closer
            than MARGIN voxels to a patch face are skipped (their shells leave the patch); every node sits in several
            overlapping patches, so most are measured in another one.
Bins of r / v (voxels): BINS. Per bin and model: n, missed, truncated, merged, median and quartiles of the predicted and
target half-max radius (voxels), median predicted / target ratio.
usage: peak_width_vs_radius_20261214.py --run LABEL=ENTRY/RUN ... --out JSON [--png PNG] [--max-patches N]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import node_heatmap_probe_20261030 as NHP  # noqa: E402

RUNS = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030')
SIZE, H, MISS, MARGIN = 64, 16, 0.1, 4
SHELLS = (1.0, 2.0, 3.0)
MIN_PLOT = 10  # nodes per bin to be drawn
BINS = (0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, np.inf)
HM = math.sqrt(2 * math.log(2))  # half-max radius / sigma of a Gaussian
STRUCT = np.ones((3, 3, 3), bool)
_g = (1 + 5 ** 0.5) / 2  # Fibonacci sphere, 64 directions
SHELL_DIRS = np.array([[math.cos(2 * math.pi * k / _g) * math.sqrt(1 - z * z), math.sin(2 * math.pi * k / _g) * math.sqrt(1 - z * z), z]
                       for k, z in enumerate(np.linspace(-1 + 1 / 64, 1 - 1 / 64, 64))])
NEAR = [(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if i * i + j * j + k * k <= 4]


def load_model(run_dir, device):
    final = json.loads((run_dir / 'final.json').read_text())
    args = torch.load(run_dir / 'model.pt', map_location='cpu').get('args', {})
    D.OFFSET_HEAD, D.OFFSET_MODE = args.get('offset_head') == 'True', args.get('offset_mode', 'ball')
    D.CONTEXT_STREAM = NHP.CONTEXT_STREAM = args.get('context_stream') == 'True'
    if final.get('model') == 'traced+adaptive':
        T.apply_saved_mode(final)
        model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                                   backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32))
        stage = 2
    else:
        model = D.DenseGraph(final.get('mode', 'spline'), int(final.get('interior', 6)), backbone=final.get('backbone', 'unet'),
                             feature_channels=final.get('feature_channels', 32))
        stage = 1
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location='cpu')['model'])
    return model.to(device).eval(), float(args.get('sigma_radius_scale', '0.0')), float(final.get('sigma', 1.5)), stage


def half_max(heat, v, others):
    """heat (64,64,64) numpy; v rounded node voxel; others: set of other nodes' voxels. -> dict or None (missed)."""
    best, p = -1.0, None
    for o in NEAR:
        q = (v[0] + o[0], v[1] + o[1], v[2] + o[2])
        if all(0 <= c < SIZE for c in q) and heat[q] > best:
            best, p = float(heat[q]), q
    if best < MISS:
        return dict(peak=best)
    lo = [max(0, c - H) for c in p]
    hi = [min(SIZE, c + H + 1) for c in p]
    win = heat[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] >= best / 2
    lab, _ = ndimage.label(win, STRUCT)
    comp = lab == lab[p[0] - lo[0], p[1] - lo[1], p[2] - lo[2]]
    vol = int(comp.sum())
    trunc = bool(comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any() or comp[:, :, 0].any() or comp[:, :, -1].any())
    merged = any(all(lo[d] <= o[d] < hi[d] for d in range(3)) and comp[o[0] - lo[0], o[1] - lo[1], o[2] - lo[2]] for o in others)
    shell = {}
    for d in SHELLS:
        pts = (np.asarray(p, float)[None] + d * SHELL_DIRS).T
        q = float(ndimage.map_coordinates(heat, pts, order=1, mode='nearest').mean()) / best
        shell[f'{d:g}'] = d / math.sqrt(-2 * math.log(q)) if 0 < q < 1 else None
    return dict(peak=best, radius=(3 * vol / (4 * math.pi)) ** (1 / 3), truncated=trunc, merged=bool(merged), shell_sigma=shell)


@torch.no_grad()
def measure(label, entry, run, a, device):
    run_dir = RUNS / entry / run
    model, scale, sigma, stage = load_model(run_dir, device)
    NHP.RADIUS_SIGMA = scale
    plan = json.loads(NHP.PLAN.read_text())['datasets'][entry]
    ids = plan['val_ids']
    if a.max_patches and len(ids) > a.max_patches:
        ids = [ids[i] for i in np.linspace(0, len(ids) - 1, a.max_patches).round().astype(int)]
    ds = NHP.make_dataset(entry, ids, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=a.workers, collate_fn=NHP.collate)
    recs, t0, no_radius, edge_skipped = [], time.time(), 0, 0
    for images, nodes, edges, geometry in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model.forward_image(images.to(device))
        heat = out[:, 0].float().sigmoid().cpu().numpy()
        tgt = NHP.targets(nodes, geometry, device, sigma=sigma)[0][:, 0].cpu().numpy()
        for b, n in enumerate(nodes):
            if not len(n):
                continue
            g = geometry[b]
            if 'node_radius_mm' not in g:
                no_radius += 1
                continue
            vox = float(torch.linalg.norm(g['metric'].float(), dim=0).mean()) / SIZE
            r = g['node_radius_mm'].float().numpy()
            c = (n.numpy() * SIZE).round().clip(0, SIZE - 1).astype(int)
            allv = [tuple(x) for x in c.tolist()]
            for k, v in enumerate(allv):
                if not np.isfinite(r[k]):
                    continue
                if min(v) < MARGIN or max(v) > SIZE - 1 - MARGIN:
                    edge_skipped += 1
                    continue
                others = [o for j, o in enumerate(allv) if j != k and o != v]
                pm, tm = half_max(heat[b], v, others), half_max(tgt[b], v, others)
                recs.append(dict(r_vox=float(r[k] / vox), r_mm=float(r[k]), vox_mm=vox, pred=pm, target=tm))
    summary = []
    rv = np.array([x['r_vox'] for x in recs])
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = [x for x, v in zip(recs, rv) if lo <= v < hi]
        if not sel:
            continue
        ok = [x for x in sel if 'radius' in x['pred'] and not x['pred']['truncated'] and not x['pred']['merged']
              and 'radius' in x['target'] and not x['target']['truncated'] and not x['target']['merged']]
        q = lambda arr: [float(np.percentile(arr, p)) for p in (25, 50, 75)] if len(arr) else None  # noqa: E731
        pr = np.array([x['pred']['radius'] for x in ok])
        tr = np.array([x['target']['radius'] for x in ok])
        sh = [(x['pred']['shell_sigma']['2'], x['target']['shell_sigma']['2']) for x in sel
              if 'radius' in x['pred'] and 'radius' in x['target'] and x['pred']['shell_sigma']['2'] and x['target']['shell_sigma']['2']]
        ps, ts = np.array([a for a, _ in sh]), np.array([b for _, b in sh])
        summary.append(dict(shell_used=len(sh), pred_shell_sigma2_q25_50_75=q(ps), target_shell_sigma2_q25_50_75=q(ts),
                            pred_over_target_shell_median=float(np.median(ps / ts)) if len(sh) else None,bin_vox=[lo, None if np.isinf(hi) else hi], n=len(sel), used=len(ok),
                            missed=sum('radius' not in x['pred'] for x in sel),
                            truncated=sum(x['pred'].get('truncated', False) for x in sel),
                            merged=sum(x['pred'].get('merged', False) for x in sel),
                            median_r_vox=float(np.median([x['r_vox'] for x in sel])),
                            pred_halfmax_vox_q25_50_75=q(pr), target_halfmax_vox_q25_50_75=q(tr),
                            pred_over_target_median=float(np.median(pr / tr)) if len(ok) else None,
                            pred_peak_median=float(np.median([x['pred']['peak'] for x in sel]))))
    used = [x for x in recs if 'radius' in x['pred'] and not x['pred']['truncated'] and not x['pred']['merged']]
    rho = rho_shell = None
    from scipy.stats import spearmanr
    if len(used) > 10:
        rho = float(spearmanr([x['r_vox'] for x in used], [x['pred']['radius'] for x in used]).correlation)
    us = [x for x in recs if 'radius' in x['pred'] and x['pred']['shell_sigma']['2']]
    if len(us) > 10:
        rho_shell = float(spearmanr([x['r_vox'] for x in us], [x['pred']['shell_sigma']['2'] for x in us]).correlation)
    res = dict(label=label, entry=entry, run=run, stage=stage, sigma_radius_scale=scale, sigma=sigma, patches=len(ids),
               nodes=len(recs), nodes_skipped_near_face=edge_skipped, patches_without_node_radius=no_radius, spearman_r_vs_pred_halfmax=rho,
               spearman_r_vs_pred_shell_sigma2=rho_shell, bins=summary,
               seconds=time.time() - t0)
    print(json.dumps({k: v for k, v in res.items() if k != 'bins'}), flush=True)
    for s in summary:
        print(f"  {label} r/vox {s['bin_vox']}: n {s['n']} used {s['used']} missed {s['missed']} trunc {s['truncated']} merged {s['merged']} "
              f"halfmax pred {s['pred_halfmax_vox_q25_50_75']} target {s['target_halfmax_vox_q25_50_75']} ratio {s['pred_over_target_median']} | "
              f"shell2 n {s['shell_used']} pred {s['pred_shell_sigma2_q25_50_75']} target {s['target_shell_sigma2_q25_50_75']} ratio {s['pred_over_target_shell_median']}", flush=True)
    del model
    torch.cuda.empty_cache()
    return res


def plot(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colours = {0.0: '#257de0', 0.5: '#f47230'}  # by --sigma-radius-scale: off blue, 0.5 orange
    panels = sorted({r['entry'] for r in results if r['stage'] == 2})
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.2), squeeze=False)
    for ax, entry in zip(axes[0], panels):
        rows = [r for r in results if r['entry'] == entry and r['stage'] == 2]
        for i, r in enumerate(rows):
            col = colours.get(r['sigma_radius_scale'], '#00b894')
            bins = [b for b in r['bins'] if b['shell_used'] >= MIN_PLOT]
            x = [b['median_r_vox'] for b in bins]
            q = np.array([b['pred_shell_sigma2_q25_50_75'] for b in bins])
            t = np.array([b['target_shell_sigma2_q25_50_75'] for b in bins])
            if not len(bins):
                continue
            ax.plot(x, q[:, 1], '-o', color=col, lw=2, ms=6, label=f"{r['label']} predicted")
            ax.fill_between(x, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
            ax.plot(x, t[:, 1], '--', color=col, lw=1.5, label=f"{r['label']} target")
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(['1', '2', '4', '8', '16'])
        ax.set_xlabel('GT vessel radius at node (voxels)')
        ax.set_ylabel('blob width sigma at 2 voxels (voxels)')
        ax.set_title(entry, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle('Node-heatmap blob width vs vessel radius, stage-2 models, validation patches (median; band = IQR; bins >= %d nodes)' % MIN_PLOT, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', help='LABEL=ENTRY/RUN')
    ap.add_argument('--plot-only', type=Path, help='redraw --png from this JSON (no inference)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--png', type=Path)
    ap.add_argument('--max-patches', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if a.plot_only:
        plot(json.loads(a.plot_only.read_text())['results'], a.png)
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = []
    for spec in a.run:
        label, rest = spec.split('=', 1)
        entry, run = rest.split('/', 1)
        results.append(measure(label, entry, run, a, device))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(definition=__doc__, bins_vox=[b if np.isfinite(b) else None for b in BINS], window_half=H,
                                     miss_below=MISS, results=results), indent=1))
    if a.png:
        plot(results, a.png)
    print('wrote', a.out, a.png, flush=True)


if __name__ == '__main__':
    main()
