#!/usr/bin/env python3
"""Vessel-end figures F1-F5 (3 Dec 2026; validation volumes only, diagnostic). Reads the two npz files of
scripts/tip_viz_extract_20261203.py and writes PNGs + numbers.json into experiments/tip_viz_20261203/.
Palette: categorical slots 1-3 of the dataviz reference palette (blue / orange / aqua; validated all-pairs, light
surface), de-emphasis gray; map overlays GT blue / prediction orange (validated against a black surface).
usage: tip_viz_plots_20261203.py --dir experiments/tip_viz_20261203
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#a3a3a3'
BLUE_D, ORANGE_D = '#338ced', '#e76624'  # dark-surface steps for overlays on the grayscale maps
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
GCOL = {0: BLUE, 1: ORANGE, 2: AQUA}
GNAME = {0: 'a  found (node within 2 mm)', 1: 'b  drawn, end short (> 2 mm)', 2: 'c  undrawn, centreline map covers it'}
GSHORT = {0: 'a found', 1: 'b end short', 2: 'c undrawn, seen'}
DATASETS = (('PARSE', 'PARSE (CT pulmonary arteries, 0.5 mm)'), ('IXI', 'IXI (brain TOF-MRA, 0.47 x 0.47 x 0.8 mm)'))
SEED = 20261203

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.6, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 3, 'ytick.major.size': 3, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-', 'axes.axisbelow': True, 'text.color': INK,
    'axes.titlecolor': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.titlelocation': 'left'})
LW = 1.25  # ~2 px at the save dpi (150)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def boot_volumes(stat, groups, B=2000, seed=SEED):
    """95% interval of stat(list of per-volume arrays) by resampling volumes (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    vals = [stat([groups[i] for i in rng.integers(n, size=n)]) for _ in range(B)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def q3(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [round(float(v), 3) for v in np.percentile(x, [25, 50, 75])] if len(x) else None


def load(d):
    out = {}
    for key, _ in DATASETS:
        with np.load(d / f'tip_viz_{key}_20261203.npz') as z:
            out[key] = {k: z[k] for k in z.files}
    return out


def tipmask(z, group=None):
    m = ~z['tip_border']
    if group is not None:
        m &= z['tip_group'] == group
    return m


# ---------------------------------------------------------------- F1 gallery
def f1(Z, d, nums):
    for key, title in DATASETS:
        z = Z[key]
        n = len(z['gal_group'])
        per_row = 3  # tips per row, each tip = image | heat | prob
        groups = [g for g in (0, 1, 2) if (z['gal_group'] == g).any()]
        rows_per_group = {g: int(np.ceil((z['gal_group'] == g).sum() / per_row)) for g in groups}
        nrows = sum(rows_per_group.values())
        cell = 1.25
        fig = plt.figure(figsize=(per_row * 3 * cell + 1.2, nrows * (cell + 0.32) + len(groups) * 0.45 + 1.5), dpi=150)
        top = 1 - 1.05 / fig.get_figheight()
        fig.text(0.01, 1 - 0.18 / fig.get_figheight(), f'F1  Vessel-end gallery, {title}: validation, 12 random tips per outcome (seed {SEED})',
                 fontsize=11, color=INK, va='top')
        fig.text(0.01, 1 - 0.48 / fig.get_figheight(),
                 'Each tip: image (model input / volume vessel level, 0-1) | fused node heat (0-0.5; white = 0.5 or more) | fused centreline '
                 'probability (0-1). Max over a +-3 mm slab, 24 mm field, GT tip at the centre;\nblack bands = outside the scan.  Blue: GT curves '
                 'in the slab, open ring = GT tip.  Orange: predicted curves, diamond = predicted end (a: matched node, b: short end, c: nearest '
                 'predicted node, if in the field).', fontsize=8, color=INK2, va='top')
        hgt = fig.get_figheight()
        y = top
        rowh = (cell + 0.32) / hgt
        colw = cell / fig.get_figwidth()
        x0 = 0.4 / fig.get_figwidth()
        gap = 0.12 / fig.get_figwidth()
        vmax = (1.0, 0.5, 1.0)
        for g in groups:
            fig.text(0.01, y - 0.05 / hgt, GNAME[g] + f'  ({int((z["gal_group"] == g).sum())} drawn at random from the group\'s '
                     f'{int(tipmask(z, g).sum())} tips; "short" = shortfall along the GT branch)' * (g == 1)
                     + (f'  ({int((z["gal_group"] == g).sum())} drawn at random from the group\'s {int(tipmask(z, g).sum())} tips)' if g != 1 else ''),
                     fontsize=9.5, color=INK, va='top',
                     fontweight='bold')
            y -= 0.22 / hgt
            idx = np.nonzero(z['gal_group'] == g)[0]
            for r_i, k in enumerate(idx):
                row, col = divmod(r_i, per_row)
                for m in range(3):
                    left = x0 + col * (3 * colw + gap * 2.5) + m * (colw + 0.02 / fig.get_figwidth())
                    ax = fig.add_axes([left, y - (row + 1) * rowh + 0.05 / hgt, colw, cell / hgt])
                    img = z['gal_crops'][k, m].astype(float)
                    ax.imshow(img, cmap='gray', vmin=0, vmax=vmax[m], extent=[-12, 12, 12, -12], interpolation='nearest')
                    a0, a1 = z['gal_gt_lines_offsets'][k], z['gal_gt_lines_offsets'][k + 1]
                    gl = z['gal_gt_lines'][a0:a1]
                    b0, b1 = z['gal_pred_lines_offsets'][k], z['gal_pred_lines_offsets'][k + 1]
                    pl = z['gal_pred_lines'][b0:b1]
                    ax.plot(pl[:, 1], pl[:, 0], color=ORANGE_D, lw=0.7, alpha=0.9)
                    ax.plot(gl[:, 1], gl[:, 0], color=BLUE_D, lw=0.7, alpha=0.9)
                    tu = z['gal_tip_uv'][k]
                    ax.plot(tu[1], tu[0], 'o', ms=6, mfc='none', mec=BLUE_D, mew=1.2)
                    pu = z['gal_pred_uv'][k]
                    if np.all(np.isfinite(pu)) and np.all(np.abs(pu) <= 12):
                        ax.plot(pu[1], pu[0], 'D', ms=4, mfc=ORANGE_D, mec='white', mew=0.5)
                    ax.set_xlim(-12, 12)
                    ax.set_ylim(12, -12)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    for s in ax.spines.values():
                        s.set_visible(False)
                    if m == 0:
                        lab = f"{z['gal_patient'][k]} node {z['gal_node'][k]}"
                        if g == 1:
                            lab += f"  short {z['gal_shortfall'][k]:.1f} mm"
                        ax.text(-12, -12.6, lab, fontsize=6.5, color=INK2, va='bottom', ha='left', transform=ax.transData, clip_on=False)
            y -= rows_per_group[g] * rowh + 0.1 / hgt
        # column captions + scale bar note
        for col in range(per_row):
            for m, nm in enumerate(('image', 'heat', 'prob')):
                left = x0 + col * (3 * colw + gap * 2.5) + m * (colw + 0.02 / fig.get_figwidth())
                fig.text(left + colw / 2, top + 0.04 / hgt, nm, ha='center', va='bottom', fontsize=8, color=INK2)
        fig.savefig(d / f'F1_gallery_{key}.png', dpi=150)
        plt.close(fig)
        nums.setdefault('F1', {})[key] = dict(n_per_group={GSHORT[g]: int((z['gal_group'] == g).sum()) for g in groups})


# ---------------------------------------------------------------- F2 profiles
def f2(Z, d, nums):
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), dpi=150, sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 0.45], hspace=0.22, wspace=0.12))
    sig = ((0, 'fused node heat'), (1, 'fused centreline probability'), (2, 'image / vessel level'))
    out = {}
    for c, (key, title) in enumerate(DATASETS):
        z = Z[key]
        s = z['sgrid']
        P = z['tip_profile'].astype(float)
        res = {}
        for r, (si, nm) in enumerate(sig):
            ax = axes[r, c]
            for g in (0, 1, 2):
                m = tipmask(z, g)
                x = P[m, si]
                ok = np.isfinite(x).sum(0) >= 10
                med = np.where(ok, np.nanmedian(x, 0), np.nan)
                lo = np.where(ok, np.nanpercentile(x, 25, 0), np.nan)
                hi = np.where(ok, np.nanpercentile(x, 75, 0), np.nan)
                ax.fill_between(s, lo, hi, color=GCOL[g], alpha=0.10, lw=0)
                ax.plot(s, med, color=GCOL[g], lw=LW, solid_capstyle='round')
                at = {f'{v:g}': (round(float(med[np.argmin(abs(s - v))]), 3), int(np.isfinite(x[:, np.argmin(abs(s - v))]).sum()))
                      for v in (-10, -5, -3, -2, -1, 0, 1, 3)}
                res.setdefault(nm, {})[GSHORT[g]] = at
            ax.axvline(0, color=INK, lw=0.8)
            if si == 0:
                ax.axhline(float(z['node_t']), color=INK2, lw=0.8)
                ax.text(-14.8, float(z['node_t']), f"node threshold {float(z['node_t']):.2f}", fontsize=7.5, color=INK2, va='bottom')
            if si == 1:
                ax.axhline(0.5, color=INK2, lw=0.8)
                ax.text(-14.8, 0.5, 'tracing threshold 0.5', fontsize=7.5, color=INK2, va='bottom')
            if si == 2:
                ax.axhline(1.0, color=INK2, lw=0.8)
                ax.text(-14.8, 1.0, 'typical vessel of the volume', fontsize=7.5, color=INK2, va='bottom')
            if r == 0:
                ax.set_title(title, fontsize=10)
                ax.text(0.15, ax.get_ylim()[1] if False else 1.0, 'GT tip', transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK, va='top')
            if c == 0:
                ax.set_ylabel(nm)
        # predicted ends of group b
        ax = axes[3, c]
        m = tipmask(z, 1)
        sf = -z['tip_shortfall'][m]
        bins = np.arange(-15, 0.01, 0.5)
        ax.hist(np.clip(sf, -14.99, 0), bins=bins, color=ORANGE, rwidth=0.85)
        ax.text(-14.2, 0.95, f'left bar: <= -15 mm ({int((sf <= -15).sum())})', transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2, va='top')
        ax.axvline(0, color=INK, lw=0.8)
        ax.axvline(-2, color=INK2, lw=0.8)
        ax.text(-2.1, 0.95, '2 mm', transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2, ha='right', va='top')
        if c == 0:
            ax.set_ylabel('group b: predicted\nends (count)')
        res['group_b_short_end_position_mm'] = q3(sf)
        res['n'] = {GSHORT[g]: int(tipmask(z, g).sum()) for g in (0, 1, 2)}
        out[key] = res
    for ax in axes[:3].ravel():
        ax.set_xlim(-15, 5)
    fig.subplots_adjust(top=0.875, bottom=0.075)
    handles = [Line2D([], [], color=GCOL[g], lw=2, label=f"{GNAME[g]}  (PARSE {out['PARSE']['n'][GSHORT[g]]}, IXI {out['IXI']['n'][GSHORT[g]]})")
               for g in (0, 1, 2)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.06, 0.94), ncol=2, fontsize=8.5, handlelength=1.6, columnspacing=1.5)
    fig.suptitle('F2  Along-branch profiles at GT vessel ends (validation; line = median, band = interquartile range)', x=0.01, ha='left', y=0.985,
                 fontsize=11)
    fig.text(0.01, 0.966, 'Per GT tip (volume-border ends excluded): max over the 3^3 voxels around points 0.25 mm apart along its GT branch, then '
             'straight beyond the tip;\npoints within 3 mm of the branch\'s other end left out. Legend: number of tips per group.', fontsize=8,
             color=INK2, va='top')
    fig.supxlabel('arc distance to the GT tip along the GT branch (mm); > 0 = straight beyond the tip along the end tangent', fontsize=9, color=INK2,
                  y=0.03)
    fig.savefig(d / 'F2_profiles.png', dpi=150)
    plt.close(fig)
    nums['F2'] = out


def ecdf(ax, x, color, label, lw=LW):
    x = np.sort(np.asarray(x, float))
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(np.r_[0, x], np.r_[0, y], where='post', color=color, lw=lw, label=label)


# ---------------------------------------------------------------- F3 heat by class
def f3(Z, d, nums):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.4), dpi=150, sharey=True, gridspec_kw=dict(hspace=0.75, wspace=0.1))
    out = {}
    for c, (key, title) in enumerate(DATASETS):
        z = Z[key]
        res = {}
        ax = axes[0, c]
        tm = tipmask(z)
        vis = tm & (z['tip_prob_tip'] >= 0.5)
        fad = tm & (z['tip_prob_tip'] < 0.5)
        jm = ~z['junc_border']
        series = ((z['junc_heat'][jm], BLUE, 'junctions'), (z['tip_heat_tip'][vis], ORANGE, 'tips, centreline prob >= 0.5 at the tip'),
                  (z['tip_heat_tip'][fad], GRAY, 'tips, centreline prob < 0.5 at the tip'))
        for x, col, nm in series:
            ecdf(ax, x, col, f'{nm}: median {np.median(x):.2f} (n {len(x)})')
            res[nm] = dict(n=int(len(x)), quartiles=q3(x), share_ge_node_t=round(float((x >= float(z['node_t'])).mean()), 3))
        # per-volume paired difference of medians (junction - tip), cluster bootstrap over volumes
        pv = sorted(set(z['tip_patient'][tm].tolist()))
        per = [(z['tip_heat_tip'][tm & (z['tip_patient'] == p)], z['junc_heat'][jm & (z['junc_patient'] == p)]) for p in pv]
        diff = lambda gs: float(np.mean([np.median(j) - np.median(t) for t, j in gs]))  # noqa: E731
        res['junction_minus_tip_median_heat_mean_over_volumes'] = dict(point=round(diff(per), 3), ci95=[round(v, 3) for v in boot_volumes(diff, per)],
                                                                      volumes_junction_higher=int(sum(np.median(j) > np.median(t) for t, j in per)), volumes=len(per))
        ax.axvline(float(z['node_t']), color=INK2, lw=0.8)
        ax.text(float(z['node_t']) + 0.01, 0.06, f"node threshold {float(z['node_t']):.2f}", fontsize=7.5, color=INK2, va='bottom')
        ax.set_title(f'{key}  whole volume: fused heat near GT nodes', fontsize=9.5)
        ax.legend(loc='upper left', bbox_to_anchor=(0, -0.17), fontsize=7.5, handlelength=1.4)
        ax.set_xlim(0, 1)
        if c == 0:
            ax.set_ylabel('share of GT nodes with heat <= x')
        ax.set_xlabel('max fused heat within 1 mm of the GT node')
        res['tip_prob_at_tip'] = q3(z['tip_prob_tip'][tm])
        res['tip_share_prob_ge_0.5'] = round(float((z['tip_prob_tip'][tm] >= 0.5).mean()), 3)
        # single windows
        ax = axes[1, c]
        k, fv, h = z['win_kind'], z['win_face_vox'], z['win_heat']
        wb = z['win_border']
        sel = {0: (k == 0) & ~wb & (fv >= 8), 1: (k == 1) & ~wb & (fv >= 8), 2: k == 2}
        for kk, col, nm in ((1, BLUE, 'junctions (>= 8 voxels from every face)'), (0, ORANGE, 'tips (>= 8 voxels from every face)'),
                            (2, AQUA, 'window exits (on the face)')):
            x = h[sel[kk]]
            ecdf(ax, x, col, f'{nm}: median {np.median(x):.2f} (n {len(x)})')
            res[f'window {nm}'] = dict(n=int(len(x)), quartiles=q3(x), share_ge_patch_t=round(float((x >= float(z['patch_t'])).mean()), 3))
        ax.axvline(float(z['patch_t']), color=INK2, lw=0.8)
        ax.text(float(z['patch_t']) + 0.01, 0.06, f"patch node threshold {float(z['patch_t']):.2f}", fontsize=7.5, color=INK2, va='bottom')
        ax.set_title(f'{key}  single 64^3 windows: window heat near GT nodes', fontsize=9.5)
        ax.legend(loc='upper left', bbox_to_anchor=(0, -0.17), fontsize=7.5, handlelength=1.4)
        ax.set_xlim(0, 1)
        if c == 0:
            ax.set_ylabel('share of (window, node) pairs\nwith heat <= x')
        ax.set_xlabel('max flip-averaged single-window heat within 1 mm of the GT node')
        out[key] = res
    fig.suptitle('F3  Node heat by GT node class (validation; volume-border nodes excluded). Curves further right = stronger heat.', x=0.01, ha='left',
                 y=0.995, fontsize=11)
    fig.subplots_adjust(top=0.92)
    fig.savefig(d / 'F3_heat_by_class.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    nums['F3'] = out


# ---------------------------------------------------------------- F4 cropping
EDGES = np.array([0, 1, 2, 4, 8, 12, 16, 24, 32.5])
BIN_LABELS = [f'{a:g}-{b:g}' if b < 32 else f'{a:g}-32' for a, b in zip(EDGES[:-1], EDGES[1:])]


def binned(face, ok, edges=EDGES):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (face >= lo) & (face < hi)
        n, k = int(m.sum()), int(ok[m].sum())
        p, a, b = wilson(k, n)
        rows.append(dict(bin=f'{lo:g}-{hi:g}', n=n, k=k, rate=None if n == 0 else round(p, 3), ci95=None if n == 0 else [round(a, 3), round(b, 3)]))
    return rows


def plot_rate(ax, rows, color, label, dx=0.0):
    xs = np.arange(len(rows)) + dx
    keep = np.array([r['n'] >= 5 for r in rows])
    p = np.array([r['rate'] if k else np.nan for r, k in zip(rows, keep)], float)
    lo = np.array([r['ci95'][0] if k else np.nan for r, k in zip(rows, keep)], float)
    hi = np.array([r['ci95'][1] if k else np.nan for r, k in zip(rows, keep)], float)
    ax.vlines(xs, lo, hi, color=color, lw=LW)
    ax.plot(xs, p, '-', color=color, lw=LW, label=label)
    ax.plot(xs, p, 'o', color=color, ms=5.5, mec='white', mew=1.0)


def count_ticks(ax, rows_t, rows_j):
    ax.set_xticks(range(len(BIN_LABELS)))
    ax.set_xticklabels([f'{b}\n{t["n"]}\n{j["n"]}' for b, t, j in zip(BIN_LABELS, rows_t, rows_j)], fontsize=7.5)
    ax.text(-0.02, -0.035, 'voxels\nn tips\nn junctions', transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color=INK2, linespacing=1.2)


def f4(Z, d, nums):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=150, sharey=True, gridspec_kw=dict(hspace=0.62, wspace=0.24))
    out = {}
    series = ((1, BLUE, 'junctions', 0.12), (0, ORANGE, 'real tips', 0.0), (2, AQUA, 'window exits', -0.12))
    for c, (key, title) in enumerate(DATASETS):
        z = Z[key]
        res = {}
        ax = axes[0, c]
        pc, pf, ok, vb = z['patch_class'], z['patch_face'], z['patch_found'], z['patch_volume_border']
        for kk, col, nm, dx in series:
            m = (pc == kk) & ~vb
            rows = binned(pf[m], ok[m])
            plot_rate(ax, rows, col, nm, dx)
            res[f'patches {nm}'] = rows
            res[f'patches {nm} overall'] = dict(n=int(m.sum()), recall=round(float(ok[m].mean()), 3))
            res[f'patches {nm} volume-border excluded'] = int(((pc == kk) & vb).sum())
        count_ticks(ax, res['patches real tips'], res['patches junctions'])
        ax.set_title(f'{key}  validation patches: patch decoding at node {float(z["patch_t"]):.2f}', fontsize=9.5)
        ax.set_xlabel('GT node distance to the nearest patch face', labelpad=4)
        if c == 0:
            ax.set_ylabel('recall (one-to-one within 2 mm)')
        ax = axes[1, c]
        k, fv, det, wb = z['win_kind'], z['win_face_vox'], z['win_detected'], z['win_border']
        for kk, col, nm, dx in series:
            m = (k == kk) & ~wb
            rows = binned(fv[m], det[m])
            plot_rate(ax, rows, col, nm, dx)
            res[f'windows {nm}'] = rows
        count_ticks(ax, res['windows real tips'], res['windows junctions'])
        ax.set_title(f'{key}  fusion windows: window peak >= {float(z["patch_t"]):.2f} within 2 mm', fontsize=9.5)
        ax.set_xlabel('GT node distance to the nearest window face', labelpad=4)
        if c == 0:
            ax.set_ylabel('detection rate (any peak within 2 mm)')
        out[key] = res
    for ax in axes.ravel():
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-0.5, len(EDGES) - 1.5)
    handles = [Line2D([], [], color=col, lw=2, marker='o', ms=5.5, mec='white', label=nm) for _, col, nm, _ in series]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.06, 0.955), ncol=3, fontsize=8.5)
    fig.suptitle('F4  Cropping test: node recall vs distance to the window face (validation; bars = Wilson 95% intervals; bins with n < 5 not drawn;'
                 '\n      GT nodes < 3 voxels from a volume face excluded; exits lie on the face by definition)', x=0.01, ha='left', y=0.995, fontsize=10.5)
    fig.subplots_adjust(top=0.86, bottom=0.1)
    fig.savefig(d / 'F4_recall_vs_face_distance.png', dpi=150)
    plt.close(fig)
    nums['F4'] = out


def f4b(Z, d, nums):
    """Same GT node seen by several windows: window heat vs the node's distance to that window's face."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=150, sharey=True, gridspec_kw=dict(wspace=0.08))
    out = {}
    for c, (key, title) in enumerate(DATASETS):
        z = Z[key]
        ax = axes[c]
        k, fv, h, wb, node, pat = z['win_kind'], z['win_face_vox'], z['win_heat'], z['win_border'], z['win_node'], z['win_patient']
        res = {}
        txt = []
        for kk, col, nm, dx in ((1, BLUE, 'junctions', 0.1), (0, ORANGE, 'real tips', -0.1)):
            m = (k == kk) & ~wb
            xs, med, lo, hi, by = [], [], [], [], {}
            for i, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
                mm = m & (fv >= a) & (fv < b)
                if mm.sum() < 5:
                    continue
                xs.append(i + dx)
                med.append(np.median(h[mm]))
                lo.append(np.percentile(h[mm], 25))
                hi.append(np.percentile(h[mm], 75))
                by[BIN_LABELS[i]] = dict(median=round(float(med[-1]), 3), iqr=[round(float(lo[-1]), 3), round(float(hi[-1]), 3)], n=int(mm.sum()))
            ax.vlines(xs, lo, hi, color=col, lw=LW, alpha=0.45)
            ax.plot(xs, med, '-o', color=col, lw=LW, ms=5.5, mec='white', mew=1.0, label=f'{nm}: median, bar = interquartile range')
            # within-node pairing: most central minus most peripheral window of the same node (nodes seen by >= 2 windows, faces >= 8 voxels apart)
            key_ = pat[m].astype(np.int64) * 10 ** 7 + node[m]
            order = np.lexsort((fv[m], key_))
            ks, fs, hs = key_[order], fv[m][order], h[m][order]
            first = np.r_[True, ks[1:] != ks[:-1]]
            last = np.r_[ks[1:] != ks[:-1], True]
            spread = fs[last] - fs[first]
            dif = hs[last] - hs[first]
            vol = ks[first] // 10 ** 7
            use = spread >= 8
            per = [dif[use & (vol == p)] for p in sorted(set(vol[use].tolist()))]
            stat = lambda gs: float(np.median(np.concatenate(gs))) if sum(len(g) for g in gs) else np.nan  # noqa: E731
            pair = dict(nodes=int(use.sum()), volumes=len(per))
            if use.any():
                pair.update(median=round(float(np.median(dif[use])), 3), ci95_volume_bootstrap=[round(v, 3) for v in boot_volumes(stat, per)],
                            share_positive=round(float((dif[use] > 0).mean()), 3), median_face_gap_vox=round(float(np.median(spread[use])), 1),
                            median_heat_peripheral=round(float(np.median(hs[first][use])), 3), median_heat_central=round(float(np.median(hs[last][use])), 3))
                ci = pair['ci95_volume_bootstrap']
                txt.append(f"{nm}: {pair['median']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], n {pair['nodes']} nodes")
            res[nm] = dict(by_bin=by, paired_central_minus_peripheral=pair)
        ax.axhline(float(z['patch_t']), color=INK2, lw=0.8, label=f"patch node threshold {float(z['patch_t']):.2f}")
        ax.set_xticks(range(len(EDGES) - 1))
        ax.set_xticklabels(BIN_LABELS, fontsize=7.5)
        ax.set_xlim(-0.5, len(EDGES) - 1.5)
        ax.set_ylim(0, 1)
        ax.set_xlabel('GT node distance to the nearest face of that window (voxels)')
        if c == 0:
            ax.set_ylabel('window heat within 1 mm of the GT node')
        ax.set_title(f'{key}  every (fusion window, GT node) pair', fontsize=9.5)
        ax.legend(loc='upper left', fontsize=7.5)
        ax.text(0, -0.2, 'Same node: its most central minus its most peripheral window\n(faces >= 8 voxels apart); median heat difference '
                '[95% volume bootstrap]\n' + '\n'.join(txt), transform=ax.transAxes, fontsize=7.5, color=INK2, va='top')
        out[key] = res
    fig.suptitle('F4b  Same GT nodes, different windows: does a tip get more heat when it sits deeper inside the window? (validation; volume-border '
                 'nodes excluded)', x=0.01, ha='left', y=0.99, fontsize=10.5)
    fig.subplots_adjust(top=0.88, bottom=0.33)
    fig.savefig(d / 'F4b_window_heat_vs_face_distance.png', dpi=150)
    plt.close(fig)
    nums['F4b'] = out


# ---------------------------------------------------------------- F5 error geometry
def f5(Z, d, nums):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4), dpi=150, sharex=True, sharey=True, gridspec_kw=dict(hspace=0.22, wspace=0.08))
    out = {}
    th = np.linspace(0, np.pi, 100)
    for c, (key, title) in enumerate(DATASETS):
        z = Z[key]
        res = {}
        for r, (g, nm) in enumerate(((1, 'group b, drawn but end short'), (2, 'group c, undrawn but covered by the map'))):
            ax = axes[r, c]
            m = tipmask(z, g)
            al, la = z['tip_near_along'][m], z['tip_near_lateral'][m]
            out_of = ((al < -15) | (al > 5) | (la > 10)).mean()
            ax.scatter(np.clip(al, -15, 5), np.clip(la, 0, 10), s=14, color=GCOL[g], alpha=0.45, edgecolors='white', linewidths=0.5)
            ax.plot(2 * np.cos(th), 2 * np.sin(th), color=INK, lw=0.9)
            ax.text(0, 2.15, '2 mm', fontsize=7.5, color=INK, ha='center', va='bottom')
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_title(f'{key}  {nm} (n {int(m.sum())})', fontsize=9.5)
            ax.text(0.99, 0.97, f'median along {np.median(al):.1f} mm, lateral {np.median(la):.1f} mm\n{100 * out_of:.0f}% beyond the axes, drawn on '
                    f'their edge', transform=ax.transAxes, fontsize=7.5, color=INK2, va='top', ha='right',
                    bbox=dict(boxstyle='square,pad=0.25', fc='white', ec='none', alpha=0.85))
            ax.set_xlim(-15.3, 5.3)
            ax.set_ylim(-0.2, 11.6)
            ax.set_yticks(range(0, 11, 2))
            if r == 1:
                ax.set_xlabel('along the GT branch from the tip (mm; < 0 = inside the vessel)')
            if c == 0:
                ax.set_ylabel('lateral distance to the branch (mm)')
            res[GSHORT[g]] = dict(n=int(m.sum()), along=q3(al), lateral=q3(la), euclid=q3(z['tip_near_dist'][m]),
                                  share_lateral_gt_abs_along=round(float((la > np.abs(al)).mean()), 3), share_inside=round(float((al < 0).mean()), 3),
                                  share_outside_axes=round(float(out_of), 3),
                                  near_degree={int(a): int(b) for a, b in zip(*np.unique(z['tip_near_deg'][m], return_counts=True))})
            if g == 1:
                res['b short end itself'] = dict(along=q3(z['tip_short_along'][m]), lateral=q3(z['tip_short_lateral'][m]),
                                                 nearest_is_short_end=round(float(np.isclose(z['tip_short_along'][m], al).mean()), 3))
        out[key] = res
    fig.suptitle('F5  Where is the nearest predicted node of a missed vessel end? Along vs across the GT branch (validation; volume-border ends '
                 'excluded)', x=0.01, ha='left', y=0.995, fontsize=10.5)
    fig.subplots_adjust(top=0.9)
    fig.savefig(d / 'F5_error_geometry.png', dpi=150)
    plt.close(fig)
    nums['F5'] = out


def counts(Z, nums):
    out = {}
    for key, _ in DATASETS:
        z = Z[key]
        nb = ~z['tip_border']
        out[key] = dict(volumes=int(len(z['patients'])), gt_tips=int(len(nb)), volume_border_tips_excluded=int((~nb).sum()),
                        groups={n: int(((z['tip_group'] == i) & nb).sum()) for i, n in enumerate(('a found', 'b end short', 'c undrawn seen', 'o other'))},
                        tip_recall_non_border=round(float(((z['tip_group'] == 0) & nb).sum() / nb.sum()), 3),
                        junctions=int((~z['junc_border']).sum()), junction_recall=round(float(z['junc_found'][~z['junc_border']].mean()), 3),
                        short_end_within_2mm_not_in_b=int((np.isfinite(z['tip_shortfall']) & (z['tip_group'] != 1) & nb).sum()),
                        node_t=float(z['node_t']), edge_t=float(z['edge_t']), patch_t=float(z['patch_t']),
                        image_prob_at_tip={GSHORT[g]: dict(prob=q3(z['tip_prob_tip'][tipmask(z, g)]), image=q3(z['tip_image_tip'][tipmask(z, g)]),
                                                          heat=q3(z['tip_heat_tip'][tipmask(z, g)])) for g in (0, 1, 2)})
    nums['counts'] = out


def extra(Z, nums):
    """Per-tip heat-peak position along the branch (window -8 ... +2 mm) and above-threshold heat at missed tips."""
    out = {}
    for key, _ in DATASETS:
        z = Z[key]
        s = z['sgrid']
        w = (s >= -8) & (s <= 2)
        H = z['tip_profile'][:, 0].astype(float)[:, w]
        sw = s[w]
        res = {}
        for g in (0, 1, 2):
            m = tipmask(z, g)
            h = H[m]
            ok = np.isfinite(h).sum(1) >= 20
            pk = np.array([sw[np.nanargmax(r)] for r in h[ok]])
            res[GSHORT[g]] = dict(n=int(ok.sum()), peak_position_mm=q3(pk), share_peak_inside_2_to_5mm=round(float(((pk <= -2) & (pk >= -5)).mean()), 3),
                                  share_peak_within_1mm_of_tip=round(float((np.abs(pk) <= 1).mean()), 3))
        t = float(z['node_t'])
        nb = ~z['tip_border']
        vis = nb & (z['tip_prob_tip'] >= 0.5)
        hot = nb & (z['tip_heat_tip'] >= t)
        found = z['tip_group'] == 0
        res['recall_visible_tips'] = round(float(found[vis].mean()), 3)
        res['recall_faded_tips'] = round(float(found[nb & ~vis].mean()), 3)
        res['tips_heat_ge_node_t_within_1mm'] = dict(n=int(hot.sum()), share_of_tips=round(float(hot[nb].mean()), 3), found=round(float(found[hot].mean()), 3))
        out[key] = res
    nums['extra'] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', type=Path, required=True)
    ap.add_argument('--only', nargs='*')
    a = ap.parse_args()
    Z = load(a.dir)
    nums = {}
    counts(Z, nums)
    extra(Z, nums)
    for nm, fn in (('F1', f1), ('F2', f2), ('F3', f3), ('F4', f4), ('F4b', f4b), ('F5', f5)):
        if not a.only or nm in a.only:
            fn(Z, a.dir, nums)
    path = a.dir / 'numbers.json'
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(nums)
    path.write_text(json.dumps(old, indent=1) + '\n')
    print(json.dumps(nums['counts'], indent=1))


if __name__ == '__main__':
    main()
