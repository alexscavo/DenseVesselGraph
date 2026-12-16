#!/usr/bin/env python3
"""Radius error of the joint radius head on a whole-volume decode (16 Dec 2026, audit fix).

One implementation for every readout that reports radius_mae_mm (t1_ixi_eval_20261211, t2pilot_gate_20261210,
bidir_compare_20261212, t3_aug_eval_20261212, option_a_eval_20261213). Before, each script had its own copy that
read the radius at the nearest of the 64 raw curve samples (> 1 mm apart on long edges) and returned only the error,
so the mean could improve when thick vessels were missed. Changes:
  - kept edges = P(edge) >= e, traced, and i != j (self-pairs excluded);
  - each kept curve is sampled at uniform arc-length steps (step mm); the predicted radius at a sample is interpolated
    by arc-length fraction from the radius profile. Training ties radius sample k to sample k of the uncompressed
    predicted curve (dense_graph_traced_20261030.radius_term); that curve is a spline along a path resampled
    uniformly by arc length, so sample k sits near arc fraction k / 63. Compressed curves (compress_curves) are refit
    to arc-length samples, so after compression index k no longer matches; the arc fraction does, approximately;
  - a GT sample is scored if it lies within max(1.5 mm, r) of a kept curve (unchanged rule);
  - radius_row also returns the number of GT samples per radius bin, so coverage (scored / all GT samples) is reported
    next to the error.
Unchanged: the GT samples and their radii (each script's own GT: raw GT samples, native mask EDT ridge on IXI-like
data, GT radii on PARSE). The 2 mm simplified GT carries no radii; it differs from the raw GT by < 2 mm spurs only.
Copies before: experiments/audit_fixes_20261216/code_before/.
"""
import numpy as np
from scipy.spatial import cKDTree

STEP_MM = 0.25


def curve_samples(curves_mm, radius_mm, step=STEP_MM):
    """(points (m, 3), radii (m,)) at uniform arc-length steps <= step along every curve, radius by arc fraction."""
    pts, rads = [], []
    for c, rr in zip(curves_mm, radius_mm):
        c = np.asarray(c, float)
        rr = np.asarray(rr, float)
        seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
        cum = np.r_[0., np.cumsum(seg)]
        if cum[-1] <= 0:
            pts.append(c[:1])
            rads.append(rr[:1])
            continue
        s = np.linspace(0, cum[-1], max(2, int(np.ceil(cum[-1] / step)) + 1))
        pts.append(np.stack([np.interp(s, cum, c[:, k]) for k in range(3)], 1))
        rads.append(np.interp(s / cum[-1], np.linspace(0, 1, len(rr)), rr))
    if not pts:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(pts), np.concatenate(rads)


def radius_errors(res, e, q, r, step=STEP_MM):
    """|predicted - GT| radius (mm) per GT sample q (n, 3) with radius r (n,); NaN where no kept curve is within
    max(1.5 mm, r). res = one decode['per_threshold'][t] entry; e = edge threshold."""
    rad_err = np.full(len(q), np.nan)
    if 'radius_mm' not in res or not len(q) or not len(res['scores']):
        return rad_err
    pairs = np.asarray(res['pairs']).reshape(-1, 2)
    keep = (np.asarray(res['scores']) >= e) & np.asarray(res['traced']).astype(bool) & (pairs[:, 0] != pairs[:, 1])
    if not keep.any():
        return rad_err
    cp, rp = curve_samples(np.asarray(res['curves_mm'])[keep], np.asarray(res['radius_mm'])[keep], step)
    dk, jk = cKDTree(cp).query(q)
    near = dk <= np.maximum(1.5, r)
    rad_err[near] = np.abs(rp[jk[near]] - r[near])
    return rad_err


def radius_row(rad_err, rbin, nbins):
    """Per-volume sums: error sum, scored samples, all GT samples, and per bin [error sum, scored, all]."""
    ok = np.isfinite(rad_err)
    return dict(
        radius_err_sum=float(rad_err[ok].sum()),
        radius_n=int(ok.sum()),
        radius_gt_n=int(len(rad_err)),
        radius_bins=[[float(rad_err[ok & (rbin == b)].sum()), int((ok & (rbin == b)).sum()), int((rbin == b).sum())]
                     for b in range(nbins)],
    )


def pooled_bins(rows, edges):
    """{'lo-hi': dict(mae_mm, coverage, scored_n, gt_n)} pooled over volumes (rows with radius_row's radius_bins)."""
    out = {}
    for b in range(len(edges) - 1):
        s = sum(x['radius_bins'][b][0] for x in rows)
        n = sum(x['radius_bins'][b][1] for x in rows)
        tot = sum(x['radius_bins'][b][2] for x in rows if len(x['radius_bins'][b]) > 2)
        out[f'{edges[b]:g}-{edges[b + 1]:g}'] = dict(mae_mm=s / n if n else None, coverage=n / tot if tot else None,
                                                    scored_n=n, gt_n=tot)
    return out
