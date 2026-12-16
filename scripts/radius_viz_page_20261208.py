#!/usr/bin/env python3
"""Build the radius-head v0 visualisation page (8 Dec 2026) from the dumps of scripts/radius_viz_data_20261208.py, the
head's evaluation (radius_eval.json, rows_val.npz). Light (numpy only); runs on a login node.
usage: radius_viz_page_20261208.py [--meta experiments/radius_v0_20261208/viz/radius_viz_meta.json] [--out ...html]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208/v0_k6_r1208')
VIZ = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208/viz')
BINS = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf])
BIN_NAMES = ['<1', '1–2', '2–3', '3–5', '5–8', '≥8']


def rnd(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_diff(err_a, w_a, err_b, w_b, patients, rng, n=2000):
    """patient-paired bootstrap of MAE_a - MAE_b (per-edge sums)."""
    pats = sorted(set(patients))
    pa = np.array([[err_a[patients == p].sum(), w_a[patients == p].sum()] for p in pats])
    pb = np.array([[err_b[patients == p].sum(), w_b[patients == p].sum()] for p in pats])
    diff = pa[:, 0].sum() / pa[:, 1].sum() - pb[:, 0].sum() / pb[:, 1].sum()
    draws = []
    for _ in range(n):
        i = rng.integers(0, len(pats), len(pats))
        draws.append(pa[i, 0].sum() / pa[i, 1].sum() - pb[i, 0].sum() / pb[i, 1].sum())
    worse = int(sum(pa[j, 0] / pa[j, 1] > pb[j, 0] / pb[j, 1] for j in range(len(pats))))
    return float(diff), [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], worse, len(pats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--meta', type=Path, default=ROOT / 'experiments/radius_v0_20261208/viz/radius_viz_meta.json')
    p.add_argument('--edges', type=Path, default=VIZ / 'radius_viz_edges.npz')
    p.add_argument('--out', type=Path, default=ROOT / 'experiments/radius_v0_20261208/viz/radius_v0_page_20261208.html')
    a = p.parse_args()
    meta = json.loads(a.meta.read_text())
    ev = json.loads((RUN / 'radius_eval.json').read_text())
    rows = np.load(RUN / 'rows_val.npz')
    z = np.load(a.edges)
    rng = np.random.default_rng(0)
    data = dict(bin_names=BIN_NAMES)

    # ---- headline (radius_eval.json, validation, GT-node edges)
    v = ev['val']['gt']
    preds = ['head', 'head_edge_mean', 'constant', 'gt_k1', 'gt_k6']
    data['headline'] = {k: dict(mae=v[k]['mae_mm'], rel=v[k]['rel'], mae_bin=v[k]['mae_mm_by_bin'], rel_bin=v[k]['rel_by_bin']) for k in preds}
    data['headline_meta'] = dict(edges=v['edges'], coverage=v['coverage_of_gt_length'], patients=v['patients'], patches=ev['val']['patches'],
                                 length_share=v['length_share_by_bin'], paired=v['paired'], log_bias=v['head']['log_bias'],
                                 const_mm=ev['constant_mm'], pred=dict(head=ev['val']['pred']['head']['mae_mm'], cov=ev['val']['pred']['coverage_of_gt_length'],
                                                                         const=ev['val']['pred']['constant']['mae_mm']))

    # ---- 1a: example edges (rows_val, GT source)
    gt = rows['source'] == 'gt'
    key = {(s, int(e)): i for i, (s, e) in enumerate(zip(rows['sample'], rows['edge'])) if gt[i]}
    ex = []
    for e in meta['examples']:
        i = key[(e['sample'], e['edge'])]
        L = float(rows['length_mm'][i])
        ex.append(dict(bin=e['bin'], sample=e['sample'], edge=e['edge'], length=L, candidates=e['candidates'], median_gt=e['median_gt_mm'],
                       mae=e['head_mae_mm'], s=rnd(np.linspace(0, L, 64), 3), gt=rnd(rows['gt'][i], 3), head=rnd(rows['head'][i], 3),
                       mean=float(rows['head_mean'][i][0])))
    data['examples'] = ex

    # ---- 1b: length-weighted 2D histogram, head at guide points vs GT (log10 mm)
    G = rows['gt'][gt].astype(float).ravel()
    H = rows['head'][gt].astype(float).ravel()
    W = np.repeat(rows['length_mm'][gt] / 64.0, 64)
    edges_ = np.linspace(np.log10(0.3), np.log10(20.0), 37)
    h2, _, _ = np.histogram2d(np.log10(np.clip(G, 0.3, 19.99)), np.log10(np.clip(H, 0.3, 19.99)), bins=[edges_, edges_], weights=W)
    data['hist'] = dict(edges=rnd(edges_), share=rnd(h2 / W.sum(), 6), total_mm=float(W.sum()),
                        clipped=float(W[(G < 0.3) | (G >= 20) | (H < 0.3) | (H >= 20)].sum() / W.sum()))
    # median head per GT bin of the histogram rows (length-weighted median of head in each GT log bin)
    med = []
    gi = np.digitize(np.log10(np.clip(G, 0.3, 19.99)), edges_) - 1
    for j in range(len(edges_) - 1):
        sel = gi == j
        if W[sel].sum() < 0.002 * W.sum():
            med.append(None)
            continue
        o = np.argsort(H[sel])
        cw = np.cumsum(W[sel][o])
        q = [float(H[sel][o][np.searchsorted(cw, f * cw[-1])]) for f in (0.25, 0.5, 0.75)]
        med.append(dict(x=float(10 ** ((edges_[j] + edges_[j + 1]) / 2)), q=rnd(q, 3), share=float(W[sel].sum() / W.sum())))
    data['hist']['quart'] = med

    # ---- 1c: patches drawn (tubes)
    data['patches'] = {s: dict(mip=np.round(np.asarray(pp['mip_hw']), 3).tolist(), vox=pp['vox_mm'],
                               edges=[dict(edge=e['edge'], c=rnd(e['curve_vox'], 2), r=rnd(e['r_mm'], 3), g=rnd(e['guide_vox'], 2), gr=rnd(e['guide_r_mm'], 3),
                                           hg=rnd(e['head_at_guides_mm'], 3)) for e in pp['edges']])
                       for s, pp in meta['patches_out'].items()}
    data['patch_rule'] = [dict(sample=e['sample'], bin=e['bin']) for e in meta['examples'] if e['bin'] in (3, 5)]

    # ---- 2: attribution and ablations (viz npz)
    n = len(z['edge'])
    gmed = z['gt_median_mm']
    b = np.digitize(gmed, BINS[1:-1])
    pats = z['patient']
    vox = z['vox_mm']
    offs = np.array(meta['corridor_offsets_vox'])
    dcell = np.sqrt(offs[:, None] ** 2 + offs[None] ** 2)
    xs = z['xs_abs'] / np.maximum(z['xs_abs'].sum((1, 2), keepdims=True), 1e-12)
    al = z['along_abs'] / np.maximum(z['along_abs'].sum(1, keepdims=True), 1e-12)
    ca = z['ctrl_along_abs'] / np.maximum(z['ctrl_along_abs'].sum(2, keepdims=True), 1e-12)
    rings = np.unique(np.round(dcell, 3))
    att = dict(n_edges=int(n), per_bin=[], offsets_mm=rnd(offs * np.median(vox), 3), vox_mm=dict(median=float(np.median(vox)), min=float(vox.min()), max=float(vox.max())),
               rings_mm=rnd(rings * np.median(vox), 3))
    for k in range(6):
        sel = b == k
        if not sel.any():
            att['per_bin'].append(None)
            continue
        cum = [float(xs[sel][:, dcell <= r + 1e-3].sum(1).mean()) for r in rings]
        att['per_bin'].append(dict(n=int(sel.sum()), patients=len(set(pats[sel])), map=rnd(xs[sel].mean(0), 5), along=rnd(al[sel].mean(0), 5),
                                   cum=rnd(cum, 4), gt_median=float(np.median(gmed[sel])),
                                   ctrl=rnd(ca[sel].mean(0), 5)))
    att['uniform_cum'] = rnd([float((dcell <= r + 1e-3).mean()) for r in rings], 4)
    att['ctrl_all'] = rnd(ca.mean(0), 5)
    att['greville'] = meta['greville']
    # share of each x block in the x-level gradient x input (|.| summed per block, normalised per edge)
    blk = np.abs(z['gxi_x_block'])
    att['x_block_abs_share'] = rnd((blk / np.maximum(blk.sum(1, keepdims=True), 1e-12)).mean(0), 4)
    att['blocks'] = meta['blocks']
    att['block_widths'] = meta['block_widths']
    data['att'] = att

    def mae(arr, bins=None):
        e_, w_ = (arr[:, :, 0].sum(1), arr[:, :, 1].sum(1)) if bins is None else (arr[:, bins, 0], arr[:, bins, 1])
        return e_, w_

    full = z['abl_full']
    abl = dict(variants=meta['variants'], rows=[])
    for vname in meta['variants']:
        arr = z['abl_' + vname]
        e_, w_ = mae(arr)
        ef, wf = mae(full)
        row = dict(name=vname, mae=float(e_.sum() / w_.sum()))
        if vname != 'full':
            d, ci, worse, npat = boot_diff(e_, w_, ef, wf, pats, rng)
            row.update(diff=d, ci=ci, patients_worse=worse, patients=npat)
        row['mae_bin'] = [float(arr[:, j, 0].sum() / max(arr[:, j, 1].sum(), 1e-12)) for j in range(6)]
        row['w_bin'] = [float(arr[:, j, 1].sum()) for j in range(6)]
        abl['rows'].append(row)
    abl['rhos_mm'] = rnd(np.array(meta['rhos_vox']) * np.median(vox), 3)
    data['abl'] = abl

    # ---- widths (iii)
    lg = np.log(gmed)
    keep = z['length_mm'] >= 0
    data['widths'] = dict(gt=rnd(gmed, 3), head=rnd(z['head_mean_mm'], 3), prob=rnd(z['w_prob_mm'], 3), img=rnd(z['w_img_mm'], 3),
                          length=rnd(z['length_mm'], 2),
                          rho=dict(head=spearman(lg, z['head_mean_mm']), prob=spearman(lg, z['w_prob_mm']), img=spearman(lg, z['w_img_mm']),
                                   head_vs_prob=spearman(z['head_mean_mm'], z['w_prob_mm']), head_vs_img=spearman(z['head_mean_mm'], z['w_img_mm'])),
                          ceil_prob=float((z['w_prob_mm'] >= 12 * vox - 1e-6).mean()), ceil_img=float((z['w_img_mm'] >= 12 * vox - 1e-6).mean()),
                          zero_img=float((z['w_img_mm'] <= 0).mean()), zero_prob=float((z['w_prob_mm'] <= 0).mean()))

    # ---- 3: worked examples (controls, basis, r(t), GT at nearest curve sample)
    basis = np.array(meta['basis'])
    wk = {}
    for k, eo in meta['examples_out'].items():
        c = np.array(eo['curve_vox'])
        g = np.array(eo['guide_vox'])
        idx = np.argmin(((g[:, None] - c[None]) ** 2).sum(-1), 1)
        wk[k] = dict(sample=eo['sample'], edge=eo['edge'], controls=rnd(eo['controls'], 5), vox=eo['vox_mm'], length=eo['length_mm'],
                     gt_t=rnd(idx / 63.0, 4), gt_r=rnd(eo['guide_r_mm'], 3), c=rnd(c, 2), g=rnd(g, 2),
                     check=float(np.abs(basis @ np.array(eo['controls']) - np.array(eo['log_r_vox'])).max()))
    data['worked'] = wk
    data['basis'] = rnd(basis, 5)
    data['greville'] = meta['greville']
    data['checks'] = meta['checks']
    data['subset'] = dict(patches=len(meta['ids']), strata=meta['strata_sizes'], n_per=meta['n_per'], edges=int(n), patients=len(set(pats)),
                          seconds=meta['seconds'])
    html = TEMPLATE.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    a.out.write_text(html)
    (a.out.parent / 'radius_v0_page_data_20261208.json').write_text(json.dumps(data, separators=(',', ':')))
    print(a.out, len(html) // 1024, 'KiB')
    print(json.dumps(dict(abl=[(r['name'], round(r['mae'], 4), round(r.get('diff', 0), 4), r.get('ci'), r.get('patients_worse')) for r in abl['rows']],
                          x_block_share=att['x_block_abs_share'], rho=data['widths']['rho'], checks=meta['checks'],
                          cum_by_bin=[(BIN_NAMES[k], pb['n'], pb['gt_median'], pb['cum']) for k, pb in enumerate(att['per_bin']) if pb],
                          rings_mm=att['rings_mm'], worked_check={k: v['check'] for k, v in wk.items()},
                          widths_ceiling=(data['widths']['ceil_prob'], data['widths']['ceil_img'], data['widths']['zero_img'])), indent=1))


TEMPLATE_PATH = ROOT / 'experiments/radius_v0_20261208/viz/radius_v0_page_template_20261208.html'
TEMPLATE = TEMPLATE_PATH.read_text() if TEMPLATE_PATH.exists() else ''

if __name__ == '__main__':
    main()
