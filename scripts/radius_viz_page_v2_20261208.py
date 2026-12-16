#!/usr/bin/env python3
"""Build page v2 of the radius-head v0 visualisation (8 Dec 2026): v1 content (radius_v0_page_data_20261208.json, built
by scripts/radius_viz_page_20261208.py) + where-it-looks data (scripts/radius_viz_where_20261208.py). numpy only.
The template uses {{name}} placeholders for numbers; every placeholder must be filled.
usage: radius_viz_page_v2_20261208.py [--smoke]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / 'experiments/radius_v0_20261208/viz'
SCR = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208/viz')
BINS = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf])
BIN_NAMES = ['<1', '1–2', '2–3', '3–5', '5–8', '≥8']


def rnd(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float('nan')


def boot(err_a, w_a, err_b, w_b, pats, rng, n=2000):
    P = sorted(set(pats))
    pa = np.array([[err_a[pats == p].sum(), w_a[pats == p].sum()] for p in P])
    pb = np.array([[err_b[pats == p].sum(), w_b[pats == p].sum()] for p in P])
    diff = pa[:, 0].sum() / pa[:, 1].sum() - pb[:, 0].sum() / pb[:, 1].sum()
    dr = []
    for _ in range(n):
        i = rng.integers(0, len(P), len(P))
        dr.append(pa[i, 0].sum() / pa[i, 1].sum() - pb[i, 0].sum() / pb[i, 1].sum())
    worse = int(sum(pa[j, 0] / pa[j, 1] > pb[j, 0] / pb[j, 1] for j in range(len(P))))
    return float(diff), [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))], worse, len(P)


def half_width(prof, radii):
    """first radius where (f - f_outer) / (f_centre - f_outer) < 0.5; nan if the centre-outer contrast is ~0."""
    f0, fb = prof[..., 0], prof[..., -1]
    den = f0 - fb
    z = (prof - fb[..., None]) / np.where(np.abs(den) < 1e-6, np.nan, den)[..., None]
    below = z < 0.5
    below[..., -1] = True
    hw = radii[below.argmax(-1)]
    return np.where(np.isfinite(den) & (np.abs(den) >= 1e-6), hw, np.nan)


def assemble_template():
    """v1 template (with its claude:search meta tag) + the v2 parts file (title, CSS, body, extra JS)."""
    v1 = (VIZ / 'radius_v0_page_template_20261208.html').read_text()
    parts = (VIZ / 'radius_v0_page_v2_parts_20261208.html').read_text()
    sec = dict(re.findall(r'<!--(TITLE|CSS|BODY|JS)-->\n(.*?)(?=\n<!--(?:TITLE|CSS|BODY|JS)-->|\Z)', parts, re.S))
    assert set(sec) == {'TITLE', 'CSS', 'BODY', 'JS'}, sec.keys()
    assert 'claude:search' in v1 and '{{' not in v1
    out = re.sub(r'<title>.*?</title>', sec['TITLE'].strip(), v1, count=1, flags=re.S)
    out = out.replace('</style>', sec['CSS'] + '\n</style>', 1)
    i, j = out.index('<main>') + len('<main>'), out.index('</main>')
    out = out[:i] + '\n' + sec['BODY'] + '\n' + out[j:]
    assert out.count('const DATA = /*DATA*/null;') == 1
    out = out.replace('const DATA = /*DATA*/null;', 'const RAW = /*DATA*/null;\nconst DATA = RAW.v1;')
    k = out.index('function render() {')
    out = out[:k] + sec['JS'] + '\n' + out[k:]
    a_ = 'checks(); }'
    assert out.count(a_) == 1
    out = out.replace(a_, 'checks(); checks2(); exPick(); renderEx(); w3(); w4(); f1(); f2(); f3(); f5(); }')
    return out


def compute(sfx=''):
    """All page data and the {{placeholder}} numbers (also used by page v3)."""
    v1 = json.loads((VIZ / 'radius_v0_page_data_20261208.json').read_text())
    meta = json.loads((SCR / f'radius_where_meta{sfx}.json').read_text())  # 10.8 MB, kept on SCRATCH
    z = np.load(SCR / f'radius_where_edges{sfx}.npz')
    rng = np.random.default_rng(0)
    N = {}  # numbers for the {{placeholders}}
    data = dict(v1=v1)
    gmed = z['gt_median_mm']
    b = np.digitize(gmed, BINS[1:-1])
    pats = z['patient']
    n = len(gmed)
    C = meta['n_params']['feature_channels']
    radii_vox = np.array(meta['radii_vox'])
    vox = 0.5
    N.update(edges=f'{n:,}', patients=len(set(pats)), patches=len(set(z['sample'])), params_model=f"{meta['n_params']['frozen_model'] / 1e6:.1f}",
             params_head=f"{meta['n_params']['head'] / 1e6:.2f}", channels=C)

    # ---- image-space saliency vs distance
    de = np.array(meta['dist_edges_vox'])
    cum = lambda S: np.cumsum(S, 1)
    sal = {}
    for name, key in (('real', 'sal_dist_share'), ('rand_last', 'sal_dist_share_rand_last'), ('rand_all', 'sal_dist_share_rand_all')):
        S = z[key]
        sal[name] = dict(all=rnd(cum(S).mean(0)), bins=[rnd(cum(S[b == k]).mean(0)) if (b == k).any() else None for k in range(6)])
    edges_mm = (de[1:] * vox).tolist()  # upper edge of each distance bin
    edges_mm[-1] = None
    S = cum(z['sal_dist_share'])
    i12 = list(de[1:]).index(12)
    i4 = list(de[1:]).index(4)
    N.update(sal_in_corr=f"{100 * S[:, i12].mean():.0f}%", sal_out_corr=f"{100 * (1 - S[:, i12].mean()):.0f}%",
             sal_in_2mm=f"{100 * S[:, i4].mean():.0f}%",
             sal_in_corr_thin=f"{100 * S[b == 0, i12].mean():.0f}%", sal_in_corr_thick=f"{100 * S[b == 5, i12].mean():.0f}%" if (b == 5).any() else '–',
             sal_in_2mm_thin=f"{100 * S[b == 0, i4].mean():.0f}%", sal_in_2mm_thick=f"{100 * S[b == 5, i4].mean():.0f}%" if (b == 5).any() else '–')
    for nm in ('rand_last', 'rand_all'):
        Sr = cum(z['sal_dist_share_' + nm])
        N[f'sal_in_corr_{nm}'] = f"{100 * Sr[:, i12].mean():.0f}%"
        N[f'sal_in_2mm_{nm}'] = f"{100 * Sr[:, i4].mean():.0f}%"
    rho = {}
    for nm in ('rand_last', 'rand_all'):
        r = z['rho_' + nm]
        rm = z['rho_mip_' + nm]
        h, _ = np.histogram(r, bins=np.linspace(-1, 1, 41))
        rho[nm] = dict(hist=h.tolist(), median=float(np.median(r)), q=rnd(np.percentile(r, [10, 25, 75, 90]), 3), mip_median=float(np.median(rm)))
        N[f'rho_{nm}'] = f"{np.median(r):.2f}"
        N[f'rho_{nm}_iqr'] = f"{np.percentile(r, 25):.2f}–{np.percentile(r, 75):.2f}"
        N[f'rho_mip_{nm}'] = f"{np.median(rm):.2f}"
    data['sal'] = dict(cum=sal, edges_mm=edges_mm, rho=rho, hist_edges=rnd(np.linspace(-1, 1, 41), 2),
                       n_bin=[int((b == k).sum()) for k in range(6)])
    fb = np.abs(z['fp32_vs_bf16_mm'])
    N.update(fp32_bf16_median=f"{np.median(fb):.3f}", fp32_bf16_p95=f"{np.percentile(fb, 95):.3f}", fp32_bf16_max=f"{fb.max():.2f}")

    # ---- channels
    share = z['chan_abs'] / z['chan_abs'].sum(1, keepdims=True)
    order = np.argsort(-share.mean(0))
    assert order.tolist() == meta['channel_order'], 'channel order differs between dump and builder'
    eshare = z['endpoint_chan_abs'] / z['endpoint_chan_abs'].sum(1, keepdims=True)
    ch = dict(order=order.tolist(), share=rnd(share.mean(0), 5), share_bin=[rnd(share[b == k].mean(0), 5) if (b == k).any() else None for k in range(6)],
              endpoint_share=rnd(eshare.mean(0), 5), endpoint_order=np.argsort(-eshare.mean(0)).tolist())
    top6 = order[:6]
    assert top6.tolist() == [16, 14, 19, 2, 12, 8], 'the page text describes these six channels by name'
    N.update(top6=', '.join(f'ch {c}' for c in top6), top6_share=f"{100 * share.mean(0)[top6].sum():.0f}%", top1=f'ch {order[0]}',
             top1_share=f"{100 * share.mean(0)[order[0]]:.1f}%", even_share=f"{100 / C:.1f}%",
             ep_top3=', '.join(f'ch {c}' for c in ch['endpoint_order'][:3]),
             ep_top3_share=f"{100 * eshare.mean(0)[ch['endpoint_order'][:3]].sum():.0f}%",
             overlap_top6=len(set(top6.tolist()) & set(ch['endpoint_order'][:6])))
    # rank stability across bins: top-6 overlap of each bin with the overall top-6
    ch['top6_overlap_bin'] = [len(set(np.argsort(-share[b == k].mean(0))[:6].tolist()) & set(top6.tolist())) if (b == k).any() else None for k in range(6)]
    # attribution-weighted mean distance (mm) per channel
    rings_mm = np.array(meta['rings_vox']) * vox
    cr = z['chan_ring_abs']
    ch['attr_mean_dist_mm'] = rnd((cr * rings_mm).sum(2).sum(0) / cr.sum(2).sum(0), 3)
    # profiles: rows = 32 channels + ct + prob + heat
    prof = z['profiles']  # (E, C+3, R)
    rows = meta['profile_rows']
    ch['profile_rows'] = rows
    ch['radii_mm'] = rnd(radii_vox * vox, 3)
    ch['profile_bin'] = [rnd(prof[b == k].mean(0), 4) if (b == k).any() else None for k in range(6)]
    hw = half_width(prof, radii_vox * vox)  # (E, rows)
    ch['rho_centre'] = [spearman(prof[:, r, 0], gmed) for r in range(len(rows))]
    ch['rho_halfwidth'] = [spearman(hw[:, r], gmed) for r in range(len(rows))]
    ch['rho_contrast'] = [spearman(prof[:, r, 0] - prof[:, r, -1], gmed) for r in range(len(rows))]
    ch['halfwidth_bin'] = [[float(np.nanmedian(hw[b == k, r])) if (b == k).any() and np.isfinite(hw[b == k, r]).any() else None for r in range(len(rows))] for k in range(6)]
    ch['halfwidth_nan'] = [float(np.isnan(hw[:, r]).mean()) for r in range(len(rows))]
    ch['gt_median_bin'] = [float(np.median(gmed[b == k])) if (b == k).any() else None for k in range(6)]
    data['ch'] = ch
    ict, ipr = rows.index('ct'), rows.index('prob')
    best_hw = int(np.nanargmax(np.abs(ch['rho_halfwidth'][:C])))
    best_c = int(np.nanargmax(np.abs(ch['rho_centre'][:C])))
    N.update(rho_hw_ct=f"{ch['rho_halfwidth'][ict]:.2f}", rho_hw_prob=f"{ch['rho_halfwidth'][ipr]:.2f}",
             best_hw_ch=f'ch {best_hw}', best_hw_rho=f"{ch['rho_halfwidth'][best_hw]:.2f}",
             best_c_ch=f'ch {best_c}', best_c_rho=f"{ch['rho_centre'][best_c]:.2f}",
             top6_hw=', '.join(f"ch {c}: {ch['rho_halfwidth'][c]:.2f}" for c in top6),
             top6_centre=', '.join(f"ch {c}: {ch['rho_centre'][c]:.2f}" for c in top6))

    # ---- channel ablation
    full = z['abl_full']
    ef, wf = full[:, :, 0].sum(1), full[:, :, 1].sum(1)
    ab = dict(full=float(ef.sum() / wf.sum()), chan={}, top={})
    for v in meta['variants']:
        if v == 'full':
            continue
        arr = z['abl_' + v]
        e_, w_ = arr[:, :, 0].sum(1), arr[:, :, 1].sum(1)
        d, ci, worse, npat = boot(e_, w_, ef, wf, pats, rng)
        dl, cil, _, _ = boot(arr[:, :, 2].sum(1), w_, full[:, :, 2].sum(1), wf, pats, rng)
        row = dict(mae=float(e_.sum() / w_.sum()), diff=d, ci=ci, worse=worse, patients=npat, dlog=dl, dlog_ci=cil,
                   out=float(arr[:, :, 3].sum() / w_.sum()))
        if v.startswith('chan_'):
            ab['chan'][int(v[5:])] = row
        else:
            ab['top'][v] = row
    ab['full_out'] = float(full[:, :, 3].sum() / wf.sum())
    ab['full_log'] = float(full[:, :, 2].sum() / wf.sum())
    data['abl'] = ab
    dc = np.array([ab['chan'][c]['diff'] for c in range(C)])
    N.update(abl_full=f"{ab['full']:.3f}", abl_top1=f"{ab['top']['top_1']['diff']:+.3f}", abl_top1_ci='[{:.3f}, {:.3f}]'.format(*ab['top']['top_1']['ci']),
             abl_top6=f"{ab['top']['top_6']['diff']:+.3f}", abl_top6_ci='[{:.3f}, {:.3f}]'.format(*ab['top']['top_6']['ci']),
             abl_top8=f"{ab['top']['top_8']['diff']:+.3f}", abl_top8_ci='[{:.3f}, {:.3f}]'.format(*ab['top']['top_8']['ci']),
             abl_keep6=f"{ab['top']['keep_top_6']['diff']:+.3f}", abl_keep6_ci='[{:.3f}, {:.3f}]'.format(*ab['top']['keep_top_6']['ci']),
             abl_top6_worse=f"{ab['top']['top_6']['worse']}/{ab['top']['top_6']['patients']}",
             abl_keep6_worse=f"{ab['top']['keep_top_6']['worse']}/{ab['top']['keep_top_6']['patients']}",
             abl_max_ch=f'ch {int(np.argmax(dc))}', abl_max=f"{dc.max():+.3f}",
             abl_rank_rho=f"{spearman(share.mean(0), dc):.2f}",
             abl_n_sig=int(sum(ab['chan'][c]['ci'][0] > 0 for c in range(C))),
             abl_out_max=f"{100 * max(r['out'] for r in ab['chan'].values()):.1f}%", abl_out_max_ch=f"ch {max(ab['chan'], key=lambda c: ab['chan'][c]['out'])}",
             abl_out_top6=f"{100 * ab['top']['top_6']['out']:.1f}%", abl_full_out=f"{100 * ab['full_out']:.2f}%",
             abl_n_out=int(sum(ab['chan'][c]['out'] > 0.001 for c in range(C))))
    big = sorted(range(C), key=lambda c: -ab['chan'][c]['diff'])[:3]
    rank = {int(c): i + 1 for i, c in enumerate(order)}
    N['abl_big3'] = '; '.join(f"ch {c} {ab['chan'][c]['diff']:+.2f} mm (attribution rank {rank[c]}, {100 * ab['chan'][c]['out']:.1f}% of length out of range)" for c in big)
    N['abl_top2'] = f"{ab['top']['top_2']['diff']:+.2f}"
    N['abl_top3'] = f"{ab['top']['top_3']['diff']:+.2f}"
    epo = ch['endpoint_order']
    N['best_c_note'] = (f"{N['best_c_ch']} is also the top channel of the end-node block, so the head can read a size code at the nodes"
                        if best_c == epo[0] else f"the end-node block's top channel is ch {epo[0]}")
    N['n_top6_hw'] = int(sum(ch['rho_halfwidth'][c] >= 0.4 for c in top6))
    # ---- examples (image space)
    data['ex'] = meta['examples_out']
    # compact the image maps: 8-bit quantisation per map ({lo, hi, q}; the page decodes v = lo + q / 255 (hi - lo));
    # only the six top channels' planes are kept
    def quant(a_, hi_q=None):
        a_ = np.asarray(a_, dtype=float)
        lo, hi = float(np.nanmin(a_)), float(np.nanmax(a_) if hi_q is None else np.nanpercentile(a_, hi_q))
        q = np.clip(np.round((a_ - lo) / max(hi - lo, 1e-30) * 255), 0, 255).astype(int)
        return dict(lo=lo, hi=hi, q=q.tolist())
    for E in data['ex'].values():
        for key in ('ct_mip', 'gxi_sum'):
            E[key] = quant(E[key])
        for key in ('sal_mip', 'sal_mip_rand_last', 'sal_mip_rand_all'):
            E[key] = quant(E[key], 99.9)
        g = np.asarray(E['grid_gxi']); E['grid_gxi'] = rnd(g / max(np.abs(g).max(), 1e-30), 3); E['grid_pts'] = rnd(E['grid_pts'], 1)
        for t, P in E['planes'].items():
            for key in ('ct', 'prob', 'gxi'):
                P[key] = quant(P[key])
            for key in ('sal', 'sal_rand_last', 'sal_rand_all'):
                P[key] = quant(P[key], 99.9)
            if 'channels' in P:
                P['channels'] = {str(c): quant(P['channels'][c]) for c in order[:6]}
    data['ex_rules'] = meta['examples']
    data['checks2'] = dict(meta['checks'], n_params=meta['n_params'], seconds=meta['seconds'], fp32_bf16=dict(median=float(np.median(fb)), p95=float(np.percentile(fb, 95)), max=float(fb.max())))
    N.update(repeat_rel=f"{meta['checks']['repeat_alone_max_rel']:.1e}", inbatch_rel=f"{meta['checks']['in_batch_max_rel']:.1e}",
             inbatch_rho=f"{meta['checks']['in_batch_rho_min']:.3f}")
    # ---- v1 numbers reused in the text
    h = v1['headline']
    m = v1['headline_meta']
    N.update(head_mae=f"{h['head']['mae']:.3f}", head_rel=f"{100 * h['head']['rel']:.0f}%", const_mae=f"{h['constant']['mae']:.3f}",
             const_rel=f"{100 * h['constant']['rel']:.0f}%", mean_mae=f"{h['head_edge_mean']['mae']:.3f}", k1_mae=f"{h['gt_k1']['mae']:.3f}",
             k6_mae=f"{h['gt_k6']['mae']:.3f}", k1_rel=f"{100 * h['gt_k1']['rel']:.0f}%", k6_rel=f"{100 * h['gt_k6']['rel']:.0f}%",
             mean_rel=f"{100 * h['head_edge_mean']['rel']:.0f}%")
    ev = json.loads((Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208/v0_k6_r1208') / 'radius_eval.json').read_text())['val']['gt']
    pc, pm = m['paired']['head_minus_constant_mae_mm'], m['paired']['head_minus_head_edge_mean_mae_mm']
    N.update(paired_const=f"{pc['diff']:.3f}", paired_const_ci='[{:.3f}, {:.3f}]'.format(*pc['ci95']), paired_const_n=f"{pc['patients_better']}/{m['patients']}",
             paired_mean=f"{pm['diff']:.3f}", paired_mean_ci='[{:.3f}, {:.3f}]'.format(*pm['ci95']),
             within_head=f"{100 * ev['head']['within_0p25mm']:.0f}%", within_const=f"{100 * ev['constant']['within_0p25mm']:.0f}%",
             k1_k6_gain=f"{h['gt_k1']['mae'] - h['gt_k6']['mae']:.2f}", v1_edges=f"{m['edges']:,}", v1_length_m=f"{v1['hist']['total_mm'] / 1000:.1f}",
             log_bias=f"{m['log_bias']:.2f}", rel_bins_head=' / '.join(f"{100 * v:.0f}" for v in h['head']['rel_bin']) + '%',
             rel_bins_const=' / '.join(f"{100 * v:.0f}" for v in h['constant']['rel_bin']) + '%', mae_ge8=f"{h['head']['mae_bin'][5]:.1f}")
    q = [d for d in v1['hist']['quart'] if d]
    near = lambda x: min(q, key=lambda d: abs(np.log(d['x'] / x)))
    N.update(hist_q1=f"{near(1)['q'][1]:.2f}", hist_q3=f"{near(3)['q'][1]:.2f}", hist_q7=f"{near(7)['q'][1]:.1f}", hist_q10=f"{near(10)['q'][1]:.1f}",
             hist_iqr1=f"{near(1)['q'][0]:.2f} and {near(1)['q'][2]:.2f}")
    v1r = {r['name']: r for r in v1['abl']['rows']}
    fr = lambda r: f"{r['diff']:+.2f} mm [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"
    pb = v1['att']['per_bin']
    N.update(v1_abl_ep=fr(v1r['mean_endpoint_features']) + f" ({v1r['mean_endpoint_features']['patients_worse']}/8 patients worse)",
             v1_keep24=fr(v1r['keep_disc_4.8']), v1_rem24=fr(v1r['remove_disc_4.8']),
             v1_c5_thin=f"{100 * pb[0]['cum'][1]:.0f}%", v1_c5_thick=f"{100 * pb[5]['cum'][1]:.0f}%", v1_c6_thin=f"{100 * pb[0]['cum'][13]:.0f}%",
             v1_c6_thick=f"{100 * pb[5]['cum'][13]:.0f}%", v1_ctrl1=f"{100 * max(v1['att']['ctrl_all'][0][:3]):.1f}%",
             v1_ctrl6=f"{100 * max(v1['att']['ctrl_all'][5][-4:]):.1f}%", v1_rho_img=f"{v1['widths']['rho']['img']:.2f}",
             v1_rho_head=f"{v1['widths']['rho']['head']:.2f}", v1_rho_prob=f"{v1['widths']['rho']['prob']:.2f}",
             top6_overlap=' / '.join('–' if v is None else str(v) for v in ch['top6_overlap_bin']) + ' (bins < 1 to ≥ 8 mm)')
    # plane marks: GT radius at the guide point nearest each plane centre, head radius at the nearest curve sample
    for k, E in data['ex'].items():
        path = np.array(E['path']); guide = np.array(E['guide']); curve = np.array(E['curve'])
        for t, P in E['planes'].items():
            f_ = P['position'] / 23 * 63
            i0 = int(np.floor(f_)); i1 = min(63, i0 + 1)
            c = path[i0] * (1 - (f_ - i0)) + path[i1] * (f_ - i0)
            P['gt_r_mm'] = float(E['guide_r_mm'][int(np.argmin(((guide - c) ** 2).sum(1)))])
            P['head_r_mm'] = float(E['r_mm'][int(np.argmin(((curve - c) ** 2).sum(1)))])
    N['v1_abl_corr'] = next(f"{r['diff']:+.2f} mm [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]" for r in v1['abl']['rows'] if r['name'] == 'mean_corridor')
    cz = np.load(SCR / 'radius_viz_edges.npz')['controls']  # page v1 dump: the head's 6 controls per subset edge
    cr_ = np.median(cz.max(1) - cz.min(1))
    N.update(ctrl_range=f"{cr_:.2f}", ctrl_factor=f"{np.exp(cr_):.2f}")
    data['N'] = N
    return data, N, ch, ab


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    sfx = '_smoke' if a.smoke else ''
    data, N, ch, ab = compute(sfx)
    tpl = assemble_template()
    html = re.sub(r'\{\{(\w+)\}\}', lambda mt: str(N[mt.group(1)]), tpl)
    left = re.findall(r'\{\{\w+\}\}', html)
    assert not left, left
    html = html.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    out = VIZ / f'radius_v0_page_v2_20261208{sfx}.html'
    out.write_text(html)
    (VIZ / f'radius_v0_page_v2_data_20261208{sfx}.json').write_text(json.dumps(dict(N=N, ch={k: v for k, v in ch.items() if k != 'profile_bin'}, abl=ab, sal=data['sal'],
                                                                               checks2=data['checks2']), separators=(',', ':')))
    print(out, len(html) // 1024, 'KiB')
    print(json.dumps(N, indent=0, ensure_ascii=False))


if __name__ == '__main__':
    main()
