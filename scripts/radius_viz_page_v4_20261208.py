#!/usr/bin/env python3
"""Build page v4 of the radius-head visualisation (8 Dec 2026): v3 minus the gradient-saliency views, plus CT occlusion
(scripts/radius_occlusion_20261208.py) and the joint-vs-frozen-feature comparison. numpy only.
usage: radius_viz_page_v4_20261208.py [--smoke]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import radius_viz_page_v2_20261208 as B  # noqa: E402
import radius_viz_page_v3_20261208 as B3  # noqa: E402

VIZ, SCR = B.VIZ, B.SCR
EVAL = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/radius_v0_20261208')
OCC = EVAL / 'occlusion'
EV = {'joint': EVAL / 'joint_eval_traced_unet_wide_long_radius_r1208', 'probe': EVAL / 'probe_traced_unet_wide_long_ctl_r1208'}
BIN_NAMES = ['<1', '1–2', '2–3', '3–5', '5–8', '≥8']
SEARCH = ('Research figures for a vessel-radius prediction head on a vessel-graph model: predicted vs true radius along '
          'edges, which edge features the head relies on, CT occlusion maps comparing a jointly trained head with a '
          'frozen-feature head, and how six spline controls become a radius profile. Interactive charts with table views.')


def rnd(a, d=4):
    return np.round(np.asarray(a, dtype=float), d).tolist()


def paired_models(rng, n=2000):
    """joint - probe MAE (mm), patient-paired bootstrap; edges matched by (sample, edge, source)."""
    out = {}
    z = {k: np.load(v / 'rows_val.npz') for k, v in EV.items()}
    for src in ('gt', 'pred'):
        idx = {}
        for k, zz in z.items():
            sel = np.where(zz['source'] == src)[0]
            idx[k] = {(zz['sample'][i], int(zz['edge'][i])): i for i in sel}
        common = sorted(set(idx['joint']) & set(idx['probe']))
        per = {}
        for k, zz in z.items():
            ii = np.array([idx[k][c] for c in common])
            err = np.abs(zz['head'][ii] - zz['gt'][ii]) * (zz['length_mm'][ii] / 64)[:, None]
            per[k] = (err.sum(1), zz['length_mm'][ii], zz['patient'][ii])
        pats = sorted(set(per['joint'][2]))
        A = {k: np.array([[v[0][v[2] == p].sum(), v[1][v[2] == p].sum()] for p in pats]) for k, v in per.items()}
        diff = A['joint'][:, 0].sum() / A['joint'][:, 1].sum() - A['probe'][:, 0].sum() / A['probe'][:, 1].sum()
        dr = []
        for _ in range(n):
            i = rng.integers(0, len(pats), len(pats))
            dr.append(A['joint'][i, 0].sum() / A['joint'][i, 1].sum() - A['probe'][i, 0].sum() / A['probe'][i, 1].sum())
        better = int(sum(A['joint'][j, 0] / A['joint'][j, 1] < A['probe'][j, 0] / A['probe'][j, 1] for j in range(len(pats))))
        out[src] = dict(diff=float(diff), ci=[float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))], better=better, patients=len(pats),
                        edges=len(common), joint=float(A['joint'][:, 0].sum() / A['joint'][:, 1].sum()), probe=float(A['probe'][:, 0].sum() / A['probe'][:, 1].sum()))
    return out


def occlusion(sfx, rng):
    meta = json.loads((VIZ / f'radius_occlusion_meta{sfx}.json').read_text())
    for C in meta['cubes'].values():  # the page needs maps and planes only
        for E in C.values():
            for k in ('cube_dlog', 'cube_origin', 'null'):
                E.pop(k, None)
            E['ct_mip'] = rnd(E['ct_mip'], 2)
            for P in E['planes'].values():
                P['ct'] = rnd(P['ct'], 2)
    res = dict(models={}, cubes=meta['cubes'], checks=meta['checks'], seconds=meta['seconds'], sigma_mm=meta['sigma_vox'] * 0.5)
    nb = meta['bands_vox']
    d0 = np.arange(nb) * 0.5  # band start, mm
    for m in ('joint', 'probe'):
        z = np.load(OCC / f'radius_occlusion_{m}{sfx}.npz')
        b = z['bin']; cnt = z['counts'].astype(float); gmed = z['gt_median_mm']
        vshare = cnt / cnt.sum(1, keepdims=True)
        row = dict(n=int(len(b)), bins=[], wall={}, noise={})
        for name, key in (('head', 'dlog'), ('random', 'dlog_rand')):
            A = np.abs(z[key])
            share = A / np.maximum(A.sum(1, keepdims=True), 1e-30)
            # wall band: bands overlapping [r - 1, r + 1] mm
            wall = (d0[None] + 0.5 > (gmed[:, None] - 1.0)) & (d0[None] < (gmed[:, None] + 1.0))
            has = wall.any(1)  # walls beyond 12 mm have no band
            s_w = (share * wall).sum(1)[has]; e_w = (vshare * wall).sum(1)[has]
            pats = z['patient'][has]
            P = sorted(set(pats))
            ps = np.array([[s_w[pats == p].mean(), e_w[pats == p].mean()] for p in P])
            dr = []
            for _ in range(2000):
                i = rng.integers(0, len(P), len(P)); dr.append(ps[i, 0].mean() - ps[i, 1].mean())
            row['wall'][name] = dict(share=float(s_w.mean()), expected=float(e_w.mean()), ratio=float(s_w.mean() / e_w.mean()), edges=int(has.sum()),
                                     diff_ci=[float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))],
                                     by_bin=[[float(s_w[b[has] == k].mean()), float(e_w[b[has] == k].mean())] if (b[has] == k).any() else None for k in range(6)])
            row[name] = [dict(density=rnd(share[b == k].mean(0) / np.maximum(vshare[b == k].mean(0), 1e-12), 3),
                              abs_mm=rnd(np.median(np.abs(z[key][b == k]) * z['base_r_mm'][b == k, None], 0), 5), n=int((b == k).sum()),
                              gt_median=float(np.median(gmed[b == k]))) if (b == k).any() else None for k in range(6)]
            row['noise'][name] = dict(null_median_mm=float(np.median(np.abs(z['null'][:, :, 0 if name == 'head' else 1]) * z['base_r_mm'][:, None])),
                                      delta_median_mm=float(np.median(np.abs(z[key]) * z['base_r_mm'][:, None])),
                                      delta_p90_mm=float(np.percentile(np.abs(z[key]) * z['base_r_mm'][:, None], 90)))
        res['models'][m] = row
    res['band_start_mm'] = rnd(d0, 2)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    sfx = '_smoke' if a.smoke else ''
    rng = np.random.default_rng(0)
    data, N, ch, ab = B.compute('')
    # gradient-saliency summary (v2/v3 data): per example edge, share of saliency within the GT radius / 6 mm / beyond,
    # trained head vs random last layer; the maps themselves are not shown any more
    wm = json.loads((SCR / 'radius_where_meta.json').read_text())
    wz = np.load(SCR / 'radius_where_edges.npz')
    de = np.array(wm['dist_edges_vox'])
    wkey = {(s_, int(e_)): i for i, (s_, e_) in enumerate(zip(wz['sample'], wz['edge']))}
    sal_rows = []
    for k_, E in sorted(data['ex'].items()):
        i = wkey[(E['sample'], int(E['edge']))]
        rule = next(r for r in wm['examples'] if str(r['bin']) == k_)
        rv = rule['median_gt_mm'] / E['vox']
        row = [BIN_NAMES[int(k_)]]
        for kk in ('sal_dist_share', 'sal_dist_share_rand_last'):
            S = wz[kk][i]
            row += [B3.cum_at(S, de, rv), B3.cum_at(S, de, 12.0)]
        sal_rows.append(row)
    data['sal_rows'] = sal_rows
    for E in data['ex'].values():  # keep only what Section 6 (channel planes) needs
        for k_ in [k_ for k_ in E if k_ in ('ct_mip', 'gxi_sum', 'sal_mip', 'sal_mip_rand_last', 'sal_mip_rand_all', 'grid_pts', 'grid_gxi')]:
            del E[k_]
        E['planes'] = {'0.5': {k_: v_ for k_, v_ in E['planes']['0.5'].items() if k_ in ('ct', 'prob', 'channels', 'gt_r_mm', 'head_r_mm', 'position')}}
    data['occ'] = occlusion(sfx, rng)
    data['pair'] = paired_models(rng)
    evs = {k: json.loads((v / 'radius_eval.json').read_text())['val'] for k, v in EV.items()}
    data['jp'] = {k: dict(mae=e['gt']['head']['mae_mm'], rel=e['gt']['head']['rel'], rel_bin=e['gt']['head']['rel_by_bin'], mae_bin=e['gt']['head']['mae_mm_by_bin'],
                          gain=e['gt']['paired']['head_minus_head_edge_mean_mae_mm'], pred=e['pred']['head']['mae_mm'], within=e['gt']['head']['within_0p25mm'],
                          const=e['gt']['constant']['mae_mm'], k6=e['gt']['gt_k6']['mae_mm'], k1=e['gt']['gt_k1']['mae_mm']) for k, e in evs.items()}
    cmp_path = ROOT / 'experiments/radius_v0_20261208/compare_radius_PARSE-simp2-radius.json'
    data['graph'] = json.loads(cmp_path.read_text()) if cmp_path.exists() else None
    # gradient-saliency summary kept as one table (v3 numbers)
    O = data['occ']['models']
    pr = data['pair']['gt']
    N.update(occ_wall_joint=f"{100 * O['joint']['wall']['head']['share']:.0f}%", occ_wall_joint_exp=f"{100 * O['joint']['wall']['head']['expected']:.0f}%",
             occ_wall_probe=f"{100 * O['probe']['wall']['head']['share']:.0f}%", occ_wall_probe_exp=f"{100 * O['probe']['wall']['head']['expected']:.0f}%",
             occ_wall_joint_r=f"{O['joint']['wall']['random']['share'] * 100:.0f}%", occ_wall_probe_r=f"{O['probe']['wall']['random']['share'] * 100:.0f}%",
             occ_n=O['joint']['n'],
             occ_thick_joint=f"{100 * O['joint']['wall']['head']['by_bin'][5][0]:.0f}%", occ_thick_exp=f"{100 * O['joint']['wall']['head']['by_bin'][5][1]:.0f}%",
             occ_35_joint=f"{100 * O['joint']['wall']['head']['by_bin'][3][0]:.0f}%", occ_35_exp=f"{100 * O['joint']['wall']['head']['by_bin'][3][1]:.0f}%", occ_sigma=f"{data['occ']['sigma_mm']:.0f}",
             pair_diff=f"{pr['diff']:+.3f}", pair_ci='[{:.3f}, {:.3f}]'.format(*pr['ci']), pair_better=f"{pr['better']}/{pr['patients']}")
    tpl = assemble()
    html = re.sub(r'\{\{(\w+)\}\}', lambda mt: str(N[mt.group(1)]), tpl)
    left = re.findall(r'\{\{\w+\}\}', html)
    assert not left, left
    html = html.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    out = VIZ / f'radius_v0_page_v4_20261208{sfx}.html'
    out.write_text(html)
    small = dict(occ={k: v for k, v in data['occ'].items() if k != 'cubes'}, pair=data['pair'], jp=data['jp'], graph=data['graph'], N=N)
    (VIZ / f'radius_v0_page_v4_data_20261208{sfx}.json').write_text(json.dumps(small, separators=(',', ':')))
    print(out, len(html) // 1024, 'KiB')
    print(json.dumps(dict(wall={m: O[m]['wall'] for m in O}, noise={m: O[m]['noise'] for m in O}, pair=data['pair'], graph_present=data['graph'] is not None), indent=1))


def assemble():
    v1 = (VIZ / 'radius_v0_page_template_20261208.html').read_text()
    parts = (VIZ / 'radius_v0_page_v4_parts_20261208.html').read_text()
    sec = dict(re.findall(r'<!--(TITLE|CSS|BODY|JS)-->\n(.*?)(?=\n<!--(?:TITLE|CSS|BODY|JS)-->|\Z)', parts, re.S))
    assert set(sec) == {'TITLE', 'CSS', 'BODY', 'JS'}
    old_tag = re.search(r'<meta name="claude:search"[^>]*>', v1).group(0)
    out = v1.replace(old_tag, f'<meta name="claude:search" content="{SEARCH}">')
    out = re.sub(r'<title>.*?</title>', sec['TITLE'].strip(), out, count=1, flags=re.S)
    out = out.replace('</style>', sec['CSS'] + '\n</style>', 1)
    i, j = out.index('<main>') + len('<main>'), out.index('</main>')
    out = out[:i] + '\n' + sec['BODY'] + '\n' + out[j:]
    out = out.replace('const DATA = /*DATA*/null;', 'const RAW = /*DATA*/null;\nconst DATA = RAW.v1;')
    edits = dict(B3.V1_EDITS)
    edits['bins'] = [("i.className = 'line'; i.style.background = css(c);",
                      "if (k.startsWith('gt_')) { i.className = 'dash'; i.style.borderTopColor = css(c); i.style.borderTopStyle = k === 'gt_k1' ? 'dotted' : 'dashed'; } else { i.className = 'line'; i.style.background = css(c); }"),
                     ("fill: 'none', stroke: css(c), 'stroke-width': 2, 'stroke-linejoin': 'round'}, f.svg);",
                      "fill: 'none', stroke: css(c), 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-dasharray': k === 'gt_k1' ? '2 3' : k === 'gt_k6' ? '6 4' : 'none'}, f.svg);")]
    for name, pairs in edits.items():
        out = B3.scoped(out, name, pairs)
    a_ = "['gt_k1', 'GT K1 (one value/edge)', '--s4'], ['gt_k6', 'GT K6 floor', '--s5']"
    assert out.count(a_) == 1
    out = out.replace(a_, "['gt_k1', 'GT K1 (one value/edge)', '--ref'], ['gt_k6', 'GT K6 floor', '--ref']")
    k = out.index('function render() {')
    out = out[:k] + sec['JS'] + '\n' + out[k:]
    a_ = 'checks(); }'
    assert out.count(a_) == 1
    out = out.replace(a_, 'checks(); checks4(); exPick(); renderEx(); f1(); f2(); f3(); f5(); jp1(); occBands(); }')
    assert out.count('claude:search') == 1 and out.index('claude:search') > out.index('</title>')
    return out


if __name__ == '__main__':
    main()
