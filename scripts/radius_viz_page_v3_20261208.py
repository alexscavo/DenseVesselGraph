#!/usr/bin/env python3
"""Build page v3 of the radius-head v0 visualisation (8 Dec 2026): same data and numbers as page v2
(scripts/radius_viz_page_v2_20261208.compute), shorter text, one colour meaning per colour, a legend or colour bar on
every view, thresholded saliency overlays. Template = the v1 template (with its claude:search tag) + the v3 parts file;
some v1 chart functions get scoped colour edits (asserted). numpy only.
usage: radius_viz_page_v3_20261208.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import radius_viz_page_v2_20261208 as B  # noqa: E402

VIZ, SCR = B.VIZ, B.SCR


def fn_span(src, name):
    i = src.index(f'function {name}(')
    j = min(k for k in (src.find('\nfunction ', i + 1), src.find('\n// ----------', i + 1)) if k > 0)
    return i, j


def scoped(src, name, pairs):
    i, j = fn_span(src, name)
    body = src[i:j]
    for a, b in pairs:
        n = body.count(a)
        assert n >= 1, (name, a)
        body = body.replace(a, b)
    return src[:i] + body + src[j:]


V1_EDITS = {
    'hist': [("stroke: css('--ref'), 'stroke-width': 1", "stroke: css('--refline'), 'stroke-width': 1"),
             ("css('--text-primary')", "css('--s1deep')")],
    'patches': [("""      const col = which === 'gt' ? css('--s2') : css('--s1');
      layer(N, N, c => P.edges.forEach(e => drawTube(c, which === 'gt' ? e.g : e.c, (which === 'gt' ? e.gr : e.r).map(r => r / vox), sc, col)), 0.55, ctx);""",
                 """      if (which === 'gt') haloOutline(ctx, tubeMask(N, N, c => P.edges.forEach(e => drawTube(c, e.g, e.gr.map(r => r / vox), sc, '#000'))));
      else layer(N, N, c => P.edges.forEach(e => drawTube(c, e.c, e.r.map(r => r / vox), sc, css('--s1'))), 0.55, ctx);"""),
                ("{c: css('--s2'), v: fmt(med(best.gr), 2)", "{c: css('--ref'), v: fmt(med(best.gr), 2)"),
                ("""lg.innerHTML = '<span class="k"><i class="rect" style="background:var(--s2);opacity:.6"></i>GT tube</span><span class="k"><i class="rect" style="background:var(--s1);opacity:.6"></i>head tube</span><span class="k"><i class="line" style="background:#bbb"></i>centreline</span>';""",
                 """lg.innerHTML = '<span class="k"><i class="ring" style="border-color:#000"></i>GT tube (outline, left)</span><span class="k"><i class="rect" style="background:var(--s1);opacity:.6"></i>head tube (right)</span><span class="k"><i class="line" style="background:#bbb"></i>centreline (white)</span>';""")],
    'ablation': [("s('path', {d, fill: css('--s1')}, f.svg);", "s('path', {d, fill: css('--heat-3')}, f.svg);"),
                 ("{c: css('--s1'), v: (r.diff >= 0", "{c: css('--heat-3'), v: (r.diff >= 0")],
    'disc': [("stroke: css('--ref'), 'stroke-width': 1}, f.svg);\n    [[keep", "stroke: css('--refline'), 'stroke-width': 1}, f.svg);\n    [[keep"),
             ("""      s('path', {d: path(pts), fill: 'none', stroke: css(c), 'stroke-width': 2, 'stroke-linejoin': 'round'}, f.svg);
      pts.forEach(p => s('circle', {cx: p[0], cy: p[1], r: 3.5, fill: css(c), stroke: css('--surface-1'), 'stroke-width': 2}, f.svg));""",
              """      const hollow = c === '--s2';
      s('path', {d: path(pts), fill: 'none', stroke: css('--s1'), 'stroke-width': hollow ? 1.5 : 2, 'stroke-linejoin': 'round'}, f.svg);
      pts.forEach(p => s('circle', {cx: p[0], cy: p[1], r: 3.5, fill: hollow ? css('--surface-1') : css('--s1'), stroke: hollow ? css('--s1') : css('--surface-1'), 'stroke-width': hollow ? 1.5 : 2}, f.svg));"""),
             ("[{c: css('--s1'), v: fmt(g.f(keep[i]), 3)", "[{c: css('--s1'), v: fmt(g.f(keep[i]), 3)"),
             ("{c: css('--s2'), v: fmt(g.f(rem[i]), 3)", "{c: null, v: fmt(g.f(rem[i]), 3)")],
    'maps': [("seqColor(", "heatColor("), ("scaleBar('mapScale')", "heatBar('mapScale')"), ("'--ord-'", "'--gray-'"),
             ("stroke: css('--ref'), 'stroke-width': 1", "stroke: css('--refline'), 'stroke-width': 1")],
    'ctrlMap': [("seqColor(", "heatColor("), ("scaleBar('ctrlScale')", "heatBar('ctrlScale')"), ("fill: css('--s2'), stroke: css('--surface-1')", "fill: css('--s1'), stroke: css('--surface-1')")],
    'widths': [("const g = s('g', {}, f.svg), col = css('--s1')", "const g = s('g', {}, f.svg), col = k === 'head' ? css('--s1') : css('--readout')"),
               ("stroke: css('--ref'), 'stroke-width': 1", "stroke: css('--refline'), 'stroke-width': 1")],
    'drawWK': [("s('path', {d: path(G.map((g, k) => [X(g), Y(wkCtrl[k])])), fill: 'none', stroke: css('--ref'), 'stroke-width': 1}, f.svg);",
                "s('path', {d: path(G.map((g, k) => [X(g), Y(wkCtrl[k])])), fill: 'none', stroke: css('--refline'), 'stroke-width': 1}, f.svg);")],
}


def assemble():
    v1 = (VIZ / 'radius_v0_page_template_20261208.html').read_text()
    parts = (VIZ / 'radius_v0_page_v3_parts_20261208.html').read_text()
    sec = dict(re.findall(r'<!--(TITLE|CSS|BODY|JS)-->\n(.*?)(?=\n<!--(?:TITLE|CSS|BODY|JS)-->|\Z)', parts, re.S))
    assert set(sec) == {'TITLE', 'CSS', 'BODY', 'JS'}
    v2 = (VIZ / 'radius_v0_page_v2_20261208.html').read_text()
    tag = re.search(r'<meta name="claude:search"[^>]*>', v2).group(0)
    assert tag in v1
    out = re.sub(r'<title>.*?</title>', sec['TITLE'].strip(), v1, count=1, flags=re.S)
    out = out.replace('</style>', sec['CSS'] + '\n</style>', 1)
    i, j = out.index('<main>') + len('<main>'), out.index('</main>')
    out = out[:i] + '\n' + sec['BODY'] + '\n' + out[j:]
    out = out.replace('const DATA = /*DATA*/null;', 'const RAW = /*DATA*/null;\nconst DATA = RAW.v1;')
    for name, pairs in V1_EDITS.items():
        out = scoped(out, name, pairs)
    k = out.index('function render() {')
    out = out[:k] + sec['JS'] + '\n' + out[k:]
    a_ = 'checks(); }'
    assert out.count(a_) == 1
    out = out.replace(a_, 'checks(); checks2(); exPick(); renderEx(); w3(); w4(); f1(); f2(); f3(); f5(); }')
    assert tag in out and out.index(tag) > out.index('</title>')
    return out


def cum_at(share_bins, edges_vox, r_vox):
    """cumulative share within r (voxels), linear in r^2 between the distance-bin edges."""
    c = np.concatenate([[0.0], np.cumsum(share_bins)])
    e = np.concatenate([[0.0], edges_vox[1:]])
    e[-1] = 1e9
    j = int(np.searchsorted(e, r_vox))
    if j == 0:
        return 0.0
    lo, hi = e[j - 1], e[j]
    f = (r_vox ** 2 - lo ** 2) / max(hi ** 2 - lo ** 2, 1e-9)
    return float(c[j - 1] + (c[j] - c[j - 1]) * min(1.0, max(0.0, f)))


def main():
    data, N, ch, ab = B.compute('')
    meta = json.loads((SCR / 'radius_where_meta.json').read_text())
    z = np.load(SCR / 'radius_where_edges.npz')
    de = np.array(meta['dist_edges_vox'])
    key = {(s, int(e)): i for i, (s, e) in enumerate(zip(z['sample'], z['edge']))}
    shares = {}
    for k, E in data['ex'].items():
        i = key[(E['sample'], int(E['edge']))]
        rule = next(r for r in meta['examples'] if str(r['bin']) == k)
        r_vox = rule['median_gt_mm'] / E['vox']
        row = {}
        for nm, kk in (('real', 'sal_dist_share'), ('rand_last', 'sal_dist_share_rand_last'), ('rand_all', 'sal_dist_share_rand_all')):
            S = z[kk][i]
            inv = cum_at(S, de, r_vox)
            inc = cum_at(S, de, 12.0)
            row[nm] = dict(vessel=inv, corridor=inc, outside=1 - inc)
        row['r_vox'] = r_vox
        shares[k] = row
    data['ex_shares'] = shares
    tpl = assemble()
    html = re.sub(r'\{\{(\w+)\}\}', lambda mt: str(N[mt.group(1)]), tpl)
    left = re.findall(r'\{\{\w+\}\}', html)
    assert not left, left
    html = html.replace('/*DATA*/null', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
    out = VIZ / 'radius_v0_page_v3_20261208.html'
    out.write_text(html)
    print(out, len(html) // 1024, 'KiB')
    print(json.dumps(shares, indent=0))


if __name__ == '__main__':
    main()
