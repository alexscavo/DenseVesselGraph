#!/usr/bin/env python3
"""Load, convert, measure and view vessel graphs saved as B-splines ('densevesselgraph-bspline/1', 17 Nov 2026).

Input: a JSON file (one graph, e.g. a stitched volume) or a JSON Lines file (one graph per line, e.g. the validation
patches of a run: <eval>-validation-graphs.jsonl). Pick one graph with --sample <sample_id or patient> or --index <i>,
or convert all of them with --all (one output per graph in --out, which is then a directory).

Commands (each writes --out; the extension picks the format where several exist):
  info        summary of the file or of one graph
  vtp         VTK PolyData for ParaView / 3D Slicer: each edge a polyline sampled from its spline every --spacing mm,
              nodes as vertices; point data u / node score / degree, cell data edge score / length / tortuosity / K
  dense       dense centreline graph: every edge sampled every --spacing mm (or --per-edge N points) and cut into
              straight links between consecutive samples; .json / .graphml / .npz / .vtp
  straight    the sparse graph with straight edges (node to node, the set-prediction representation);
              .json / .graphml / .vtp
  features    morphometry: per-edge CSV (length, chord, tortuosity, mean / max curvature, control count, score) and
              <out>-nodes.csv (degree, score, branching angles between the edges at the node)
  html        interactive 3D view (plotly) in a browser; --controls also draws the control polygons
  mask        centreline rasterised into voxels (patch: 64^3; volume: --shape or --image); .nii.gz or .npy;
              --dilate r adds a ball of r voxels
Coordinates: by default the file's frame (patch or volume frame, mm). --image IMAGE.nii.gz maps them to scanner
coordinates with the image affine (RAS, nibabel's convention), using the graph's voxel start (--start d h w; a
volume starts at 0 0 0; for a patch, --patch-index patch_index.csv finds it from the sample id). --lps flips x and y
(3D Slicer reads model files as LPS).

Python use:
    from vessel_graph_tool import load
    g = load('final-v2-nms5-flipavg-edges-validation-graphs.jsonl', index=0)
    pts = g.curve(0, spacing=0.5)            # one edge, sampled every 0.5 mm
    G = g.to_networkx(spacing=1.0)           # dense centreline graph as networkx (None: sparse, curves on edges)
    table = g.edge_table()                   # list of dicts: length, tortuosity, curvature, ...
"""
import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

FORMAT = 'densevesselgraph-bspline/1'


# ---------------------------------------------------------------------------------------------------------- the graph
@dataclass
class Edge:
    u: int
    v: int
    knots: np.ndarray
    controls: np.ndarray
    score: float = float('nan')

    @property
    def spline(self):
        return BSpline(self.knots, self.controls, 3)


@dataclass
class VesselGraph:
    meta: dict
    nodes: np.ndarray                 # (N, 3)
    node_scores: np.ndarray           # (N,), nan where not stored
    edges: list = field(default_factory=list)

    # ---- construction
    @classmethod
    def from_doc(cls, doc):
        if doc.get('format') != FORMAT:
            raise ValueError(f"not a {FORMAT} graph: format = {doc.get('format')!r}")
        order = {n['id']: i for i, n in enumerate(doc['nodes'])}
        nodes = np.asarray([n['xyz'] for n in doc['nodes']], float).reshape(-1, 3)
        scores = np.asarray([n.get('score', np.nan) for n in doc['nodes']], float)
        edges = [Edge(order[e['u']], order[e['v']], np.asarray(e['spline']['knots'], float), np.asarray(e['spline']['controls'], float),
                      float(e.get('score', np.nan))) for e in doc['edges']]
        meta = {k: v for k, v in doc.items() if k not in ('nodes', 'edges')}
        return cls(meta, nodes, scores, edges)

    @property
    def name(self):
        return str(self.meta.get('sample_id') or self.meta.get('patient') or 'graph')

    def degree(self):
        d = np.zeros(len(self.nodes), int)
        for e in self.edges:
            d[e.u] += 1
            d[e.v] += 1
        return d

    # ---- geometry
    def curve(self, i, spacing=None, n=None):
        """Points of edge i: every `spacing` mm along the arc (ends included), or `n` points evenly in arc length."""
        e = self.edges[i]
        u = self.arc_params(i, spacing, n)
        return e.spline(u)

    def arc_params(self, i, spacing=None, n=None, fine=1024):
        e = self.edges[i]
        uf = np.linspace(0, 1, fine)
        p = e.spline(uf)
        cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if n is None:
            n = max(2, int(math.ceil(cum[-1] / (spacing or 0.5))) + 1)
        return np.interp(np.linspace(0, cum[-1], n), cum, uf)

    def length(self, i):
        p = self.edges[i].spline(np.linspace(0, 1, 1024))
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    def curvature(self, i, n=256):
        # s(u, nu=k) evaluates derivatives span by span; s.derivative(k) refuses splines with repeated interior knots,
        # which every stitched edge has (triple knot at each patch junction: continuous, a corner allowed)
        s = self.edges[i].spline
        u = np.linspace(0, 1, n)
        d1, d2 = s(u, nu=1), s(u, nu=2)
        speed = np.linalg.norm(d1, axis=1)
        return np.linalg.norm(np.cross(d1, d2), axis=1) / np.maximum(speed, 1e-12) ** 3

    def end_tangent(self, i, at_node):
        """Unit direction leaving `at_node` along edge i."""
        e = self.edges[i]
        t = e.spline(0.0, nu=1) if at_node == e.u else -e.spline(1.0, nu=1)
        if np.linalg.norm(t) < 1e-12:  # degenerate first span: use the chord to the next sample
            t = self.curve(i, n=8)[1] - self.curve(i, n=8)[0] if at_node == e.u else self.curve(i, n=8)[-2] - self.curve(i, n=8)[-1]
        return t / max(np.linalg.norm(t), 1e-12)

    # ---- coordinate changes (B-splines are affine invariant: transforming the controls is exact)
    def transformed(self, M, t, tag):
        M, t = np.asarray(M, float), np.asarray(t, float)
        f = lambda x: x @ M.T + t  # noqa: E731
        g = VesselGraph(dict(self.meta, frame=tag), f(self.nodes), self.node_scores.copy(),
                        [Edge(e.u, e.v, e.knots, f(e.controls), e.score) for e in self.edges])
        return g

    def to_world(self, image, start=None, lps=False):
        """Scanner coordinates of the image (RAS as nibabel; LPS with lps=True). start: the graph's first voxel in the
        image grid (patch start; 0 for a volume)."""
        import nibabel as nib
        aff = nib.load(str(image)).affine
        M = np.asarray(self.meta['voxel_to_mm'], float)
        if not np.allclose(M, aff[:3, :3], atol=1e-3):
            print(f'warning: voxel_to_mm of the graph {M.tolist()} differs from the image affine {aff[:3, :3].tolist()}', file=sys.stderr)
        start = np.zeros(3) if start is None else np.asarray(start, float)
        t = aff[:3, :3] @ start + aff[:3, 3]  # frame mm = voxel @ M.T, so world = frame + A @ start + offset
        F = np.eye(3)
        if lps:
            F = np.diag([-1., -1., 1.])
        return self.transformed(F, F @ t, 'scanner LPS (mm)' if lps else 'scanner RAS (mm)')

    # ---- representations
    def dense(self, spacing=None, per_edge=None):
        """Dense centreline graph: (points (P, 3), links [(i, j)], kind per point: 'node' or 'sample', edge id per point
        (-1 for nodes))."""
        pts = [p for p in self.nodes]
        kind, owner = ['node'] * len(self.nodes), [-1] * len(self.nodes)
        links = []
        for i, e in enumerate(self.edges):
            c = self.curve(i, spacing=spacing, n=per_edge)
            ids = [e.u]
            for p in c[1:-1]:
                pts.append(p)
                kind.append('sample')
                owner.append(i)
                ids.append(len(pts) - 1)
            ids.append(e.v)
            links += list(zip(ids[:-1], ids[1:]))
        return np.asarray(pts).reshape(-1, 3), links, kind, owner

    def to_networkx(self, spacing=None, per_edge=None):
        """spacing / per_edge None: the sparse graph, each edge carrying its spline and measures (a MultiGraph, since two
        vessels may join the same nodes). Else: the dense centreline graph with straight links."""
        import networkx as nx
        if spacing is None and per_edge is None:
            G = nx.MultiGraph(**{k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))})
            for i, p in enumerate(self.nodes):
                G.add_node(i, x=float(p[0]), y=float(p[1]), z=float(p[2]), score=float(self.node_scores[i]))
            for i, e in enumerate(self.edges):
                G.add_edge(e.u, e.v, key=i, score=e.score, length=self.length(i), knots=e.knots, controls=e.controls)
            return G
        pts, links, kind, owner = self.dense(spacing, per_edge)
        G = nx.Graph()
        for i, p in enumerate(pts):
            G.add_node(i, x=float(p[0]), y=float(p[1]), z=float(p[2]), kind=kind[i], edge=int(owner[i]))
        for a, b in links:
            G.add_edge(a, b, length=float(np.linalg.norm(pts[a] - pts[b])))
        return G

    # ---- measures
    def edge_table(self):
        rows = []
        for i, e in enumerate(self.edges):
            L = self.length(i)
            chord = float(np.linalg.norm(self.nodes[e.u] - self.nodes[e.v]))
            k = self.curvature(i)
            rows.append(dict(edge=i, u=e.u, v=e.v, score=e.score, controls=len(e.controls), length_mm=L, chord_mm=chord,
                             tortuosity=L / chord if chord > 1e-9 else float('inf'),
                             curvature_mean_per_mm=float(k.mean()), curvature_max_per_mm=float(k.max())))
        return rows

    def node_table(self):
        deg = self.degree()
        inc = [[] for _ in self.nodes]
        for i, e in enumerate(self.edges):
            inc[e.u].append(i)
            inc[e.v].append(i)
        rows = []
        for n, p in enumerate(self.nodes):
            ts = [self.end_tangent(i, n) for i in inc[n]]
            angles = sorted(float(np.degrees(np.arccos(np.clip(ts[a] @ ts[b], -1, 1)))) for a in range(len(ts)) for b in range(a + 1, len(ts)))
            rows.append(dict(node=n, x=p[0], y=p[1], z=p[2], score=self.node_scores[n], degree=int(deg[n]),
                             kind='end' if deg[n] == 1 else ('junction' if deg[n] >= 3 else ('isolated' if deg[n] == 0 else 'degree 2')),
                             branching_angles_deg=' '.join(f'{x:.1f}' for x in angles)))
        return rows


# ---------------------------------------------------------------------------------------------------------- loading
def read_docs(path):
    path = Path(path)
    text = path.read_text()
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    doc = json.loads(text)
    return doc if isinstance(doc, list) else [doc]


def load(path, sample=None, index=None):
    docs = read_docs(path)
    if sample is not None:
        hit = [d for d in docs if str(d.get('sample_id')) == str(sample) or str(d.get('patient')) == str(sample)]
        if not hit:
            raise SystemExit(f'{sample!r} not in {path}')
        return VesselGraph.from_doc(hit[0])
    if index is None and len(docs) > 1:
        raise SystemExit(f'{path} holds {len(docs)} graphs: pick one with --sample or --index, or use --all')
    return VesselGraph.from_doc(docs[index or 0])


# ---------------------------------------------------------------------------------------------------------- writers
def _arr(name, values, kind='Float32', comps=1):
    v = np.asarray(values).ravel()
    body = ' '.join(f'{x:.7g}' for x in v) if kind.startswith('Float') else ' '.join(str(int(x)) for x in v)
    return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{comps}" format="ascii">{body}</DataArray>'


def write_vtp(path, points, lines, verts=(), point_data=None, cell_data=None, frame=''):
    """ASCII VTK XML PolyData. lines: list of point-index lists; verts: point indices drawn as vertices.
    cell_data arrays are ordered verts first, then lines (VTK's order)."""
    conn = [i for v in verts for i in [v]] + [i for ln in lines for i in ln]
    v_off = list(range(1, len(verts) + 1))
    l_off = list(np.cumsum([len(ln) for ln in lines]).astype(int)) if lines else []
    pd = ''.join(_arr(k, v, *a) for k, (v, *a) in (point_data or {}).items())
    cd = ''.join(_arr(k, v, *a) for k, (v, *a) in (cell_data or {}).items())
    Path(path).write_text(
        '<?xml version="1.0"?>\n'
        f'<!-- densevesselgraph; frame: {frame} -->\n'
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n <PolyData>\n'
        f'  <Piece NumberOfPoints="{len(points)}" NumberOfVerts="{len(verts)}" NumberOfLines="{len(lines)}" NumberOfStrips="0" NumberOfPolys="0">\n'
        f'   <PointData>{pd}</PointData>\n   <CellData>{cd}</CellData>\n'
        f'   <Points>{_arr("Points", np.asarray(points, float), "Float32", 3)}</Points>\n'
        + (f'   <Verts>{_arr("connectivity", [v for v in verts], "Int64")}{_arr("offsets", v_off, "Int64")}</Verts>\n' if len(verts) else '')
        + (f'   <Lines>{_arr("connectivity", [i for ln in lines for i in ln], "Int64")}{_arr("offsets", l_off, "Int64")}</Lines>\n' if lines else '')
        + '  </Piece>\n </PolyData>\n</VTKFile>\n')
    del conn


def graph_vtp(g, path, spacing):
    """Nodes as vertices + each edge as one polyline sampled from its spline."""
    pts = [p for p in g.nodes]
    u_arr, node_score, degree, is_node = [-1.0] * len(g.nodes), list(g.node_scores), list(g.degree()), [1] * len(g.nodes)
    lines, table = [], g.edge_table()
    for i, e in enumerate(g.edges):
        u = g.arc_params(i, spacing)
        c = e.spline(u)
        ids = [e.u]
        for p, uu in zip(c[1:-1], u[1:-1]):
            pts.append(p)
            u_arr.append(float(uu))
            node_score.append(np.nan)
            degree.append(2)
            is_node.append(0)
            ids.append(len(pts) - 1)
        ids.append(e.v)
        lines.append(ids)
    nv = len(g.nodes)
    cell = lambda vals_v, vals_l: np.r_[np.asarray(vals_v, float), np.asarray(vals_l, float)]  # noqa: E731
    write_vtp(path, np.asarray(pts), lines, verts=list(range(nv)),
              point_data=dict(is_node=(is_node, 'Int32'), u=(u_arr,), node_score=(np.nan_to_num(node_score, nan=-1),), degree=(degree, 'Int32')),
              cell_data=dict(edge_id=(cell([-1] * nv, range(len(g.edges))), 'Int32'),
                             edge_score=(cell([-1] * nv, [np.nan_to_num(e.score, nan=-1) for e in g.edges]),),
                             length_mm=(cell([0] * nv, [r['length_mm'] for r in table]),),
                             tortuosity=(cell([0] * nv, [min(r['tortuosity'], 1e6) for r in table]),),
                             controls=(cell([0] * nv, [len(e.controls) for e in g.edges]), 'Int32')),
              frame=g.meta.get('frame', ''))


def write_graph(path, pts, links, attrs=None, meta=None):
    """Point graph (straight links) as .json / .graphml / .npz / .vtp."""
    path = Path(path)
    pts = np.asarray(pts, float)
    attrs = attrs or {}
    if path.suffix == '.json':
        nodes = [dict(id=i, xyz=pts[i].tolist(), **{k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in attrs.items()}) for i in range(len(pts))]
        path.write_text(json.dumps(dict(meta or {}, nodes=nodes, edges=[dict(u=int(a), v=int(b)) for a, b in links])))
    elif path.suffix == '.graphml':
        import networkx as nx
        G = nx.Graph()
        for i, p in enumerate(pts):
            G.add_node(i, x=float(p[0]), y=float(p[1]), z=float(p[2]), **{k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in attrs.items()})
        G.add_edges_from((int(a), int(b)) for a, b in links)
        nx.write_graphml(G, path)
    elif path.suffix == '.npz':
        np.savez_compressed(path, points=pts, links=np.asarray(links, int).reshape(-1, 2), **{k: np.asarray(v) for k, v in attrs.items()})
    elif path.suffix == '.vtp':
        num = {k: (np.asarray(v, float),) for k, v in attrs.items() if np.asarray(v).dtype.kind in 'fiub'}
        write_vtp(path, pts, [[int(a), int(b)] for a, b in links], point_data=num, frame=(meta or {}).get('frame', ''))
    else:
        raise SystemExit(f'unknown extension {path.suffix}: use .json, .graphml, .npz or .vtp')


def graph_html(g, path, spacing, controls=False, offline=False):
    import plotly.graph_objects as go
    xs, ys, zs, txt = [], [], [], []
    for i, e in enumerate(g.edges):
        c = g.curve(i, spacing)
        xs += list(c[:, 0]) + [None]
        ys += list(c[:, 1]) + [None]
        zs += list(c[:, 2]) + [None]
        txt += [f'edge {i} ({e.u}-{e.v}), score {e.score:.2f}, {len(e.controls)} controls'] * len(c) + [None]
    deg = g.degree()
    data = [go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(width=5, color='#1d8a63'), text=txt, hoverinfo='text', name='edges (B-splines)'),
            go.Scatter3d(x=g.nodes[:, 0], y=g.nodes[:, 1], z=g.nodes[:, 2], mode='markers', name='nodes',
                         marker=dict(size=4, color=deg, colorscale='Viridis', colorbar=dict(title='degree')),
                         text=[f'node {i}, degree {deg[i]}, score {g.node_scores[i]:.2f}' for i in range(len(g.nodes))], hoverinfo='text')]
    if controls:
        cx, cy, cz = [], [], []
        for e in g.edges:
            cx += list(e.controls[:, 0]) + [None]
            cy += list(e.controls[:, 1]) + [None]
            cz += list(e.controls[:, 2]) + [None]
        data.append(go.Scatter3d(x=cx, y=cy, z=cz, mode='lines+markers', name='control polygons',
                                 line=dict(width=1, color='#999', dash='dot'), marker=dict(size=2, color='#999')))
    fig = go.Figure(data)
    fig.update_layout(title=f"{g.name} — {g.meta.get('frame', '')}", scene=dict(aspectmode='data', xaxis_title='mm', yaxis_title='mm', zaxis_title='mm'))
    fig.write_html(str(path), include_plotlyjs=True if offline else 'cdn')


def graph_mask(g, path, spacing, shape=None, image=None, dilate=0):
    """Centreline voxels. Uses the graph's own frame: voxel = xyz @ inv(voxel_to_mm).T (patch or volume grid)."""
    M = np.asarray(g.meta['voxel_to_mm'], float)
    if shape is None:
        if image is not None:
            import nibabel as nib
            shape = nib.load(str(image)).shape[:3]
        elif str(g.meta.get('frame', '')).startswith('patch'):
            shape = (64, 64, 64)
        else:
            raise SystemExit('mask of a volume: give --shape d h w or --image')
    mask = np.zeros(shape, np.uint8)
    pts = [g.nodes] + [g.curve(i, spacing) for i in range(len(g.edges))]
    vox = np.rint(np.concatenate(pts) @ np.linalg.inv(M).T).astype(int)
    ok = np.all((vox >= 0) & (vox < np.asarray(shape)), axis=1)
    mask[tuple(vox[ok].T)] = 1
    if dilate:
        from scipy.ndimage import binary_dilation
        r = int(dilate)
        ball = np.linalg.norm(np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1], axis=0) <= dilate
        mask = binary_dilation(mask, ball).astype(np.uint8)
    path = Path(path)
    if path.name.endswith('.nii.gz') or path.suffix == '.nii':
        import nibabel as nib
        aff = nib.load(str(image)).affine if image is not None else np.block([[M, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
        nib.save(nib.Nifti1Image(mask, aff), str(path))
    else:
        np.save(path, mask)
    return int(mask.sum())


# ---------------------------------------------------------------------------------------------------------- CLI
def summary(g):
    t = g.edge_table()
    deg = g.degree()
    L = [r['length_mm'] for r in t]
    return (f"{g.name}: {len(g.nodes)} nodes (ends {int((deg == 1).sum())}, junctions {int((deg >= 3).sum())}, isolated {int((deg == 0).sum())}), "
            f"{len(g.edges)} edges, total length {sum(L):.1f} mm, controls per edge {np.mean([r['controls'] for r in t]) if t else 0:.1f}, "
            f"frame: {g.meta.get('frame')}")


def run(cmd, g, out, a):
    if a.image:
        start = a.start
        if start is None and a.patch_index and g.meta.get('sample_id'):
            with open(a.patch_index) as f:
                row = next((r for r in csv.DictReader(f) if r['sample_id'] == g.meta['sample_id']), None)
            if row is None:
                raise SystemExit(f"{g.meta['sample_id']} not in {a.patch_index}")
            start = [int(row[k]) for k in ('start_d', 'start_h', 'start_w')]
        if start is None and str(g.meta.get('frame', '')).startswith('patch'):
            raise SystemExit('a patch needs its voxel start: --start d h w or --patch-index')
        if cmd != 'mask':
            g = g.to_world(a.image, start, a.lps)
    if cmd == 'info':
        print(summary(g))
    elif cmd == 'vtp':
        graph_vtp(g, out, a.spacing)
    elif cmd == 'dense':
        pts, links, kind, owner = g.dense(a.spacing if a.per_edge is None else None, a.per_edge)
        write_graph(out, pts, links, dict(is_node=np.asarray([k == 'node' for k in kind], int), edge=np.asarray(owner)),
                    meta=dict(format='densevesselgraph-dense/1', source=g.name, frame=g.meta.get('frame'), spacing_mm=a.spacing, per_edge=a.per_edge))
    elif cmd == 'straight':
        write_graph(out, g.nodes, [(e.u, e.v) for e in g.edges], dict(degree=g.degree(), score=np.nan_to_num(g.node_scores, nan=-1)),
                    meta=dict(format='densevesselgraph-straight/1', source=g.name, frame=g.meta.get('frame')))
    elif cmd == 'features':
        out = Path(out)
        for rows, p in ((g.edge_table(), out), (g.node_table(), out.with_name(out.stem + '-nodes.csv'))):
            with open(p, 'w', newline='') as f:
                if rows:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    elif cmd == 'html':
        graph_html(g, out, a.spacing, a.controls, a.offline)
    elif cmd == 'mask':
        n = graph_mask(g, out, min(a.spacing, 0.25), a.shape, a.image, a.dilate)
        print(f'{out}: {n} voxels')


EXT = dict(vtp='.vtp', dense='.vtp', straight='.vtp', features='.csv', html='.html', mask='.npy')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['info', 'vtp', 'dense', 'straight', 'features', 'html', 'mask'])
    ap.add_argument('graph', type=Path, help='.json (one graph) or .jsonl (one per line)')
    ap.add_argument('--out', type=Path, help='output file (directory with --all)')
    ap.add_argument('--sample', help='sample_id (patch) or patient (volume) to pick in a .jsonl')
    ap.add_argument('--index', type=int, help='line to pick in a .jsonl')
    ap.add_argument('--all', action='store_true', help='every graph of the file; --out is a directory')
    ap.add_argument('--spacing', type=float, default=0.5, help='sampling step along each edge, mm (default 0.5)')
    ap.add_argument('--per-edge', type=int, help='dense: this many points per edge instead of a spacing')
    ap.add_argument('--image', type=Path, help='NIfTI of the subject: write scanner coordinates (and the mask grid)')
    ap.add_argument('--start', type=int, nargs=3, help='voxel start of the patch in the image grid')
    ap.add_argument('--patch-index', type=Path, help='patch_index.csv of the cache: finds the start from the sample id')
    ap.add_argument('--lps', action='store_true', help='with --image: LPS instead of RAS (3D Slicer model convention)')
    ap.add_argument('--controls', action='store_true', help='html: also draw the control polygons')
    ap.add_argument('--offline', action='store_true', help='html: embed plotly (works without internet; ~4 MB)')
    ap.add_argument('--shape', type=int, nargs=3, help='mask: grid shape of a volume')
    ap.add_argument('--dilate', type=float, default=0, help='mask: ball radius in voxels')
    a = ap.parse_args()
    if a.command == 'info' and not (a.sample or a.index is not None or a.all):
        docs = read_docs(a.graph)
        gs = [VesselGraph.from_doc(d) for d in docs]
        print(f'{a.graph}: {len(gs)} graph(s), {sum(len(g.nodes) for g in gs)} nodes, {sum(len(g.edges) for g in gs)} edges; '
              f"format {FORMAT}, frame: {gs[0].meta.get('frame') if gs else '-'}")
        for g in gs[:5]:
            print('  ' + summary(g))
        return
    if a.all:
        if a.out is None:
            raise SystemExit('--all needs --out DIR')
        a.out.mkdir(parents=True, exist_ok=True)
        for d in read_docs(a.graph):
            g = VesselGraph.from_doc(d)
            ext = '.nii.gz' if a.command == 'mask' and a.image else EXT.get(a.command, '')
            run(a.command, g, a.out / f'{g.name}{ext}', a)
        return
    g = load(a.graph, a.sample, a.index)
    if a.command != 'info' and a.out is None:
        raise SystemExit('--out is required')
    run(a.command, g, a.out, a)


if __name__ == '__main__':
    main()
