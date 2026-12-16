#!/usr/bin/env python3
"""Load, check, convert, measure and view vessel graphs: format 'densevesselgraph/2' (7 Dec 2026; spec
docs/research/graph_format_v2_20261207.md, schema code in graph_format.py) and the legacy 'densevesselgraph-bspline/1'.

Input: .json (one graph), .jsonl (one graph per line, e.g. all validation patches of a run), or either gzipped (.gz).
Pick one graph with --sample <sample_id or subject> or --index <i>, or process all with --all (--out is then a directory).

Coordinates. /2: world RAS mm (scanner, nibabel convention) straight from the file; the grid (affine + grid_shape) is in
the file, so --image is not needed. --lps flips x and y on output (3D Slicer reads model files as LPS).
/1 (legacy): the graph's own frame (voxel @ voxel_to_mm, no scanner offset). --image IMAGE.nii.gz maps to scanner
coordinates (RAS; --lps for LPS) using the graph's voxel start (--start d h w; a volume starts at 0 0 0; for a patch
--patch-index patch_index.csv finds it from the sample id). Or convert once: `upgrade ... --image`.

Edges are B-splines (the model's own controls) or polylines (GT, baselines; optional radius per point). Every export
samples them every --spacing mm along the arc (or --per-edge N points).

Commands (each writes --out; the extension picks the format where several exist):
  info        summary of the file or of one graph
  validate    check /2 documents against the spec (errors and warnings; exit status 1 if any error)
  upgrade     /1 -> /2 (--image for volumes; patches: --start or --patch-index with --image, else a synthetic frame);
              a /2 input is rewritten as is (e.g. .json -> .json.gz)
  vtp         VTK PolyData (ParaView / 3D Slicer model): each edge a polyline sampled every --spacing mm, nodes as
              vertices; point data u / node score / degree / radius, cell data edge score / length / tortuosity / K
  markups     3D Slicer markups curves .mrk.json (Slicer 5, schema v1.0.3, coordinateSystem LPS): one Curve per edge
              (--group edge) or per branch between nodes of degree != 2 (--group branch); control points every --spacing
  mask        centreline voxels on the graph's own grid (/2: affine + grid_shape; --image: that image's grid instead);
              --dilate r adds a ball of r voxels; --tube draws a tube of the stored radii (mm; --default-radius where
              none); .nii.gz / .nii (affine of the grid) or .npy
  dense       dense centreline graph: every edge sampled every --spacing mm (or --per-edge N) and cut into straight links;
              .json / .graphml / .npz / .vtp
  straight    the sparse graph with straight edges (node to node); .json / .graphml / .vtp
  features    morphometry CSV tables: per edge (length, chord, tortuosity, curvature, controls / points, radius, score)
              and <out>-nodes.csv (kind, degree, score, radius, branching angles). `csv` is the same command
  swc         SWC (x y z in world RAS mm, or --lps): a forest rooted at an end node of each component; a graph with loops
              has each loop cut at one node (the closing edge's last point is a separate SWC point, not linked back), with
              a warning; radius per point from the file (--default-radius where none)
  html        interactive 3D view (plotly); --controls also draws B-spline control polygons
  compare     prediction vs reference (--ref REF.json, e.g. the GT): the prediction's vtp plus point data dist_to_ref_mm,
              ref_radius_mm, radius_error_mm (pred - ref), abs_radius_error_mm, has_ref (a reference sample within --within
              mm, default 2, with a radius); prints / --summary writes share within, radius MAE / bias (14 Dec 2026)
Importers (write a /2 file to --out; .json / .jsonl / .gz):
  import-source DIR      our GT source graph directory (nodes.csv, edges.csv, graph.vvg; world coordinates): polyline
                         edges, node kind from degree (isAtSampleBorder -> boundary); grid from --image (default: the
                         subject's seg/<name>.nii.gz found above DIR). --simplify 2.0: the scorer's 2 mm GT instead
                         (stitch_select_20261202.gt_of: simplify at 2 mm, nodes = vertices of degree != 2)
                         --radius-from-seg SEG: radii from SEG's 3^3 max-filtered EDT (mm) instead of the VVG
                         (IXI: the native seg = the T1 training target and scorer radius)
  import-swc FILE        SWC tree with radii; --swc-frame world (default, x y z RAS mm) | lps | voxel (indices of --image)
                         | brava (BRAVA tracer units, prepare_brava.swc_to_voxel + the NIfTI affine; needs --image)
  import-graphml FILE    GraphML with x, y, z per node (round trip of this tool's dense / straight GraphML: nodes,
                         edge order and orientation restored); other files: --contract makes degree-2 points edge interiors
  import-trexplorer PKL  Trexplorer Super predicted trees (val_compare dump: {'ids', 'preds'}, voxel frame of the seg):
                         nodes = points of degree != 2, edges = the chains between them; --subject ID or --all (.jsonl);
                         grid from --image or --source-root ROOT (ROOT/seg/<id>.nii.gz)

Examples, per software:
  3D Slicer model       vessel_graph_tool.py vtp g.json --lps --out g.vtp            (Add Data; LPS as Slicer expects)
  3D Slicer markups     vessel_graph_tool.py markups g.json --group branch --spacing 1 --out g.mrk.json
  ParaView              vessel_graph_tool.py vtp g.json --out g.vtp                  (RAS; colour by edge_score, degree)
  pred vs GT radius     vessel_graph_tool.py compare pred.json --ref gt.json --lps --out pred-vs-gt.vtp --summary s.json
  ITK-SNAP / Slicer     vessel_graph_tool.py mask g.json --tube --out g-mask.nii.gz  (on the graph's own grid)
  NetworkX              vessel_graph_tool.py dense g.json --spacing 1 --out g.graphml; or in Python (below)
  SWC viewers           vessel_graph_tool.py swc g.json --spacing 1 --out g.swc
  check a file          vessel_graph_tool.py validate run-graphs.jsonl.gz
  legacy /1 -> /2       vessel_graph_tool.py upgrade IXI-simp2-000001.json --image seg/000001.nii.gz --out 000001.json
  GT -> /2              vessel_graph_tool.py import-source SOURCES/graphs/adaptive/000273 --out gt-000273.json
  BRAVA SWC -> /2       vessel_graph_tool.py import-swc swc_files/BH0039.CNG.swc --swc-frame brava --image brains/BH0039.nii.gz --out BH0039.json

Python use:
    from vessel_graph_tool import load
    g = load('graphs.jsonl.gz', index=0)    # /2 or /1
    pts = g.curve(0, spacing=0.5)            # one edge, sampled every 0.5 mm (world RAS for /2)
    r = g.curve_radii(0, spacing=0.5)        # radii at those samples (polyline with radii) or None
    G = g.to_networkx(spacing=1.0)           # dense centreline graph as networkx (None: sparse, geometry on edges)
    table = g.edge_table()                   # list of dicts: length, tortuosity, curvature, ...
    doc = g.to_doc()                         # the /2 document (dict); graph_format.write_docs(path, doc) saves it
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_format as GF  # noqa: E402

FORMAT = GF.FORMAT_V1          # legacy name kept for importers of this module
FORMAT_V2 = GF.FORMAT
ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------- the graph
@dataclass
class Edge:
    u: int
    v: int
    knots: np.ndarray
    controls: np.ndarray
    score: float = float('nan')
    degree: int = 3
    kind: str = 'bspline'                  # 'bspline' or 'polyline'
    points: np.ndarray = None              # polyline: the stored points (controls are the same, consecutive duplicates removed)
    radii: np.ndarray = None               # polyline: radius per stored point (mm), nan where null; None: no radii
    traced: object = None
    extra: dict = field(default_factory=dict)

    @property
    def spline(self):
        return BSpline(self.knots, self.controls, self.degree)

    @classmethod
    def polyline(cls, u, v, points, radii=None, score=float('nan'), traced=None, extra=None):
        """A polyline is the degree-1 B-spline through its points with knots at the normalised arc length."""
        pts = np.asarray(points, float).reshape(-1, 3)
        r = None if radii is None else np.asarray([np.nan if x is None else x for x in radii], float)
        q, _ = GF._dedup(pts)
        if len(q) < 2:
            q = np.repeat(q[:1], 2, axis=0)
        cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        t = cum / cum[-1] if cum[-1] > 0 else np.linspace(0, 1, len(q))
        knots = np.r_[0., t, 1.]
        return cls(u, v, knots, q, score, 1, 'polyline', pts, r, traced, dict(extra or {}))

    def geometry(self):
        if self.kind == 'polyline':
            return GF.polyline(self.points, None if self.radii is None else self.radii)
        return GF.bspline(self.knots, self.controls, self.degree)


@dataclass
class VesselGraph:
    meta: dict
    nodes: np.ndarray                 # (N, 3)
    node_scores: np.ndarray           # (N,), nan where not stored
    edges: list = field(default_factory=list)
    node_kinds: list = None           # /2: stored kind per node
    node_radii: np.ndarray = None     # (N,), nan where null
    node_extra: list = None
    version: int = 1                  # 1: legacy frame; 2: world RAS

    # ---- construction
    @classmethod
    def from_doc(cls, doc):
        fmt = doc.get('format')
        if fmt == GF.FORMAT:
            return cls._from_v2(doc)
        if fmt != GF.FORMAT_V1:
            raise ValueError(f"not a {GF.FORMAT} or {GF.FORMAT_V1} graph: format = {fmt!r}")
        order = {n['id']: i for i, n in enumerate(doc['nodes'])}
        nodes = np.asarray([n['xyz'] for n in doc['nodes']], float).reshape(-1, 3)
        scores = np.asarray([n.get('score', np.nan) for n in doc['nodes']], float)
        edges = [Edge(order[e['u']], order[e['v']], np.asarray(e['spline']['knots'], float), np.asarray(e['spline']['controls'], float),
                      float(e.get('score', np.nan))) for e in doc['edges']]
        meta = {k: v for k, v in doc.items() if k not in ('nodes', 'edges')}
        return cls(meta, nodes, scores, edges)

    @classmethod
    def _from_v2(cls, doc):
        nan = lambda x: np.nan if x is None else float(x)  # noqa: E731
        nd = doc['nodes']
        nodes = np.asarray([n['xyz'] for n in nd], float).reshape(-1, 3)
        edges = []
        for e in doc['edges']:
            g = e['geometry']
            if g['type'] == 'polyline':
                edges.append(Edge.polyline(e['u'], e['v'], g['points'], g.get('radii'), nan(e.get('score')), e.get('traced'), e.get('extra')))
            else:
                edges.append(Edge(e['u'], e['v'], np.asarray(g['knots'], float), np.asarray(g['controls'], float), nan(e.get('score')),
                                  int(g.get('degree', 3)), 'bspline', None, None, e.get('traced'), dict(e.get('extra') or {})))
        meta = {k: v for k, v in doc.items() if k not in ('nodes', 'edges')}
        return cls(meta, nodes, np.asarray([nan(n.get('score')) for n in nd], float), edges,
                   [n.get('kind') for n in nd], np.asarray([nan(n.get('radius')) for n in nd], float),
                   [dict(n.get('extra') or {}) for n in nd], 2)

    def to_doc(self):
        """The /2 document of this graph (a /1 graph must be upgraded first: graph_format.upgrade_v1)."""
        if self.version != 2:
            raise ValueError('a /1 graph has no world frame: upgrade it (graph_format.upgrade_v1 or the upgrade command)')
        kinds = self.node_kinds or [None] * len(self.nodes)
        deg = self.degree()
        nodes = [GF.node(i, p, kinds[i] if kinds[i] == 'boundary' else GF.kind_of_degree(int(deg[i])), self.node_scores[i],
                         None if self.node_radii is None else self.node_radii[i], (self.node_extra or [{}] * len(self.nodes))[i])
                 for i, p in enumerate(self.nodes)]
        edges = [GF.edge(e.u, e.v, e.geometry(), e.score, e.traced, e.extra) for e in self.edges]
        doc = dict(self.meta, nodes=nodes, edges=edges)
        return {k: doc[k] for k in [k for k in GF.TOP_KEYS if k in doc] + [k for k in doc if k not in GF.TOP_KEYS]}

    @property
    def name(self):
        return str(self.meta.get('sample_id') or self.meta.get('patient') or self.meta.get('subject') or 'graph')

    @property
    def frame(self):
        return str(self.meta.get('frame', ''))

    def degree(self):
        d = np.zeros(len(self.nodes), int)
        for e in self.edges:
            d[e.u] += 1
            d[e.v] += 1
        return d

    def kinds(self):
        deg = self.degree()
        stored = self.node_kinds or [None] * len(self.nodes)
        return ['boundary' if stored[i] == 'boundary' else GF.kind_of_degree(int(deg[i])) for i in range(len(self.nodes))]

    # ---- geometry
    def curve(self, i, spacing=None, n=None):
        """Points of edge i: every `spacing` mm along the arc (ends included), or `n` points evenly in arc length."""
        e = self.edges[i]
        if e.kind == 'polyline':
            return GF.arc_sample(e.controls, spacing, n)[0]
        u = self.arc_params(i, spacing, n)
        return e.spline(u)

    def curve_radii(self, i, spacing=None, n=None):
        """Radii (mm) at the samples of curve(i, spacing, n), interpolated along the arc; None if the edge has none."""
        e = self.edges[i]
        if e.kind == 'bspline':
            r = e.extra.get('radius_mm')
            if r is None or len(r) < 2:
                return None
            r = np.asarray([np.nan if x is None else x for x in r], float)
            u = self.arc_params(i, spacing, n)
            return np.interp(u, np.linspace(0.0, 1.0, len(r)), r)
        if e.radii is None:
            return None
        q, r = GF._dedup(e.points, e.radii)
        if len(q) < 2:
            q, r = np.repeat(q[:1], 2, axis=0), np.repeat(r[:1], 2)
        return GF.arc_sample(q, spacing, n, r)[2]

    def arc_params(self, i, spacing=None, n=None, fine=1024):
        e = self.edges[i]
        if e.kind == 'polyline':  # the parameter is the normalised arc length already
            if n is None:
                n = max(2, int(math.ceil(self.length(i) / (spacing or 0.5))) + 1)
            return np.linspace(0, 1, n)
        uf = np.linspace(0, 1, fine)
        p = e.spline(uf)
        cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if n is None:
            n = max(2, int(math.ceil(cum[-1] / (spacing or 0.5))) + 1)
        return np.interp(np.linspace(0, cum[-1], n), cum, uf)

    def length(self, i):
        e = self.edges[i]
        if e.kind == 'polyline':
            return float(np.linalg.norm(np.diff(e.controls, axis=0), axis=1).sum())
        p = e.spline(np.linspace(0, 1, 1024))
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    def curvature(self, i, n=256):
        """Curvature (1/mm). B-spline: |c' x c''| / |c'|^3 at n parameters. Polyline: turning angle at each interior
        point divided by the mean length of its two segments (0 for a straight 2-point edge)."""
        e = self.edges[i]
        if e.kind == 'polyline':
            q = e.controls
            if len(q) < 3:
                return np.zeros(1)
            a, b = np.diff(q, axis=0)[:-1], np.diff(q, axis=0)[1:]
            la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
            ang = np.arccos(np.clip(np.einsum('ij,ij->i', a, b) / np.maximum(la * lb, 1e-12), -1, 1))
            return ang / np.maximum((la + lb) / 2, 1e-12)
        # s(u, nu=k) evaluates derivatives span by span; s.derivative(k) refuses splines with repeated interior knots,
        # which every stitched edge has (triple knot at each patch junction: continuous, a corner allowed)
        s = e.spline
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
        edges = []
        for e in self.edges:
            if e.kind == 'polyline':
                edges.append(Edge.polyline(e.u, e.v, f(e.points), e.radii, e.score, e.traced, e.extra))
            else:
                edges.append(Edge(e.u, e.v, e.knots, f(e.controls), e.score, e.degree, 'bspline', None, None, e.traced, e.extra))
        return VesselGraph(dict(self.meta, frame=tag), f(self.nodes), self.node_scores.copy(), edges, self.node_kinds,
                           self.node_radii, self.node_extra, self.version)

    def lps(self):
        """/2 graph with x and y negated (LPS, for 3D Slicer model files)."""
        return self.transformed(np.diag([-1., -1., 1.]), np.zeros(3), 'world LPS')

    def to_world(self, image, start=None, lps=False):
        """/1: scanner coordinates of the image (RAS as nibabel; LPS with lps=True). start: the graph's first voxel in the
        image grid (patch start; 0 for a volume). /2: already world RAS (image ignored)."""
        if self.version == 2:
            return self.lps() if lps else self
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

    def grid(self):
        """(affine 4x4, grid_shape) of a /2 graph."""
        return np.asarray(self.meta['affine'], float), [int(s) for s in self.meta['grid_shape']]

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

    def dense_links(self, spacing=None, per_edge=None):
        """(edge id, step along the edge) of each link of dense(): links of edge i in order from its u."""
        out = []
        for i in range(len(self.edges)):
            n = len(self.curve(i, spacing=spacing, n=per_edge))
            out += [(i, k) for k in range(n - 1)]
        return out

    def to_networkx(self, spacing=None, per_edge=None):
        """spacing / per_edge None: the sparse graph, each edge carrying its geometry and measures (a MultiGraph, since two
        vessels may join the same nodes). Else: the dense centreline graph with straight links."""
        import networkx as nx
        if spacing is None and per_edge is None:
            G = nx.MultiGraph(**{k: v for k, v in self.meta.items() if isinstance(v, (str, int, float))})
            kinds = self.kinds()
            for i, p in enumerate(self.nodes):
                G.add_node(i, x=float(p[0]), y=float(p[1]), z=float(p[2]), score=float(self.node_scores[i]), kind=kinds[i],
                           radius=float(self.node_radii[i]) if self.node_radii is not None else float('nan'))
            for i, e in enumerate(self.edges):
                G.add_edge(e.u, e.v, key=i, score=e.score, length=self.length(i), knots=e.knots, controls=e.controls,
                           geometry=e.kind, points=e.points, radii=e.radii)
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
            r = e.radii if e.radii is not None and np.isfinite(e.radii).any() else None
            rows.append(dict(edge=i, u=e.u, v=e.v, score=e.score, controls=len(e.controls), length_mm=L, chord_mm=chord,
                             tortuosity=L / chord if chord > 1e-9 else float('inf'),
                             curvature_mean_per_mm=float(k.mean()), curvature_max_per_mm=float(k.max()),
                             geometry=e.kind, traced=e.traced,
                             radius_mean_mm=float(np.nanmean(r)) if r is not None else float('nan')))
        return rows

    def node_table(self):
        deg = self.degree()
        inc = [[] for _ in self.nodes]
        for i, e in enumerate(self.edges):
            inc[e.u].append(i)
            inc[e.v].append(i)
        kinds = self.node_kinds or [None] * len(self.nodes)
        rows = []
        for n, p in enumerate(self.nodes):
            ts = [self.end_tangent(i, n) for i in inc[n]]
            angles = sorted(float(np.degrees(np.arccos(np.clip(ts[a] @ ts[b], -1, 1)))) for a in range(len(ts)) for b in range(a + 1, len(ts)))
            kind = 'end' if deg[n] == 1 else ('junction' if deg[n] >= 3 else ('isolated' if deg[n] == 0 else 'degree 2'))
            rows.append(dict(node=n, x=p[0], y=p[1], z=p[2], score=self.node_scores[n], degree=int(deg[n]),
                             kind='boundary' if kinds[n] == 'boundary' else kind,
                             branching_angles_deg=' '.join(f'{x:.1f}' for x in angles),
                             radius_mm=float(self.node_radii[n]) if self.node_radii is not None else float('nan')))
        return rows


# ---------------------------------------------------------------------------------------------------------- loading
def read_docs(path):
    return GF.read_docs(path)


def load(path, sample=None, index=None):
    docs = read_docs(path)
    if sample is not None:
        hit = [d for d in docs if str(sample) in (str(d.get('sample_id')), str(d.get('patient')), str(d.get('subject')))]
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


def graph_polydata(g, spacing):
    """Nodes as vertices + each edge as one polyline sampled from its geometry, sharing the node points (the first
    len(g.nodes) points are the nodes, in order). Returns (points, lines, verts, point_data, cell_data) for write_vtp."""
    pts = [p for p in g.nodes]
    u_arr, node_score, degree, is_node = [-1.0] * len(g.nodes), list(g.node_scores), list(g.degree()), [1] * len(g.nodes)
    has_r = (any(e.radii is not None or e.extra.get('radius_mm') is not None for e in g.edges)
             or (g.node_radii is not None and np.isfinite(g.node_radii).any()))
    radius = list(g.node_radii) if g.node_radii is not None else [np.nan] * len(g.nodes)
    lines, table = [], g.edge_table()
    for i, e in enumerate(g.edges):
        u = g.arc_params(i, spacing)
        c = g.curve(i, n=len(u))
        rr = g.curve_radii(i, n=len(u))
        ids = [e.u]
        for k, (p, uu) in enumerate(zip(c[1:-1], u[1:-1])):
            pts.append(p)
            u_arr.append(float(uu))
            node_score.append(np.nan)
            degree.append(2)
            is_node.append(0)
            radius.append(np.nan if rr is None else rr[k + 1])
            ids.append(len(pts) - 1)
        ids.append(e.v)
        lines.append(ids)
    nv = len(g.nodes)
    cell = lambda vals_v, vals_l: np.r_[np.asarray(vals_v, float), np.asarray(vals_l, float)]  # noqa: E731
    point_data = dict(is_node=(is_node, 'Int32'), u=(u_arr,), node_score=(np.nan_to_num(node_score, nan=-1),), degree=(degree, 'Int32'))
    if has_r:
        point_data['radius_mm'] = (np.nan_to_num(np.asarray(radius, float), nan=-1),)
    cell_data = dict(edge_id=(cell([-1] * nv, range(len(g.edges))), 'Int32'),
                     edge_score=(cell([-1] * nv, [np.nan_to_num(e.score, nan=-1) for e in g.edges]),),
                     length_mm=(cell([0] * nv, [r['length_mm'] for r in table]),),
                     tortuosity=(cell([0] * nv, [min(r['tortuosity'], 1e6) for r in table]),),
                     controls=(cell([0] * nv, [len(e.controls) for e in g.edges]), 'Int32'))
    return np.asarray(pts, float).reshape(-1, 3), lines, list(range(nv)), point_data, cell_data


def graph_vtp(g, path, spacing):
    """Nodes as vertices + each edge as one polyline sampled from its geometry (graph_polydata)."""
    pts, lines, verts, point_data, cell_data = graph_polydata(g, spacing)
    write_vtp(path, pts, lines, verts=verts, point_data=point_data, cell_data=cell_data, frame=g.frame)


def _graph_attrs(meta):
    """GraphML graph-level attributes (scalars; affine / grid_shape as JSON text)."""
    out = {k: v for k, v in (meta or {}).items() if isinstance(v, (str, int, float, bool)) and not isinstance(v, np.generic)}
    for k in ('affine', 'grid_shape'):
        if (meta or {}).get(k) is not None:
            out[k] = json.dumps(meta[k])
    return out


def write_graph(path, pts, links, attrs=None, meta=None, link_attrs=None):
    """Point graph (straight links) as .json / .graphml / .npz / .vtp. link_attrs: name -> one value per link."""
    path = Path(path)
    pts = np.asarray(pts, float)
    attrs = attrs or {}
    link_attrs = link_attrs or {}
    if path.suffix == '.json':
        nodes = [dict(id=i, xyz=pts[i].tolist(), **{k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in attrs.items()}) for i in range(len(pts))]
        edges = [dict(u=int(a), v=int(b), **{k: int(v[j]) for k, v in link_attrs.items()}) for j, (a, b) in enumerate(links)]
        path.write_text(json.dumps(dict(meta or {}, nodes=nodes, edges=edges)))
    elif path.suffix == '.graphml':
        import networkx as nx
        G = nx.Graph(**_graph_attrs(meta))
        for i, p in enumerate(pts):
            G.add_node(i, x=float(p[0]), y=float(p[1]), z=float(p[2]), **{k: (v[i].item() if hasattr(v[i], 'item') else v[i]) for k, v in attrs.items()})
        for j, (a, b) in enumerate(links):
            G.add_edge(int(a), int(b), **{k: int(v[j]) for k, v in link_attrs.items()})
        nx.write_graphml(G, path)
    elif path.suffix == '.npz':
        np.savez_compressed(path, points=pts, links=np.asarray(links, int).reshape(-1, 2), **{k: np.asarray(v) for k, v in attrs.items()},
                            **{f'link_{k}': np.asarray(v) for k, v in link_attrs.items()})
    elif path.suffix == '.vtp':
        num = {k: (np.asarray(v, float),) for k, v in attrs.items() if np.asarray(v).dtype.kind in 'fiub'}
        write_vtp(path, pts, [[int(a), int(b)] for a, b in links], point_data=num, frame=(meta or {}).get('frame', ''))
    else:
        raise SystemExit(f'unknown extension {path.suffix}: use .json, .graphml, .npz or .vtp')


def _grid_meta(g):
    """/2 grid and provenance carried into dense / straight outputs (GraphML graph attributes), so import-graphml can
    restore them."""
    if g.version != 2:
        return {}
    src = g.meta.get('source') or {}
    return dict({k: g.meta.get(k) for k in ('subject', 'affine', 'grid_shape')}, source_kind=src.get('kind'), source_method=src.get('method'))


def graph_html(g, path, spacing, controls=False, offline=False):
    import plotly.graph_objects as go
    xs, ys, zs, txt = [], [], [], []
    for i, e in enumerate(g.edges):
        c = g.curve(i, spacing)
        xs += list(c[:, 0]) + [None]
        ys += list(c[:, 1]) + [None]
        zs += list(c[:, 2]) + [None]
        txt += [f'edge {i} ({e.u}-{e.v}), score {e.score:.2f}, {len(e.controls)} {"controls" if e.kind == "bspline" else "points"}'] * len(c) + [None]
    deg = g.degree()
    data = [go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(width=5, color='#1d8a63'), text=txt, hoverinfo='text', name='edges'),
            go.Scatter3d(x=g.nodes[:, 0], y=g.nodes[:, 1], z=g.nodes[:, 2], mode='markers', name='nodes',
                         marker=dict(size=4, color=deg, colorscale='Viridis', colorbar=dict(title='degree')),
                         text=[f'node {i}, degree {deg[i]}, score {g.node_scores[i]:.2f}' for i in range(len(g.nodes))], hoverinfo='text')]
    if controls:
        cx, cy, cz = [], [], []
        for e in g.edges:
            if e.kind != 'bspline':
                continue
            cx += list(e.controls[:, 0]) + [None]
            cy += list(e.controls[:, 1]) + [None]
            cz += list(e.controls[:, 2]) + [None]
        data.append(go.Scatter3d(x=cx, y=cy, z=cz, mode='lines+markers', name='control polygons',
                                 line=dict(width=1, color='#999', dash='dot'), marker=dict(size=2, color='#999')))
    fig = go.Figure(data)
    fig.update_layout(title=f"{g.name} — {g.frame}", scene=dict(aspectmode='data', xaxis_title='mm', yaxis_title='mm', zaxis_title='mm'))
    fig.write_html(str(path), include_plotlyjs=True if offline else 'cdn')


def _ball(r):
    k = int(math.ceil(r))
    return np.linalg.norm(np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1], axis=0) <= r


def graph_mask(g, path, spacing, shape=None, image=None, dilate=0, tube=False, default_radius=None):
    """Centreline voxels (tube: voxels within the radius of a sample). /2: the graph's grid (affine, grid_shape), or the
    grid of `image` if given. /1: the graph's own frame, voxel = xyz @ inv(voxel_to_mm).T (patch or volume grid)."""
    if g.version == 2:
        if image is not None:
            import nibabel as nib
            img = nib.load(str(image))
            aff, shape = np.asarray(img.affine, float), img.shape[:3]
        else:
            aff, shape = g.grid()
        to_vox = lambda x: x @ np.linalg.inv(aff)[:3, :3].T + np.linalg.inv(aff)[:3, 3]  # noqa: E731
    else:
        M = np.asarray(g.meta['voxel_to_mm'], float)
        if shape is None:
            if image is not None:
                import nibabel as nib
                shape = nib.load(str(image)).shape[:3]
            elif g.frame.startswith('patch'):
                shape = (64, 64, 64)
            else:
                raise SystemExit('mask of a /1 volume: give --shape d h w or --image')
        aff = nib_affine = np.block([[M, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
        if image is not None:
            import nibabel as nib
            nib_affine = nib.load(str(image)).affine
        to_vox = lambda x: x @ np.linalg.inv(M).T  # noqa: E731
    shape = tuple(int(s) for s in shape)
    mask = np.zeros(shape, np.uint8)
    curves = [g.curve(i, spacing) for i in range(len(g.edges))]
    pts = np.concatenate([g.nodes] + curves) if curves else g.nodes
    vox = np.rint(to_vox(pts)).astype(int)
    ok = np.all((vox >= 0) & (vox < np.asarray(shape)), axis=1)
    mask[tuple(vox[ok].T)] = 1
    if tube:  # every sample with a radius: voxels whose centre lies within that radius (mm, world distances)
        A = aff[:3, :3]
        rad = [g.curve_radii(i, spacing) for i in range(len(g.edges))]
        nr = g.node_radii if g.node_radii is not None else np.full(len(g.nodes), np.nan)
        R = np.concatenate([nr] + [np.full(len(c), np.nan) if r is None else r for c, r in zip(curves, rad)])
        if default_radius is not None:
            R = np.where(np.isfinite(R), R, default_radius)
        cvox = to_vox(pts)
        step = np.linalg.norm(A, axis=0)  # mm per voxel along each axis
        for p, c, r in zip(pts, cvox, R):
            if not np.isfinite(r) or r <= 0:
                continue
            lo = np.maximum(np.floor(c - r / step).astype(int), 0)
            hi = np.minimum(np.ceil(c + r / step).astype(int) + 1, shape)
            if np.any(hi <= lo):
                continue
            grid = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1)
            w = grid @ A.T + aff[:3, 3]
            inside = np.linalg.norm(w - p, axis=-1) <= r
            mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= inside.astype(np.uint8)
    if dilate:
        from scipy.ndimage import binary_dilation
        mask = binary_dilation(mask, _ball(dilate)).astype(np.uint8)
    path = Path(path)
    if path.name.endswith('.nii.gz') or path.suffix == '.nii':
        import nibabel as nib
        out_aff = aff if g.version == 2 else nib_affine
        nib.save(nib.Nifti1Image(mask, out_aff), str(path))
    else:
        np.save(path, mask)
    return int(mask.sum())


# ------------------------------------------------------------------------------------------- markups / SWC writers
MARKUPS_SCHEMA = 'https://raw.githubusercontent.com/slicer/slicer/main/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#'


def edge_groups(g, group):
    """[(name, [(edge id, reversed)])]: one per edge, or per branch (edges chained through nodes of degree 2)."""
    if group == 'edge':
        return [(f'edge {i} ({e.u}-{e.v})', [(i, False)]) for i, e in enumerate(g.edges)]
    deg = g.degree()
    node_ids, chains = GF.graph_from_chains(g.nodes, [(e.u, e.v) for e in g.edges], anchors=np.flatnonzero(deg != 2))[:2]
    out = []
    for k, (iu, iv, path, links) in enumerate(chains):
        seq, cur = [], path[0]
        for li in links:
            e = g.edges[li]
            rev = e.u != cur
            seq.append((li, rev))
            cur = e.u if rev else e.v
        out.append((f'branch {k} ({path[0]}-{path[-1]}, {len(links)} edges)', seq))
    return out


def group_curve(g, seq, spacing):
    pts = []
    for li, rev in seq:
        c = g.curve(li, spacing)
        c = c[::-1] if rev else c
        pts.append(c if not pts else c[1:])
    return np.concatenate(pts)


def write_markups(g, path, spacing, group='edge'):
    """3D Slicer markups JSON (schema v1.0.3): one open Curve per edge / branch, positions in LPS mm."""
    flip = np.array([-1., -1., 1.]) if g.version == 2 or 'RAS' in g.frame else np.ones(3)
    markups = []
    for name, seq in edge_groups(g, group):
        c = group_curve(g, seq, spacing) * flip
        cps = [dict(id=str(k + 1), label=f'{name}-{k + 1}', description='', associatedNodeID='',
                    position=[float(x) for x in p], orientation=[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                    selected=True, locked=True, visibility=True, positionStatus='defined') for k, p in enumerate(c)]
        markups.append(dict(type='Curve', name=name, coordinateSystem='LPS', coordinateUnits='mm', locked=True,
                            fixedNumberOfControlPoints=False, labelFormat='%N-%d', lastUsedControlPointNumber=len(cps),
                            controlPoints=cps, measurements=[],
                            display=dict(visibility=True, opacity=1.0, color=[0.11, 0.54, 0.39], selectedColor=[0.11, 0.54, 0.39],
                                         propertiesLabelVisibility=False, pointLabelsVisibility=False, glyphScale=1.0,
                                         lineThickness=0.2)))
    Path(path).write_text(json.dumps({'@schema': MARKUPS_SCHEMA, 'markups': markups}))
    return len(markups)


def write_swc(g, path, spacing, default_radius=0.5, lps=False):
    """SWC forest. Each connected component is rooted at its first end node (else its first node) and walked
    breadth-first over the sparse graph; every edge is written as its samples (every `spacing` mm) chained child ->
    parent. An edge that closes a loop (its far node already written, or u == v) is cut there: its samples hang from
    the near node and its last point is written as a separate point at the far node's position, not linked to it.
    Returns the number of cut edges (0 for a forest)."""
    kinds = g.kinds()
    inc = [[] for _ in g.nodes]
    for i, e in enumerate(g.edges):
        inc[e.u].append(i)
        if e.v != e.u:
            inc[e.v].append(i)
    flip = np.array([-1., -1., 1.]) if lps else np.ones(3)
    nr = g.node_radii if g.node_radii is not None else np.full(len(g.nodes), np.nan)
    rad = lambda r: float(r) if r is not None and np.isfinite(r) else default_radius  # noqa: E731
    rows, swc_of, done_edge, cut = [], {}, set(), 0

    def add(p, r, parent, t=3):
        rows.append((len(rows) + 1, t, *(np.asarray(p, float) * flip), rad(r), parent))
        return len(rows)

    order = sorted(range(len(g.nodes)), key=lambda n: (kinds[n] != 'end', n))
    for root in order:
        if root in swc_of:
            continue
        swc_of[root] = add(g.nodes[root], nr[root], -1, 1)
        queue = [root]
        while queue:
            a = queue.pop(0)
            for i in inc[a]:
                if i in done_edge:
                    continue
                done_edge.add(i)
                e = g.edges[i]
                b = e.v if e.u == a else e.u
                c = g.curve(i, spacing)
                r = g.curve_radii(i, spacing)
                if e.u != a:
                    c, r = c[::-1], (None if r is None else r[::-1])
                parent = swc_of[a]
                for k in range(1, len(c) - 1):
                    parent = add(c[k], None if r is None else r[k], parent)
                if b in swc_of or e.u == e.v:
                    add(c[-1], nr[b] if r is None else r[-1], parent)  # loop cut: a free copy of the far end
                    cut += 1
                else:
                    swc_of[b] = add(g.nodes[b], nr[b], parent)
                    queue.append(b)
    with open(path, 'w') as f:
        f.write(f'# densevesselgraph -> SWC; subject {g.name}; frame {"world LPS" if lps else g.frame or "graph frame"} (mm)\n')
        f.write(f'# {len(g.nodes)} graph nodes, {len(g.edges)} edges sampled every {spacing} mm; root type 1, others 3\n')
        if cut:
            f.write(f'# APPROXIMATION: the graph has loops; {cut} edge(s) cut at their far node (last point written unlinked)\n')
        if g.version == 2:
            f.write(f"# affine {json.dumps(g.meta.get('affine'))} grid_shape {json.dumps(g.meta.get('grid_shape'))}\n")
        f.write('# id type x y z radius parent\n')
        for row in rows:
            f.write(f'{row[0]} {row[1]} {row[2]:.6f} {row[3]:.6f} {row[4]:.6f} {row[5]:.6f} {row[6]}\n')
    return cut


# ---------------------------------------------------------------------------------------------------------- importers
def _import_paths():
    for p in (str(ROOT), str(ROOT / 'scripts')):
        if p not in sys.path:
            sys.path.insert(0, p)


def _spacing_mm(affine):
    """Geometric mean voxel size (mm): converts radii given in voxels."""
    return float(np.prod(np.linalg.norm(np.asarray(affine, float)[:3, :3], axis=0)) ** (1 / 3))


def _find_seg(directory):
    name = Path(directory).name
    for parent in Path(directory).resolve().parents:
        cand = parent / 'seg' / f'{name}.nii.gz'
        if cand.is_file():
            return cand
    raise SystemExit(f'no seg/{name}.nii.gz above {directory}: give --image')


def doc_from_chains(subject, points, node_point_ids, chains, affine, grid_shape, src, radii=None, node_kind=None,
                    node_score=None, node_extra=None, edge_extra=None, **kw):
    """/2 document from world points + graph_from_chains output. radii (P,) mm or None."""
    nodes = []
    for i, p in enumerate(node_point_ids):
        nodes.append(GF.node(i, points[p], 'other', None if node_score is None else node_score[p],
                             None if radii is None else radii[p], None if node_extra is None else node_extra(p)))
    edges = []
    for k, (iu, iv, path) in enumerate(c[:3] for c in chains):
        geom = GF.polyline(points[path], None if radii is None else radii[path])
        edges.append(GF.edge(iu, iv, geom, extra=None if edge_extra is None else edge_extra(k, path)))
    doc = GF.new_doc(subject, nodes, edges, affine, grid_shape, src, **kw)
    GF.set_kinds(doc)
    if node_kind is not None:
        for i, p in enumerate(node_point_ids):
            if node_kind(p) == 'boundary':
                doc['nodes'][i]['kind'] = 'boundary'
    return doc


def read_source_graph(directory):
    """Our GT source graph (nodes.csv, edges.csv, graph.vvg[.gz]; world coordinates): (node ids, positions, radius,
    border flag, [(node1, node2, polyline, radii)]) with each polyline node1 -> samples -> node2 oriented and deduplicated
    exactly as audit_synthetic_mri_grid.SourceGraph._oriented_polyline."""
    import gzip
    directory = Path(directory)
    with open(directory / 'nodes.csv', newline='') as f:
        rows = list(csv.DictReader(f, delimiter=';'))
    ids = [int(float(r['id'])) for r in rows]
    pos = {i: np.asarray([float(r['pos_x']), float(r['pos_y']), float(r['pos_z'])]) for i, r in zip(ids, rows)}
    border = {i: str(r.get('isAtSampleBorder', '0')).strip().lower() in ('1', 'true') for i, r in zip(ids, rows)}
    with open(directory / 'edges.csv', newline='') as f:
        csv_edges = [(int(float(r['node1id'])), int(float(r['node2id']))) for r in csv.DictReader(f, delimiter=';')]
    vvg = directory / 'graph.vvg'
    if not vvg.is_file():
        vvg = directory / 'graph.vvg.gz'
    with (gzip.open(vvg, 'rt') if vvg.suffix == '.gz' else open(vvg)) as f:
        payload = json.load(f)
    nrad = {int(n['id']): n.get('radius') for n in payload['graph'].get('nodes', [])}
    remaining = {}
    for a, b in csv_edges:
        remaining.setdefault(tuple(sorted((a, b))), []).append((a, b))
    out = []
    for e in payload['graph']['edges']:
        n1, n2 = int(float(e['node1'])), int(float(e['node2']))
        if not remaining.get(tuple(sorted((n1, n2)))):
            raise ValueError(f'VVG centerline has no matching CSV edge: ({n1}, {n2})')
        remaining[tuple(sorted((n1, n2)))].pop()
        sv = e.get('skeletonVoxels', ())
        s = np.asarray([x['pos'] for x in sv], float).reshape(-1, 3)
        sr = np.asarray([np.nan if x.get('radius') is None else x['radius'] for x in sv], float)
        p1, p2 = pos[n1], pos[n2]
        if len(s):
            fwd = np.linalg.norm(s[0] - p1) + np.linalg.norm(s[-1] - p2)
            rev = np.linalg.norm(s[0] - p2) + np.linalg.norm(s[-1] - p1)
            if rev < fwd:
                s, sr = s[::-1], sr[::-1]
        r1 = np.nan if nrad.get(n1) is None else nrad[n1]
        r2 = np.nan if nrad.get(n2) is None else nrad[n2]
        P = [p1, *s, p2]
        R = [r1, *sr, r2]
        keep_p, keep_r = [P[0]], [R[0]]
        for p, r in zip(P[1:], R[1:]):
            if not np.allclose(p, keep_p[-1], atol=1e-9, rtol=0.0):
                keep_p.append(p)
                keep_r.append(r)
        out.append((n1, n2, np.asarray(keep_p), np.asarray(keep_r, float)))
    left = [x for v in remaining.values() for x in v]
    if left:
        raise ValueError(f'CSV edges have no matching VVG centerline ({len(left)} total): {left[:5]}')
    return ids, pos, nrad, border, out


def _radius_scale(directory, unit, affine):
    """mm per stored radius unit for a source graph, or None (radii dropped)."""
    if unit == 'none':
        return None
    if unit == 'mm':
        return 1.0
    # Check logical parents first (resampled roots symlink graphs/adaptive/<pid> into native sources) then resolved parents.
    parents = list(Path(directory).absolute().parents) + list(Path(directory).resolve().parents)
    if unit == 'voxel':
        for parent in parents:
            prov = parent / 'provenance.json'
            if prov.is_file():
                try:
                    data = json.loads(prov.read_text())
                    if 'native_voxel_radius_scale_mm' in data:
                        return float(data['native_voxel_radius_scale_mm'])
                except (ValueError, TypeError):
                    pass
                break
        return _spacing_mm(affine)
    for parent in parents:  # auto: the dataset's provenance.json says so
        prov = parent / 'provenance.json'
        if prov.is_file():
            if 'radius in mm' in prov.read_text():
                return 1.0
            break
    print('note: radius unit of this source graph unknown (no "radius in mm" in its provenance.json): radii not imported; '
          'use --radius-unit mm|voxel to import them', file=sys.stderr)
    return None


def import_source(directory, image=None, simplify_mm=None, radius_unit='auto', dataset=None, subject=None):
    directory = Path(directory)
    image = Path(image) if image else _find_seg(directory)
    affine, shape = GF.image_grid(image)
    subject = subject or directory.name
    if simplify_mm is not None:  # the scorer's GT: stitch_volume_20261112.volume_gt_dense + simplify, as stitch_select gt_of
        _import_paths()
        import stitch_volume_20261112 as S
        from scripts.audit_synthetic_mri_grid import SourceGraph
        from simplify_graph_caches_20261110 import simplify
        A = affine[:3, :3]
        full = SourceGraph.from_directory(directory).transformed(np.linalg.inv(affine))
        g = S.Volume()
        ids = {int(k): g.add(full.nodes[int(k)] @ A.T) for k in full.node_ids}
        for geo, poly in zip(full.edge_geometries, full.edge_polylines):
            g.chain(ids[int(geo.node1)], [q @ A.T for q in poly[1:-1]], ids[int(geo.node2)])
        ops = simplify(g, simplify_mm)[0]
        nodes, edges = g.graph()
        t = affine[:3, 3]
        nd = [GF.node(i, p + t, 'other') for i, p in enumerate(nodes)]
        ed = [GF.edge(a, b, GF.polyline(np.asarray(pl, float) + t)) for a, b, pl in edges]
        src = GF.source('gt', f'GT {simplify_mm:g} mm', postprocess=f'source graph simplified at {simplify_mm:g} mm '
                        '(simplify_graph_caches_20261110.simplify, nothing protected; nodes = vertices of degree != 2), '
                        'as stitch_select_20261202.gt_of', code='vessel_graph_tool.py import-source --simplify')
        doc = GF.new_doc(subject, nd, ed, affine, shape, src, dataset=dataset, image=image,
                         extra=dict(source_graph=str(directory), simplify_ops={k: int(v) for k, v in ops.items()}))
        return GF.set_kinds(doc)
    ids, pos, nrad, border, polys = read_source_graph(directory)
    scale = _radius_scale(directory, radius_unit, affine)
    index = {n: i for i, n in enumerate(ids)}
    nd = [GF.node(i, pos[n], 'other', None, None if scale is None or nrad.get(n) is None else nrad[n] * scale,
                  {'source_id': n}) for i, n in enumerate(ids)]
    ed = [GF.edge(index[a], index[b], GF.polyline(p, None if scale is None else r * scale)) for a, b, p, r in polys]
    src = GF.source('gt', 'GT source graph', postprocess='none (the source graph as stored; polylines node1 -> skeleton '
                    'voxels -> node2, oriented and deduplicated as audit_synthetic_mri_grid.SourceGraph)',
                    code='vessel_graph_tool.py import-source')
    doc = GF.new_doc(subject, nd, ed, affine, shape, src, dataset=dataset, image=image,
                     extra=dict(source_graph=str(directory), radius_scale_mm=scale))
    GF.set_kinds(doc)
    for i, n in enumerate(ids):
        if border[n]:
            doc['nodes'][i]['kind'] = 'boundary'
    return doc


def radii_from_seg(doc, seg):
    """Set every polyline point's radius and every node's radius (mm) of a /2 document from a vessel mask: the 3^3
    max-filtered Euclidean distance transform (mm) of `seg` > 0, read at the voxel nearest each point (world RAS through
    the inverse of seg's affine). This is the radius the IXI T1 models were trained and scored on (14 Dec 2026:
    t1_ixi_data_20261211.py iso-radius, t1_ixi_eval_20261211._gt_world_with_radius; pass the NATIVE-resolution seg).
    Bspline edges are left as they are. Returns the document, with extra.radius_source.
    Read at the stored skeleton points, not at the scorer's 0.5 mm arc samples: on IXI 000019 the means agree (0.877 vs
    0.884 mm); medians differ more (0.800 vs 0.927 mm) because the EDT takes discrete values on a 0.47 x 0.47 x 0.8 grid."""
    import nibabel as nib
    from scipy.ndimage import distance_transform_edt, maximum_filter
    img = nib.load(str(seg))
    vol = np.asarray(img.dataobj) > 0
    ridge = maximum_filter(distance_transform_edt(vol, sampling=img.header.get_zooms()[:3]).astype(np.float32), size=3)
    inv, shp = np.linalg.inv(img.affine), np.array(vol.shape)

    def at(p):
        v = np.clip(np.round(np.asarray(p, float).reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]).astype(int), 0, shp - 1)
        return ridge[v[:, 0], v[:, 1], v[:, 2]].astype(float)

    for e in doc['edges']:
        geo = e['geometry']
        if geo['type'] == 'polyline':
            geo['radii'] = [float(x) for x in at(geo['points'])]
    if doc['nodes']:
        for n, r in zip(doc['nodes'], at([n['xyz'] for n in doc['nodes']])):
            n['radius'] = float(r)
    doc.setdefault('extra', {})['radius_source'] = f'3^3 max-filtered EDT (mm) of {seg}, nearest voxel'
    return doc


def compare_graphs(g, h, out, spacing, within=2.0):
    """Prediction g against reference h (both /2, same frame): writes g as graph_polydata .vtp plus point data
    dist_to_ref_mm (to the nearest reference sample, every 0.25 mm along h), ref_radius_mm / radius_error_mm (pred - ref)
    / abs_radius_error_mm at that sample when it lies within `within` mm and both radii exist (else -1 / 0 / 0), and
    has_ref (1 there). Returns a summary over g's edge samples (nodes excluded): share within `within` mm, radius MAE and
    bias where has_ref, medians. Every sample along an edge is one --spacing step of arc, so the means are length-weighted."""
    from scipy.spatial import cKDTree
    q, r = [], []
    for i in range(len(h.edges)):
        c = h.curve(i, 0.25)
        rr = h.curve_radii(i, 0.25)
        q.append(c)
        r.append(np.full(len(c), np.nan) if rr is None else rr)
    q, r = np.concatenate(q), np.concatenate(r)
    pts, lines, verts, pd, cd = graph_polydata(g, spacing)
    d, j = cKDTree(q).query(pts)
    pr = np.asarray(pd['radius_mm'][0], float) if 'radius_mm' in pd else np.full(len(pts), -1.0)
    rr = r[j]
    ok = (d <= within) & np.isfinite(rr) & (pr >= 0)
    err = np.where(ok, pr - np.nan_to_num(rr), 0.0)
    pd.update(dist_to_ref_mm=(d,), ref_radius_mm=(np.where(ok, np.nan_to_num(rr), -1.0),), radius_error_mm=(err,),
              abs_radius_error_mm=(np.abs(err),), has_ref=(ok.astype(int), 'Int32'))
    write_vtp(out, pts, lines, verts=verts, point_data=pd, cell_data=cd, frame=g.frame)
    edge_pt = np.ones(len(pts), bool)
    edge_pt[:len(g.nodes)] = False
    near = d[edge_pt] <= within
    e_ok = ok[edge_pt]
    med = lambda x: float(np.median(x)) if len(x) else float('nan')  # noqa: E731
    return dict(pred_nodes=len(g.nodes), pred_edges=len(g.edges), ref_nodes=len(h.nodes), ref_edges=len(h.edges), spacing_mm=spacing,
                within_mm=within, edge_samples=int(edge_pt.sum()), share_within=float(near.mean()) if len(near) else float('nan'),
                radius_samples=int(e_ok.sum()), radius_mae_mm=float(np.abs(err[edge_pt][e_ok]).mean()) if e_ok.any() else float('nan'),
                radius_bias_mm=float(err[edge_pt][e_ok].mean()) if e_ok.any() else float('nan'),
                pred_radius_median_mm=med(pr[edge_pt][pr[edge_pt] >= 0]), ref_radius_median_mm=med(r[np.isfinite(r)]))


def read_swc(path):
    a = np.loadtxt(path, comments='#', ndmin=2)
    if a.shape[1] < 7:
        raise SystemExit(f'{path}: SWC rows need 7 columns (id type x y z radius parent)')
    return a[:, :7]


BRAVA_UNITS = 0.62  # prepare_brava.TRACER_UNITS_PER_VOXEL


def import_swc(path, image=None, frame='world', subject=None, dataset=None):
    a = read_swc(path)
    sid, types, xyz, r, parent = a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2:5].copy(), a[:, 5].copy(), a[:, 6].astype(int)
    lookup = {n: i for i, n in enumerate(sid)}
    links = [(lookup[p], i) for i, p in enumerate(parent) if p != -1 and p in lookup and lookup[p] != i]
    missing = sum(1 for p in parent if p != -1 and p not in lookup)
    affine, shape, note = None, None, None
    if image is not None:
        affine, shape = GF.image_grid(image)
    if frame == 'lps':
        xyz[:, :2] *= -1
    elif frame in ('voxel', 'brava'):
        if affine is None:
            raise SystemExit(f'--swc-frame {frame} needs --image')
        if frame == 'brava':  # prepare_brava.swc_to_voxel: tracer units (0.62 per voxel), axes (x, z, y), y and z flipped
            name = Path(path).name.split('.')[0].removesuffix('_ColorCoded')
            corr = json.loads((ROOT / 'docs/research/evidence/brava_preparation/orientation-corrections.json').read_text())
            import re
            m = re.fullmatch(r'(BG|BH|BI)0*(\d+)', name)
            canon = m[1] + f'{int(m[2]):04d}' if m else name
            reflect = corr['corrections'].get(canon, {}).get('reflect_x', corr.get('default_reflect_x', False))
            q = xyz[:, [0, 2, 1]] / BRAVA_UNITS
            q[:, 1] = shape[1] - 1 - q[:, 1]
            q[:, 2] = shape[2] - 1 + q[:, 2]
            if reflect:
                q[:, 0] = shape[0] - 1 - q[:, 0]
            xyz, r = q, r / BRAVA_UNITS
            note = f'BRAVA tracer units -> voxel (prepare_brava.swc_to_voxel, reflect_x={reflect}) -> world by the NIfTI affine'
        xyz = xyz @ affine[:3, :3].T + affine[:3, 3]
        r = r * _spacing_mm(affine)
        note = note or 'SWC x y z are voxel indices of the image; radii in voxels'
        note += '; radii x geometric-mean voxel size (mm)'
    if affine is None:  # no image: a 1 mm grid over the bounding box
        lo = np.floor(xyz.min(axis=0)) - 1 if len(xyz) else np.zeros(3)
        affine = np.eye(4)
        affine[:3, 3] = lo
        shape = [int(s) for s in np.ceil(xyz.max(axis=0) - lo).astype(int) + 2] if len(xyz) else [1, 1, 1]
        note = (note or '') + ' no image: grid = 1 mm voxels over the bounding box'
    node_ids, chains = GF.graph_from_chains(xyz, links)[:2]
    src = GF.source('gt', 'SWC tracing', postprocess=f'nodes = SWC points of degree != 2; frame {frame}',
                    code='vessel_graph_tool.py import-swc')

    def edge_extra(k, p):
        t = np.bincount(types[p[1:-1]] if len(p) > 2 else types[p]).argmax()
        return {'swc_type': int(t)}
    doc = doc_from_chains(subject or Path(path).name.split('.')[0], xyz, node_ids, chains, affine, shape, src, radii=r,
                          node_extra=lambda p: {'swc_id': int(sid[p]), 'swc_type': int(types[p])}, edge_extra=edge_extra,
                          dataset=dataset, image=image, extra=dict(swc=str(path), swc_frame=frame, note=note,
                                                                    swc_points=len(sid), missing_parents=missing))
    return doc


def import_graphml(path, image=None, contract=False, subject=None, dataset=None):
    """GraphML -> /2. This tool's dense GraphML: nodes are the points with is_node = 1, edges the chains between them,
    restored in order and orientation from the link attributes (edge, step, src); straight GraphML: every point a node, every
    link a 2-point edge. Other GraphML: every point a node unless --contract (degree-2 points become edge interiors)."""
    import networkx as nx
    G = nx.read_graphml(path)
    keys = list(G.nodes)
    pts = np.asarray([[float(G.nodes[k][c]) for c in 'xyz'] for k in keys], float).reshape(-1, 3)
    try:  # this tool writes integer ids: keep their order
        order = np.argsort([int(k) for k in keys], kind='stable')
    except ValueError:
        order = np.arange(len(keys))
    keys, pts = [keys[i] for i in order], pts[order]
    idx = {k: i for i, k in enumerate(keys)}
    links, lattr = [], []
    for a, b, d in G.edges(data=True):
        links.append((idx[a], idx[b]))
        lattr.append(d)
    ga = G.graph
    if 'LPS' in str(ga.get('frame', '')):  # written with --lps: back to RAS
        pts[:, :2] *= -1
    if any('is_node' in G.nodes[k] for k in keys):
        anchors = [i for i, k in enumerate(keys) if int(G.nodes[k].get('is_node', 0)) == 1]
    elif contract:
        anchors = None
    else:
        anchors = list(range(len(keys)))
    if 'affine' in ga and 'grid_shape' in ga:
        affine, shape = np.asarray(json.loads(ga['affine']), float), json.loads(ga['grid_shape'])
    elif image is not None:
        affine, shape = GF.image_grid(image)
    else:
        lo = np.floor(pts.min(axis=0)) - 1
        affine = np.eye(4)
        affine[:3, 3] = lo
        shape = [int(s) for s in np.ceil(pts.max(axis=0) - lo).astype(int) + 2]
    node_ids, chains = GF.graph_from_chains(pts, links, anchors=anchors)[:2]
    if lattr and all('edge' in d and 'step' in d for d in lattr):  # our dense / straight GraphML: restore order + direction
        fixed = []
        for iu, iv, path, li in chains:
            first = lattr[li[0]]
            steps = [lattr[j]['step'] for j in li]
            pos = int(np.argmin(steps))                     # the edge's first link: it must start at its 'src' point
            start = idx.get(str(lattr[li[pos]].get('src')))
            if start is not None and path[pos] != start and path[pos + 1] == start:
                iu, iv, path = iv, iu, path[::-1]
            elif start is None and steps[0] != min(steps):  # GraphML written before 'src' existed
                iu, iv, path = iv, iu, path[::-1]
            fixed.append((int(first['edge']), (iu, iv, path)))
        chains = [c for _, c in sorted(fixed, key=lambda t: t[0])]
    kind = ga.get('source_kind') if ga.get('source_kind') in GF.SOURCE_KINDS else 'gt'
    src = GF.source(kind, ga.get('source_method') or 'GraphML import', code='vessel_graph_tool.py import-graphml',
                    postprocess=f"GraphML import ({ga.get('format') or 'foreign GraphML'}): nodes = is_node points (this tool's "
                                "dense GraphML), every point (straight / default) or degree != 2 points (--contract)")
    score = None
    if keys and 'score' in G.nodes[keys[0]]:
        score = np.asarray([float(G.nodes[k].get('score', -1)) for k in keys])
        score = np.where(score < 0, np.nan, score)  # this tool writes -1 for 'no score'
    doc = doc_from_chains(subject or ga.get('subject') or Path(path).stem, pts, node_ids, chains, affine, shape, src,
                          node_score=score, dataset=dataset, image=None if image is None else str(image),
                          extra=dict(graphml=str(path), graphml_format=ga.get('format')))
    return doc


def import_trexplorer(pkl, subject=None, image=None, source_root=None, all_=False):
    """Trexplorer Super predicted trees (val_compare dump of Graph-Competitors .../val_compare_20261128.py: {'ids',
    'preds': [networkx DiGraph with node attribute 'position' (voxel of the seg NIfTI) and 'radius' (voxels)]}), as read by
    parse_volume_edges_20261130.tree_volume: undirected, nodes = points of degree != 2, edges = the chains between them."""
    import pickle
    d = pickle.loads(Path(pkl).read_bytes())
    ids = [f'{int(i):06d}' for i in d['ids']]
    want = ids if all_ else [f'{int(subject):06d}' if str(subject).isdigit() else str(subject)]
    docs = []
    for sid in want:
        if sid not in ids:
            raise SystemExit(f'{sid} not in {pkl} (ids {ids})')
        G = d['preds'][ids.index(sid)]
        img = Path(image) if (image and not all_) else Path(source_root) / 'seg' / f'{sid}.nii.gz' if source_root else None
        if img is None:
            raise SystemExit('import-trexplorer needs --image (one subject) or --source-root ROOT (ROOT/seg/<id>.nii.gz)')
        affine, shape = GF.image_grid(img)
        U = G.to_undirected()
        keys = list(U.nodes)
        idx = {k: i for i, k in enumerate(keys)}

        def xyz(v):
            if hasattr(v, 'detach'):
                v = v.detach().cpu().numpy()
            return np.asarray(v, float).reshape(3)
        vox = np.stack([xyz(U.nodes[k]['position']) for k in keys]) if keys else np.zeros((0, 3))
        world = vox @ affine[:3, :3].T + affine[:3, 3]
        rv = np.asarray([float(U.nodes[k].get('radius', np.nan)) for k in keys], float)
        has_r = np.isfinite(rv).any()
        radii = rv * _spacing_mm(affine) if has_r else None
        sc = np.asarray([np.nan if U.nodes[k].get('score') is None else float(U.nodes[k]['score']) for k in keys], float)
        links = [(idx[a], idx[b]) for a, b in U.edges() if a != b]
        node_ids, chains = GF.graph_from_chains(world, links)[:2]
        run = Path(str(d.get('checkpoint', ''))).parent.name or None
        src = GF.source('baseline', 'Trexplorer Super', run=run, operating_point=None,
                        postprocess='raw predicted tree (no cleaning); undirected; nodes = points of degree != 2',
                        code='vessel_graph_tool.py import-trexplorer')
        docs.append(doc_from_chains(sid, world, node_ids, chains, affine, shape, src, radii=radii, node_score=sc,
                                    node_extra=lambda p: {'trexplorer_id': str(keys[p])}, image=img,
                                    extra=dict(trexplorer_dump=str(pkl), epoch=d.get('epoch'), limits=d.get('limits'),
                                               checkpoint=d.get('checkpoint'), points=len(keys),
                                               radius_note='Trexplorer radius (voxels) x geometric-mean voxel size')))
    return docs


# ---------------------------------------------------------------------------------------------------------- CLI
def summary(g):
    t = g.edge_table()
    deg = g.degree()
    L = [r['length_mm'] for r in t]
    geo = sorted({e.kind for e in g.edges})
    src = g.meta.get('source') or {}
    extra = f", source: {src.get('kind')} / {src.get('method')}" if g.version == 2 else ''
    return (f"{g.name}: {len(g.nodes)} nodes (ends {int((deg == 1).sum())}, junctions {int((deg >= 3).sum())}, isolated {int((deg == 0).sum())}), "
            f"{len(g.edges)} edges ({'/'.join(geo) or '-'}), total length {sum(L):.1f} mm, controls per edge {np.mean([r['controls'] for r in t]) if t else 0:.1f}, "
            f"frame: {g.meta.get('frame')}{extra}")


def patch_start(g, a):
    start = a.start
    if start is None and a.patch_index and g.meta.get('sample_id'):
        with open(a.patch_index) as f:
            row = next((r for r in csv.DictReader(f) if r['sample_id'] == g.meta['sample_id']), None)
        if row is None:
            raise SystemExit(f"{g.meta['sample_id']} not in {a.patch_index}")
        start = [int(row[k]) for k in ('start_d', 'start_h', 'start_w')]
    return start


def run(cmd, g, out, a):
    if g.version == 2:
        if a.image and cmd != 'mask':
            print('note: --image ignored: /2 coordinates are world RAS already', file=sys.stderr)
        if a.lps and cmd not in ('mask', 'markups'):
            g = g.lps()
    elif a.image:
        start = patch_start(g, a)
        if start is None and g.frame.startswith('patch'):
            raise SystemExit('a patch needs its voxel start: --start d h w or --patch-index')
        if cmd != 'mask':
            g = g.to_world(a.image, start, a.lps)
    if cmd == 'info':
        print(summary(g))
    elif cmd == 'vtp':
        graph_vtp(g, out, a.spacing)
    elif cmd == 'compare':
        if not a.ref:
            raise SystemExit('compare needs --ref REF.json')
        h = load(a.ref)
        if g.version != 2 or h.version != 2:
            raise SystemExit('compare: both graphs must be /2 (world RAS); upgrade /1 files first')
        if a.lps:
            h = h.lps()
        res = dict(pred=str(a.graph), ref=str(a.ref), out=str(out), frame=g.frame, **compare_graphs(g, h, out, a.spacing, a.within))
        res = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in res.items()}
        print(json.dumps(res, indent=1))
        if a.summary:
            Path(a.summary).write_text(json.dumps(res, indent=1) + '\n')
    elif cmd == 'dense':
        pts, links, kind, owner = g.dense(a.spacing if a.per_edge is None else None, a.per_edge)
        el = np.asarray(g.dense_links(a.spacing if a.per_edge is None else None, a.per_edge), int).reshape(-1, 2)
        write_graph(out, pts, links, dict(is_node=np.asarray([k == 'node' for k in kind], int), edge=np.asarray(owner)),
                    meta=dict(format='densevesselgraph-dense/1', source=g.name, frame=g.meta.get('frame'), spacing_mm=a.spacing,
                              per_edge=a.per_edge, **_grid_meta(g)),
                    link_attrs=dict(edge=el[:, 0], step=el[:, 1], src=np.asarray([a for a, _ in links], int)))
    elif cmd == 'straight':
        write_graph(out, g.nodes, [(e.u, e.v) for e in g.edges], dict(degree=g.degree(), score=np.nan_to_num(g.node_scores, nan=-1)),
                    meta=dict(format='densevesselgraph-straight/1', source=g.name, frame=g.meta.get('frame'), **_grid_meta(g)),
                    link_attrs=dict(edge=np.arange(len(g.edges)), step=np.zeros(len(g.edges), int), src=np.asarray([e.u for e in g.edges], int)))
    elif cmd in ('features', 'csv'):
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
        n = graph_mask(g, out, min(a.spacing, 0.25), a.shape, a.image, a.dilate, a.tube, a.default_radius)
        print(f'{out}: {n} voxels')
    elif cmd == 'markups':
        if g.version != 2 and not a.image:
            print('warning: /1 graph without --image: markups positions are in the graph frame, not scanner LPS', file=sys.stderr)
        n = write_markups(g, out, a.spacing, a.group)
        print(f'{out}: {n} curves (LPS)')
    elif cmd == 'swc':
        cut = write_swc(g, out, a.spacing, a.default_radius if a.default_radius is not None else 0.5)
        if cut:
            print(f'warning: {g.name} has loops: {cut} edge(s) cut in the SWC tree (see the file header)', file=sys.stderr)


EXT = dict(vtp='.vtp', compare='.vtp', dense='.vtp', straight='.vtp', features='.csv', csv='.csv', html='.html', mask='.npy',
           markups='.mrk.json', swc='.swc')
EXPORTS = ['info', 'vtp', 'dense', 'straight', 'features', 'csv', 'html', 'mask', 'markups', 'swc', 'compare']
IMPORTS = ['import-source', 'import-swc', 'import-graphml', 'import-trexplorer']


def cmd_validate(a):
    docs = read_docs(a.graph)
    if a.sample is not None:
        docs = [d for d in docs if str(a.sample) in (str(d.get('sample_id')), str(d.get('subject')), str(d.get('patient')))]
    elif a.index is not None:
        docs = [docs[a.index]]
    n_err = n_warn = 0
    for i, d in enumerate(docs):
        E, W = GF.validate(d)
        n_err += len(E)
        n_warn += len(W)
        tag = d.get('sample_id') or d.get('subject') or d.get('patient') or f'#{i}'
        status = 'OK' if not E else 'INVALID'
        print(f"{tag}: {status} ({len(d.get('nodes', []))} nodes, {len(d.get('edges', []))} edges; {len(E)} errors, {len(W)} warnings)")
        for m in E:
            print(f'  error: {m}')
        for m in W:
            print(f'  warning: {m}')
    print(f'{a.graph}: {len(docs)} graph(s), {n_err} errors, {n_warn} warnings')
    return 1 if n_err else 0


def cmd_upgrade(a):
    docs = read_docs(a.graph)
    out = []
    for d in docs:
        if d.get('format') == GF.FORMAT:
            out.append(d)
            continue
        g = VesselGraph.from_doc(d)
        try:
            out.append(GF.upgrade_v1(d, image=a.image, start=patch_start(g, a), grid_shape=a.shape))
        except ValueError as err:
            raise SystemExit(f'{g.name}: {err}')
    GF.write_docs(a.out, out)
    for d in out:
        E, W = GF.validate(d)
        print(f"{d.get('sample_id') or d['subject']}: {len(E)} errors, {len(W)} warnings" + (f' ({E[0]})' if E else ''))
    print(f'wrote {a.out}: {len(out)} graph(s), format {GF.FORMAT}')


def cmd_import(a):
    if a.command == 'import-source':
        docs = [import_source(a.graph, a.image, a.simplify, 'none' if a.radius_from_seg else a.radius_unit, a.dataset, a.subject)]
        if a.radius_from_seg:
            docs = [radii_from_seg(docs[0], a.radius_from_seg)]
    elif a.command == 'import-swc':
        docs = [import_swc(a.graph, a.image, a.swc_frame, a.subject, a.dataset)]
    elif a.command == 'import-graphml':
        docs = [import_graphml(a.graph, a.image, a.contract, a.subject, a.dataset)]
    else:
        docs = import_trexplorer(a.graph, a.subject, a.image, a.source_root, a.all)
        for d in docs:
            d['dataset'] = a.dataset
    if len(docs) > 1 and not GF.is_jsonl(a.out):
        raise SystemExit(f'{len(docs)} graphs: --out must be .jsonl or .jsonl.gz')
    GF.write_docs(a.out, docs)
    for d in docs:
        E, W = GF.validate(d)
        print(f"{d['subject']}: {len(d['nodes'])} nodes, {len(d['edges'])} edges; {len(E)} errors, {len(W)} warnings"
              + (f' ({E[0]})' if E else '') + (f' ({W[0]})' if W else ''))
    print(f'wrote {a.out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=EXPORTS + ['validate', 'upgrade'] + IMPORTS)
    ap.add_argument('graph', type=Path, help='.json / .jsonl (.gz) graph file; for import-*: the source file or directory')
    ap.add_argument('--out', type=Path, help='output file (directory with --all)')
    ap.add_argument('--sample', help='sample_id (patch) or subject / patient (volume) to pick in a .jsonl')
    ap.add_argument('--index', type=int, help='line to pick in a .jsonl')
    ap.add_argument('--all', action='store_true', help='every graph of the file; --out is a directory (import-trexplorer: a .jsonl)')
    ap.add_argument('--spacing', type=float, default=0.5, help='sampling step along each edge, mm (default 0.5)')
    ap.add_argument('--per-edge', type=int, help='dense: this many points per edge instead of a spacing')
    ap.add_argument('--image', type=Path, help='NIfTI: /1 -> scanner coordinates / upgrade; mask grid; importers: the grid')
    ap.add_argument('--start', type=int, nargs=3, help='/1 patch: voxel start in the image grid')
    ap.add_argument('--patch-index', type=Path, help='/1 patch: patch_index.csv of the cache, finds the start from the sample id')
    ap.add_argument('--lps', action='store_true', help='output LPS (x, y negated) instead of RAS (3D Slicer model convention)')
    ap.add_argument('--controls', action='store_true', help='html: also draw the control polygons')
    ap.add_argument('--offline', action='store_true', help='html: embed plotly (works without internet; ~4 MB)')
    ap.add_argument('--shape', type=int, nargs=3, help='mask of a /1 volume: grid shape; upgrade of a /1 patch: its grid shape')
    ap.add_argument('--dilate', type=float, default=0, help='mask: ball radius in voxels')
    ap.add_argument('--tube', action='store_true', help='mask: tube of the stored radii (mm)')
    ap.add_argument('--default-radius', type=float, help='mask --tube / swc: radius (mm) where none is stored (swc default 0.5)')
    ap.add_argument('--group', choices=['edge', 'branch'], default='edge', help='markups: one curve per edge or per branch')
    ap.add_argument('--simplify', type=float, help='import-source: the scorer GT simplified at this scale (mm), e.g. 2.0')
    ap.add_argument('--radius-unit', choices=['auto', 'mm', 'voxel', 'none'], default='auto', help='import-source: radius unit of the VVG')
    ap.add_argument('--radius-from-seg', type=Path, help='import-source: radii (mm) from this mask instead of the VVG: 3^3 max-filtered EDT '
                    'at each point (radii_from_seg; IXI: the native seg, as the T1 training target and scorer)')
    ap.add_argument('--ref', type=Path, help='compare: the reference graph (.json; e.g. the GT from import-source)')
    ap.add_argument('--within', type=float, default=2.0, help='compare: max distance (mm) to the reference for a radius error (default 2)')
    ap.add_argument('--summary', type=Path, help='compare: also write the summary JSON here')
    ap.add_argument('--swc-frame', choices=['world', 'lps', 'voxel', 'brava'], default='world', help='import-swc: coordinates of the SWC')
    ap.add_argument('--contract', action='store_true', help='import-graphml: degree-2 points become edge interiors')
    ap.add_argument('--subject', help='importers: subject id (import-trexplorer: which volume)')
    ap.add_argument('--dataset', help='importers: dataset / plan entry name')
    ap.add_argument('--source-root', type=Path, help='import-trexplorer: dataset sources root holding seg/<id>.nii.gz')
    a = ap.parse_args()
    if a.command == 'validate':
        raise SystemExit(cmd_validate(a))
    if a.command in ('upgrade',) + tuple(IMPORTS):
        if a.out is None:
            raise SystemExit('--out is required')
        return cmd_upgrade(a) if a.command == 'upgrade' else cmd_import(a)
    if a.command == 'info' and not (a.sample or a.index is not None or a.all):
        docs = read_docs(a.graph)
        gs = [VesselGraph.from_doc(d) for d in docs]
        print(f'{a.graph}: {len(gs)} graph(s), {sum(len(g.nodes) for g in gs)} nodes, {sum(len(g.edges) for g in gs)} edges; '
              f"format {docs[0].get('format') if docs else '-'}, frame: {gs[0].meta.get('frame') if gs else '-'}")
        for g in gs[:5]:
            print('  ' + summary(g))
        return
    if a.all:
        if a.out is None:
            raise SystemExit('--all needs --out DIR')
        a.out.mkdir(parents=True, exist_ok=True)
        for d in read_docs(a.graph):
            g = VesselGraph.from_doc(d)
            ext = '.nii.gz' if a.command == 'mask' and (a.image or g.version == 2) else EXT.get(a.command, '')
            run(a.command, g, a.out / f'{g.name}{ext}', a)
        return
    g = load(a.graph, a.sample, a.index)
    if a.command != 'info' and a.out is None:
        raise SystemExit('--out is required')
    run(a.command, g, a.out, a)


if __name__ == '__main__':
    main()
