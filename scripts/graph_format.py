#!/usr/bin/env python3
"""Graph file format 'densevesselgraph/2' (decided 7 Dec 2026): read / write, validation, edge geometry, /1 upgrade.

Specification: docs/research/graph_format_v2_20261207.md. Used by vessel_graph_tool.py (the conversion tool) and by any
script that writes or checks /2 files:

    from graph_format import read_docs, write_docs, validate, new_doc, node, edge, polyline, bspline
    errors, warnings = validate(doc)

Only numpy (+ scipy for B-spline evaluation, + nibabel for upgrade with an image) is needed.
"""
import datetime
import gzip
import json
import math
from pathlib import Path

import numpy as np

FORMAT = 'densevesselgraph/2'
FORMAT_V1 = 'densevesselgraph-bspline/1'
FRAME = 'world RAS'
UNITS = 'mm'
NODE_KINDS = ('boundary', 'isolated', 'end', 'other', 'junction')
SOURCE_KINDS = ('prediction', 'gt', 'baseline')
ENDPOINT_TOL = 1e-4   # mm, first / last control or point vs node xyz
GRID_TOL = 1.0        # voxel, node inside the grid (warning only)
TOP_KEYS = ('format', 'subject', 'sample_id', 'dataset', 'source', 'units', 'frame', 'affine', 'grid_shape', 'image',
            'grid_origin_voxel', 'nodes', 'edges', 'extra')
REQUIRED_TOP = ('format', 'subject', 'source', 'units', 'frame', 'affine', 'grid_shape', 'nodes', 'edges')
EXPECTED_TOP = ('sample_id', 'dataset', 'image', 'grid_origin_voxel')   # missing: warning
SOURCE_KEYS = ('kind', 'method', 'run', 'operating_point', 'postprocess', 'created', 'code')


# ------------------------------------------------------------------------------------------------ files
def _open(path, mode):
    path = str(path)
    return gzip.open(path, mode + 't', encoding='utf-8') if path.endswith('.gz') else open(path, mode, encoding='utf-8')


def is_jsonl(path):
    return str(path).endswith('.jsonl') or str(path).endswith('.jsonl.gz')


def read_docs(path):
    """List of graph documents of a .json / .jsonl / .json.gz / .jsonl.gz file (any format version)."""
    with _open(path, 'r') as f:
        if is_jsonl(path):
            return [json.loads(line) for line in f if line.strip()]
        doc = json.load(f)
    return doc if isinstance(doc, list) else [doc]


def write_docs(path, docs):
    """.json: exactly one graph; .jsonl: one per line; '.gz' suffix gzips. Floats keep full precision (repr)."""
    docs = [docs] if isinstance(docs, dict) else list(docs)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _open(path, 'w') as f:
        if is_jsonl(path):
            for d in docs:
                f.write(json.dumps(d, allow_nan=False) + '\n')
        else:
            if len(docs) != 1:
                raise ValueError(f'{path}: a .json file holds one graph ({len(docs)} given); use .jsonl')
            f.write(json.dumps(docs[0], allow_nan=False) + '\n')


# ------------------------------------------------------------------------------------------------ construction
def _num(x):
    """JSON number or null (nan / None -> null)."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else x


def _xyz(p):
    return [float(v) for v in np.asarray(p, float).reshape(3)]


def kind_of_degree(d):
    return 'isolated' if d == 0 else 'end' if d == 1 else 'other' if d == 2 else 'junction'


def degrees(n_nodes, edges):
    """Degree per node; a closed loop (u == v) counts 2 at its node."""
    d = np.zeros(n_nodes, int)
    for e in edges:
        u, v = (e['u'], e['v']) if isinstance(e, dict) else (e[0], e[1])
        d[u] += 1
        d[v] += 1
    return d


def polyline(points, radii=None):
    g = {'type': 'polyline', 'points': [_xyz(p) for p in np.asarray(points, float).reshape(-1, 3)]}
    if radii is not None:
        g['radii'] = [_num(r) for r in np.asarray(radii, float).ravel()]
    return g


def bspline(knots, controls, degree=3):
    return {'type': 'bspline', 'degree': int(degree), 'knots': [float(k) for k in np.asarray(knots, float).ravel()],
            'controls': [_xyz(p) for p in np.asarray(controls, float).reshape(-1, 3)]}


def node(i, xyz, kind, score=None, radius=None, extra=None):
    return {'id': int(i), 'xyz': _xyz(xyz), 'kind': kind, 'score': _num(score), 'radius': _num(radius), 'extra': extra or {}}


def edge(u, v, geometry, score=None, traced=None, extra=None):
    return {'u': int(u), 'v': int(v), 'score': _num(score), 'traced': None if traced is None else bool(traced),
            'geometry': geometry, 'extra': extra or {}}


def source(kind, method, run=None, operating_point=None, postprocess=None, code=None, created=None):
    return {'kind': kind, 'method': method, 'run': run, 'operating_point': operating_point, 'postprocess': postprocess,
            'created': created or datetime.date.today().isoformat(), 'code': code}


def new_doc(subject, nodes, edges, affine, grid_shape, src, dataset=None, sample_id=None, image=None,
            grid_origin_voxel=None, extra=None):
    return {'format': FORMAT, 'subject': str(subject), 'sample_id': sample_id, 'dataset': dataset, 'source': src,
            'units': UNITS, 'frame': FRAME, 'affine': np.asarray(affine, float).reshape(4, 4).tolist(),
            'grid_shape': [int(s) for s in grid_shape], 'image': None if image is None else str(image),
            'grid_origin_voxel': None if grid_origin_voxel is None else [int(s) for s in grid_origin_voxel],
            'nodes': nodes, 'edges': edges, 'extra': extra or {}}


def set_kinds(doc):
    """Node kinds from the degree (boundary kept)."""
    d = degrees(len(doc['nodes']), doc['edges'])
    for n in doc['nodes']:
        if n.get('kind') != 'boundary':
            n['kind'] = kind_of_degree(int(d[n['id']]))
    return doc


def graph_from_chains(points, links, anchors=None):
    """Contract a point graph into nodes + polyline chains.

    points (P, 3); links [(a, b)] undirected; anchors: point ids that must be nodes (default: degree != 2).
    Returns (node point ids, [(iu, iv, [point ids from u to v], [link ids in order])]) with iu / iv indices into the node list. A cycle with
    no anchor becomes a closed loop (u == v) on its smallest point id. Parallel links are kept as separate chains."""
    P = len(points)
    adj = [[] for _ in range(P)]
    for k, (a, b) in enumerate(links):
        adj[a].append((b, k))
        adj[b].append((a, k))
    deg = np.asarray([len(x) for x in adj], int)
    anchor = deg != 2 if anchors is None else np.zeros(P, bool)
    if anchors is not None:
        anchor[list(anchors)] = True
        anchor |= deg != 2
    used = np.zeros(len(links), bool)
    node_ids = [int(i) for i in np.flatnonzero(anchor)]
    chains = []

    def walk(start, nxt, k):
        path, ks, cur = [start, nxt], [k], nxt
        used[k] = True
        while not anchor[cur]:
            cand = [(n, kk) for n, kk in adj[cur] if not used[kk]]
            if not cand:  # cannot happen for a consistent graph: a non-anchor has two links
                break
            n, kk = cand[0]
            used[kk] = True
            path.append(n)
            ks.append(kk)
            cur = n
        return path, ks

    for a in node_ids:
        for n, k in sorted(adj[a], key=lambda t: (t[0], t[1])):
            if not used[k]:
                chains.append(walk(a, n, k))
    for s in range(P):  # rings without any anchor
        if not anchor[s] and any(not used[k] for _, k in adj[s]):
            anchor[s] = True
            node_ids.append(s)
            n, k = sorted(((n, k) for n, k in adj[s] if not used[k]))[0]
            chains.append(walk(s, n, k))
    index = {p: i for i, p in enumerate(node_ids)}
    return node_ids, [(index[c[0]], index[c[-1]], c, ks) for c, ks in chains]


# ------------------------------------------------------------------------------------------------ geometry
def _dedup(points, radii=None, tol=0.0):
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > tol]
    return points[keep], (None if radii is None else radii[keep])


def arc_sample(points, spacing=None, n=None, values=None):
    """Points of a polyline every `spacing` mm along its arc (ends included; ceil(L / spacing) intervals), or n points
    evenly in arc length. values (P,) are interpolated the same way. Returns (samples, t in [0, 1], values or None)."""
    p = np.asarray(points, float).reshape(-1, 3)
    cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if n is None:
        n = max(2, int(math.ceil(cum[-1] / (spacing or 0.5))) + 1)
    if cum[-1] <= 0:
        t = np.linspace(0, 1, n)
        return np.repeat(p[:1], n, axis=0), t, (None if values is None else np.repeat(np.asarray(values, float)[:1], n))
    s = np.linspace(0, cum[-1], n)
    out = np.stack([np.interp(s, cum, p[:, k]) for k in range(3)], 1)
    return out, s / cum[-1], (None if values is None else np.interp(s, cum, np.asarray(values, float)))


def eval_bspline(geom, t, nu=0):
    from scipy.interpolate import BSpline
    return BSpline(np.asarray(geom['knots'], float), np.asarray(geom['controls'], float), int(geom.get('degree', 3)))(t, nu=nu)


def geometry_points(geom, spacing=None, n=None, fine=1024):
    """(samples (S, 3), radii (S,) or None) of a geometry, evenly spaced in arc length."""
    if geom['type'] == 'polyline':
        r = geom.get('radii')
        r = None if r is None else np.asarray([np.nan if x is None else x for x in r], float)
        pts, _, rr = arc_sample(geom['points'], spacing, n, r)
        return pts, rr
    uf = np.linspace(0, 1, fine)
    p = eval_bspline(geom, uf)
    cum = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if n is None:
        n = max(2, int(math.ceil(cum[-1] / (spacing or 0.5))) + 1)
    return eval_bspline(geom, np.interp(np.linspace(0, cum[-1], n), cum, uf)), None


def transform_geometry(geom, M, t):
    """Affine map x -> M x + t of a geometry (exact for B-splines: controls transform)."""
    M, t = np.asarray(M, float), np.asarray(t, float)
    g = dict(geom)
    key = 'points' if geom['type'] == 'polyline' else 'controls'
    g[key] = (np.asarray(geom[key], float) @ M.T + t).tolist()
    return g


# ------------------------------------------------------------------------------------------------ validation
def _finite(x):
    try:
        return bool(np.all(np.isfinite(np.asarray(x, float))))
    except (TypeError, ValueError):
        return False


def _is_xyz(p):
    return isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p) and _finite(p)


def _opt_num(x):
    return x is None or (isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x))


def validate(doc, max_messages=50):
    """(errors, warnings): lists of strings. Errors break the spec; warnings flag suspicious but legal content."""
    E, W = [], []

    def err(msg):
        E.append(msg)

    if not isinstance(doc, dict):
        return ['document is not a JSON object'], []
    for k in REQUIRED_TOP:
        if k not in doc:
            err(f'missing top-level key {k!r}')
    for k in EXPECTED_TOP:
        if k not in doc:
            W.append(f'missing top-level key {k!r} (expected, null allowed)')
    for k in doc:
        if k not in TOP_KEYS:
            W.append(f'unknown top-level key {k!r} (free metadata belongs in "extra")')
    if doc.get('format') != FORMAT:
        err(f"format is {doc.get('format')!r}, expected {FORMAT!r}")
    if 'units' in doc and doc['units'] != UNITS:
        err(f"units is {doc['units']!r}, expected 'mm'")
    if 'frame' in doc and doc['frame'] != FRAME:
        err(f"frame is {doc['frame']!r}, expected {FRAME!r}")
    if 'subject' in doc and not isinstance(doc['subject'], str):
        err('subject must be a string')
    for k in ('sample_id', 'dataset', 'image'):
        if doc.get(k) is not None and not isinstance(doc[k], str):
            err(f'{k} must be a string or null')
    if 'extra' in doc and not isinstance(doc['extra'], dict):
        err('extra must be an object')
    src = doc.get('source')
    if 'source' in doc:
        if not isinstance(src, dict):
            err('source must be an object')
        else:
            if src.get('kind') not in SOURCE_KINDS:
                err(f"source.kind is {src.get('kind')!r}, expected one of {SOURCE_KINDS}")
            for k in SOURCE_KEYS[1:]:
                if k not in src:
                    W.append(f'source.{k} missing')
            op = src.get('operating_point')
            if op is not None and not isinstance(op, dict):
                err('source.operating_point must be an object or null')
    # grid
    Ainv, shape = None, None
    A = doc.get('affine')
    if 'affine' in doc:
        try:
            A = np.asarray(A, float)
            if A.shape != (4, 4) or not np.all(np.isfinite(A)):
                raise ValueError
            if not np.allclose(A[3], [0, 0, 0, 1]):
                err(f'affine last row is {A[3].tolist()}, expected [0, 0, 0, 1]')
            if abs(np.linalg.det(A[:3, :3])) < 1e-12:
                err('affine is not invertible')
            else:
                Ainv = np.linalg.inv(A)
        except (TypeError, ValueError):
            err('affine must be a finite 4x4 list of numbers')
    gs = doc.get('grid_shape')
    if 'grid_shape' in doc:
        if not (isinstance(gs, list) and len(gs) == 3 and all(isinstance(s, int) and not isinstance(s, bool) and s > 0 for s in gs)):
            err(f'grid_shape must be 3 positive integers, got {gs!r}')
        else:
            shape = np.asarray(gs, float)
    go = doc.get('grid_origin_voxel')
    if go is not None and not (isinstance(go, list) and len(go) == 3 and all(isinstance(s, int) and not isinstance(s, bool) for s in go)):
        err(f'grid_origin_voxel must be 3 integers or null, got {go!r}')
    # nodes
    nodes = doc.get('nodes')
    if not isinstance(nodes, list):
        if 'nodes' in doc:
            err('nodes must be a list')
        nodes = []
    xyz = np.full((len(nodes), 3), np.nan)
    ok_ids = True
    for i, n in enumerate(nodes):
        if not isinstance(n, dict):
            err(f'node {i}: not an object')
            ok_ids = False
            continue
        if n.get('id') != i or isinstance(n.get('id'), bool):
            err(f"node at position {i}: id {n.get('id')!r} (ids must be 0..N-1 in list order)")
            ok_ids = False
        if not _is_xyz(n.get('xyz')):
            err(f"node {i}: xyz must be 3 finite numbers, got {n.get('xyz')!r}")
        else:
            xyz[i] = n['xyz']
        if n.get('kind') not in NODE_KINDS:
            err(f"node {i}: kind {n.get('kind')!r} not in {NODE_KINDS}")
        for k in ('score', 'radius'):
            if not _opt_num(n.get(k)):
                err(f'node {i}: {k} must be a finite number or null, got {n.get(k)!r}')
        if n.get('radius') is not None and n['radius'] < 0:
            err(f'node {i}: negative radius')
        if 'extra' in n and not isinstance(n['extra'], dict):
            err(f'node {i}: extra must be an object')
    # edges
    edges = doc.get('edges')
    if not isinstance(edges, list):
        if 'edges' in doc:
            err('edges must be a list')
        edges = []
    N = len(nodes)
    deg = np.zeros(N, int)
    for j, e in enumerate(edges):
        if not isinstance(e, dict):
            err(f'edge {j}: not an object')
            continue
        u, v = e.get('u'), e.get('v')
        ends_ok = True
        for name, x in (('u', u), ('v', v)):
            if not (isinstance(x, int) and not isinstance(x, bool) and 0 <= x < N):
                err(f'edge {j}: {name} = {x!r} is not a node id')
                ends_ok = False
        if ends_ok:
            deg[u] += 1
            deg[v] += 1
        if not _opt_num(e.get('score')):
            err(f"edge {j}: score must be a finite number or null, got {e.get('score')!r}")
        if e.get('traced') not in (True, False, None):
            err(f"edge {j}: traced must be true, false or null, got {e.get('traced')!r}")
        if 'extra' in e and not isinstance(e['extra'], dict):
            err(f'edge {j}: extra must be an object')
        g = e.get('geometry')
        if not isinstance(g, dict):
            err(f'edge {j}: geometry missing or not an object')
            continue
        first = last = None
        if g.get('type') == 'bspline':
            p, kn, c = g.get('degree'), g.get('knots'), g.get('controls')
            if not (isinstance(p, int) and not isinstance(p, bool) and p >= 1):
                err(f'edge {j}: bspline degree must be a positive integer, got {p!r}')
                continue
            if not (isinstance(c, list) and len(c) >= p + 1 and all(_is_xyz(q) for q in c)):
                err(f'edge {j}: controls must be >= degree + 1 finite [x, y, z]')
                continue
            if not (isinstance(kn, list) and _finite(kn) and all(isinstance(k, (int, float)) and not isinstance(k, bool) for k in kn)):
                err(f'edge {j}: knots must be finite numbers')
                continue
            kn = np.asarray(kn, float)
            if len(kn) != len(c) + p + 1:
                err(f'edge {j}: {len(kn)} knots for {len(c)} controls of degree {p} (need {len(c) + p + 1})')
                continue
            if np.any(np.diff(kn) < 0):
                err(f'edge {j}: knots decrease')
            if kn.min() < 0 or kn.max() > 1:
                err(f'edge {j}: knots outside [0, 1]')
            if not (np.all(kn[:p + 1] == 0) and np.all(kn[-(p + 1):] == 1)):
                err(f'edge {j}: not clamped (first / last {p + 1} knots must be 0 / 1)')
            first, last = c[0], c[-1]
        elif g.get('type') == 'polyline':
            pts = g.get('points')
            if not (isinstance(pts, list) and len(pts) >= 2 and all(_is_xyz(q) for q in pts)):
                err(f'edge {j}: polyline points must be >= 2 finite [x, y, z]')
                continue
            if 'radii' in g:
                r = g['radii']
                if not (isinstance(r, list) and len(r) == len(pts) and all(_opt_num(x) for x in r)):
                    err(f'edge {j}: radii must be one finite number (or null) per point')
                elif any(x is not None and x < 0 for x in r):
                    err(f'edge {j}: negative radius')
            first, last = pts[0], pts[-1]
        else:
            err(f"edge {j}: geometry type {g.get('type')!r} (expected 'bspline' or 'polyline')")
            continue
        if ends_ok and ok_ids:
            for name, x, q in (('first', u, first), ('last', v, last)):
                if np.all(np.isfinite(xyz[x])):
                    d = float(np.linalg.norm(np.asarray(q, float) - xyz[x]))
                    if d > ENDPOINT_TOL:
                        err(f'edge {j}: {name} point is {d:.3g} mm from node {x} (tolerance {ENDPOINT_TOL} mm)')
    # kinds
    if True:  # degrees count edge ends by list position, so this holds even when ids are broken
        for i, n in enumerate(nodes):
            k = n.get('kind') if isinstance(n, dict) else None
            if k in NODE_KINDS and k != 'boundary' and k != kind_of_degree(int(deg[i])):
                err(f'node {i}: kind {k!r} but degree {deg[i]} ({kind_of_degree(int(deg[i]))!r})')
    # inside the grid (warning)
    if Ainv is not None and shape is not None and N:
        good = np.all(np.isfinite(xyz), axis=1)
        vox = xyz[good] @ Ainv[:3, :3].T + Ainv[:3, 3]
        out = np.any((vox < -0.5 - GRID_TOL) | (vox > shape - 0.5 + GRID_TOL), axis=1)
        if out.any():
            ids = np.flatnonzero(good)[out]
            W.append(f'{int(out.sum())} node(s) outside the grid by more than {GRID_TOL} voxel (e.g. {ids[:5].tolist()})')
    if len(E) > max_messages:
        E = E[:max_messages] + [f'... {len(E) - max_messages} more errors']
    if len(W) > max_messages:
        W = W[:max_messages] + [f'... {len(W) - max_messages} more warnings']
    return E, W


# ------------------------------------------------------------------------------------------------ /1 -> /2
def image_grid(image):
    import nibabel as nib
    img = nib.load(str(image))
    return np.asarray(img.affine, float), [int(s) for s in img.shape[:3]]


def upgrade_v1(doc, image=None, start=None, grid_shape=None, created=None):
    """A 'densevesselgraph-bspline/1' graph as a /2 document.

    /1 coordinates are the graph's own frame: voxel (of the volume, or of the patch) @ voxel_to_mm.T, with no scanner
    offset. World RAS = frame + A @ start + t, with (A, t) the image affine and start the graph's first voxel in the image
    grid (0 for a volume). Without an image (patch only), the /2 affine is voxel_to_mm with zero translation (synthetic
    frame, as the spec allows). B-splines are affine-invariant, so controls move exactly."""
    if doc.get('format') != FORMAT_V1:
        raise ValueError(f"not a {FORMAT_V1} graph: format = {doc.get('format')!r}")
    M = np.asarray(doc['voxel_to_mm'], float)
    frame = str(doc.get('frame', ''))
    is_patch = frame.startswith('patch') or doc.get('sample_id') is not None
    start = np.zeros(3) if start is None else np.asarray(start, float)
    if image is not None:
        aff, shape = image_grid(image)
        if not np.allclose(M, aff[:3, :3], atol=1e-3):
            raise ValueError(f'voxel_to_mm {M.tolist()} differs from the image affine {aff[:3, :3].tolist()}')
        offset = aff[:3, :3] @ start + aff[:3, 3]
        affine = aff.copy()
        affine[:3, 3] = offset          # voxel of this graph's grid -> world
        if is_patch:
            shape = grid_shape or [int(doc.get('patch_size', 64))] * 3
        elif grid_shape is not None:
            shape = grid_shape
    else:
        if not is_patch:
            raise ValueError('a /1 volume has no scanner offset: give the image (--image) to place it in world RAS')
        offset = np.zeros(3)
        affine = np.eye(4)
        affine[:3, :3] = M
        shape = grid_shape or [int(doc.get('patch_size', 64))] * 3
    order = {n['id']: i for i, n in enumerate(doc['nodes'])}
    ed = []
    for e in doc['edges']:
        geom = transform_geometry(bspline(e['spline']['knots'], e['spline']['controls'], 3), np.eye(3), offset)
        ed.append(edge(order[e['u']], order[e['v']], geom, e.get('score'), None))
    deg = degrees(len(doc['nodes']), ed)
    nd = [node(i, np.asarray(n['xyz'], float) + offset, kind_of_degree(int(deg[i])), n.get('score'))
          for i, n in enumerate(doc['nodes'])]
    th = doc.get('thresholds')
    src = source('prediction', 'patch decoding' if is_patch else 'stitched volume (B-spline export, /1)', run=doc.get('run'),
                 operating_point=th, postprocess=doc.get('stitching'), code='vessel_graph_tool.py upgrade (from /1)', created=created)
    keep = {k: v for k, v in doc.items() if k not in ('format', 'nodes', 'edges', 'patient', 'sample_id', 'entry', 'run',
                                                       'thresholds', 'stitching', 'units', 'frame')}
    keep['v1_frame'] = frame
    return new_doc(doc.get('patient') or doc.get('subject') or doc.get('sample_id') or 'graph', nd, ed, affine, shape, src,
                   dataset=doc.get('entry'), sample_id=doc.get('sample_id'), image=image,
                   grid_origin_voxel=[int(s) for s in start] if (is_patch and image is not None) else None,
                   extra={'upgraded_from': FORMAT_V1, **keep})
