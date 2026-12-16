#!/usr/bin/env python3
"""Controlled label degradation of patch GT graphs (15 Dec 2026; node-recall step 0, D3 of
docs/research/node_recall_step0_20261215.md). Images are untouched; only the graph labels change.

Operations on the dense GT graph of each patch (mm), all settings fixed a priori in the pre-registration:
- omission (--drop-p > 0): a branch from a junction (degree >= 3) to a free terminal (degree 1, not a patch-boundary
  exit) whose median radius is <= --drop-radius-mm is deleted with probability --drop-p (models thin vessels the
  annotation leaves out);
- truncation (--trunc-p > 0): every free terminal left is cut back along its branch with probability --trunc-p by
  L ~ U(--trunc-min-mm, --trunc-max-mm); a branch not longer than L is deleted up to its other end (models annotations
  that stop before the visible vessel end);
- then the adopted 2 mm simplification and contraction (simplify_graph_caches_20261110.simplify_cache, which writes
  nodes, edges, controls, curves, guides, full paths exactly as for the 2 mm GT);
- radii: guide_radius_mm of the new guides and node_radius_mm of new nodes from the nearest original guide sample (in
  mm); nodes that existed before keep their node_radius_mm.
Deterministic: the random stream of a patch is seeded by crc32(--seed-tag + sample id). Decisions are independent
across overlapping patches (no patch positions are stored for SyntheticMRI).

Output: a new cache root with the same layout. raw/ and seg/ of the degraded split are symlinks to the source files;
splits listed in --link-splits are linked whole to the source (clean). Manifests are copied, degrade_manifest.json
records settings and counts; simplify_manifest.json records the source (for the tools that read it).

usage: degrade_graph_caches_20261215.py --source ROOT --output ROOT --splits train --link-splits val
           [--trunc-p 0.4 --trunc-min-mm 2 --trunc-max-mm 8] [--drop-p 0.5 --drop-radius-mm 1.0] [--seed-tag train]
       degrade_graph_caches_20261215.py --check --source ROOT   (identity and radius checks on 200 patches)
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import simplify_graph_caches_20261110 as SG  # noqa: E402

LIMIT_MM = 2.0
CFG = {}


def branch_radius(g, path, rtree, rvals):
    pts = np.asarray([g.pos[k] for k in path])
    return float(np.median(rvals[rtree.query(pts)[1]]))


def make_pre(rng, rtree, rvals, cfg):
    def pre(g, M):
        ops = Counter()
        if cfg['drop_p'] > 0:
            branches, _ = g.branches()
            for a, b, path in sorted(branches, key=lambda x: (x[0], x[1])):
                if not all(k in g.adj for k in path):
                    continue
                da, db = len(g.adj[a]), len(g.adj[b])
                ta = da == 1 and a not in g.boundary
                tb = db == 1 and b not in g.boundary
                if not (ta and db >= 3) and not (tb and da >= 3):
                    continue
                if branch_radius(g, path, rtree, rvals) > cfg['drop_radius_mm']:
                    continue
                if rng.random() < cfg['drop_p']:
                    end_free = a if ta and db >= 3 else b
                    keep = b if end_free == a else a
                    for k in path:
                        if k != keep and k in g.adj:
                            g.remove(k)
                    ops['dropped_branch'] += 1
                else:
                    ops['kept_thin_branch'] += 1
        if cfg['trunc_p'] > 0:
            branches, _ = g.branches()
            ends = []
            for a, b, path in branches:
                if len(g.adj[a]) == 1 and a not in g.boundary:
                    ends.append((a, path))
                if b != a and len(g.adj[b]) == 1 and b not in g.boundary:
                    ends.append((b, path[::-1]))
            for end, path in sorted(ends, key=lambda x: x[0]):
                if end not in g.adj or not all(k in g.adj for k in path):
                    continue
                if rng.random() >= cfg['trunc_p']:
                    continue
                L = rng.uniform(cfg['trunc_min_mm'], cfg['trunc_max_mm'])
                pts = np.asarray([g.pos[k] for k in path])
                seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                cum = np.r_[0., np.cumsum(seg)]
                ops['truncated'] += 1
                if cum[-1] <= L:  # the whole branch goes, up to its other end
                    for k in path[:-1]:
                        if k in g.adj:
                            g.remove(k)
                    ops['truncated_whole_branch'] += 1
                    continue
                j = int(np.searchsorted(cum, L, side='right'))  # first vertex kept: path[j]
                t = (L - cum[j - 1]) / seg[j - 1] if seg[j - 1] > 0 else 0.
                new_end = pts[j - 1] + t * (pts[j] - pts[j - 1])
                for k in path[:j]:
                    g.remove(k)
                nk = g.add(new_end)
                g.link(nk, path[j])
                ops['truncated_mm'] += L
        return dict(ops)
    return pre


def original_radii(z, M):
    """Original guide samples (mm) and their radii: the reference for every new guide / node radius."""
    gpts = (z['guides'].astype(np.float64) @ M.T).reshape(-1, 3)
    return cKDTree(gpts), z['guide_radius_mm'].astype(np.float64).reshape(-1)


def degrade(z, name, cfg):
    M = z['metric'].astype(np.float64)
    rtree, rvals = original_radii(z, M)
    rng = np.random.default_rng(zlib.crc32((cfg['seed_tag'] + name).encode()))
    out, stats = SG.simplify_cache(z, LIMIT_MM, pre=make_pre(rng, rtree, rvals, cfg))
    if out is None:
        return None, stats
    gmm = out['guides'].astype(np.float64) @ M.T
    out['guide_radius_mm'] = rvals[rtree.query(gmm.reshape(-1, 3))[1]].reshape(gmm.shape[:2]).astype(np.float32)
    nmm = out['nodes'].astype(np.float64) @ M.T
    old = z['nodes'].astype(np.float64) @ M.T
    nr = rvals[rtree.query(nmm)[1]]
    if len(old):
        d, i = cKDTree(old).query(nmm)
        same = d < 1e-4
        nr[same] = z['node_radius_mm'][i[same]]
    out['node_radius_mm'] = nr.astype(np.float32)
    return out, stats


def work(job):
    src, split, name = job
    with np.load(src / split / 'spline' / f'{name}.npz') as z:
        z = {k: z[k] for k in z.files}
    out, stats = degrade(z, name, CFG)
    stats.update(sample_id=name, split=split)
    return out, stats


def check(src, n=200):
    """Identity (no operation) must reproduce the 2 mm cache; radii re-attached must match the stored ones."""
    names = sorted(f.stem for f in (src / 'train' / 'spline').glob('*.npz'))[:n]
    cfg = dict(trunc_p=0., drop_p=0., drop_radius_mm=1.0, trunc_min_mm=2., trunc_max_mm=8., seed_tag='check')
    bad, rdiff, ndiff = [], [], []
    for name in names:
        with np.load(src / 'train' / 'spline' / f'{name}.npz') as z:
            z = {k: z[k] for k in z.files}
        out, _ = degrade(z, name, cfg)
        if out is None:
            bad.append((name, 'rejected'))
            continue
        same = len(out['nodes']) == len(z['nodes']) and len(out['edges']) == len(z['edges'])
        if same and len(z['nodes']):
            same = cKDTree(z['nodes']).query(out['nodes'])[0].max() < 1e-3
        if not same:
            bad.append((name, f"nodes {len(z['nodes'])}->{len(out['nodes'])}, edges {len(z['edges'])}->{len(out['edges'])}"))
            continue
        rdiff.append(float(np.abs(np.sort(out['guide_radius_mm'].ravel()) - np.sort(z['guide_radius_mm'].ravel())).max()) if len(z['edges']) else 0.)
        ndiff.append(float(np.abs(np.sort(out['node_radius_mm']) - np.sort(z['node_radius_mm'])).max()) if len(z['nodes']) else 0.)
    res = dict(patches=len(names), identity_mismatch=len(bad), examples=bad[:10], guide_radius_maxdiff_p50=float(np.median(rdiff)) if rdiff else None,
               guide_radius_maxdiff_p95=float(np.percentile(rdiff, 95)) if rdiff else None, node_radius_maxdiff_max=max(ndiff) if ndiff else None)
    # one degraded example per operation, for sanity
    cfg2 = dict(trunc_p=0.4, drop_p=0.5, drop_radius_mm=1.0, trunc_min_mm=2., trunc_max_mm=8., seed_tag='train')
    tot = Counter()
    for name in names:
        with np.load(src / 'train' / 'spline' / f'{name}.npz') as z:
            z = {k: z[k] for k in z.files}
        out, st = degrade(z, name, cfg2)
        tot.update(st.get('pre', {}))
        tot['nodes_before'] += st['nodes_before']
        tot['nodes_after'] += st.get('nodes_after', 0)
        tot['rejected'] += out is None
    res['trunc_drop_example_counts'] = dict(tot)
    print(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path)
    p.add_argument('--splits', nargs='+', default=['train'])
    p.add_argument('--link-splits', nargs='*', default=['val'])
    p.add_argument('--trunc-p', type=float, default=0.)
    p.add_argument('--trunc-min-mm', type=float, default=2.)
    p.add_argument('--trunc-max-mm', type=float, default=8.)
    p.add_argument('--drop-p', type=float, default=0.)
    p.add_argument('--drop-radius-mm', type=float, default=1.0)
    p.add_argument('--seed-tag', default='train')
    p.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    p.add_argument('--check', action='store_true')
    a = p.parse_args()
    if a.check:
        check(a.source)
        return
    CFG.update(trunc_p=a.trunc_p, trunc_min_mm=a.trunc_min_mm, trunc_max_mm=a.trunc_max_mm, drop_p=a.drop_p, drop_radius_mm=a.drop_radius_mm,
               seed_tag=a.seed_tag)
    a.output.mkdir(parents=True, exist_ok=True)
    for split in a.link_splits:
        link = a.output / split
        if not link.exists():
            link.symlink_to((a.source / split).resolve())
    jobs = []
    for split in a.splits:
        for folder in ('raw', 'seg', 'vtp', 'spline'):
            (a.output / split / folder).mkdir(parents=True, exist_ok=True)
        jobs += [(a.source, split, f.stem) for f in sorted((a.source / split / 'spline').glob('*.npz'))]
    stats = []
    with mp.get_context('fork').Pool(a.workers) as pool:
        for k, (out, st) in enumerate(pool.imap(work, jobs, chunksize=32)):
            stats.append(st)
            if out is not None:
                SG.write(a.source, a.output, st['split'], st['sample_id'], out)
            if (k + 1) % 2000 == 0:
                print(f'{k + 1}/{len(jobs)}', flush=True)
    ok = [s for s in stats if 'reason' not in s]
    pre = Counter()
    for s in ok:
        pre.update(s.get('pre', {}))
    ops = Counter()
    for s in ok:
        ops.update(s['ops'])
    summary = dict(source=str(a.source), settings=dict(CFG), splits=a.splits, linked_clean=a.link_splits, patches=len(stats),
                   rejected=sorted(s['sample_id'] for s in stats if 'reason' in s),
                   empty=sorted(s['sample_id'] for s in ok if s['nodes_after'] == 0 and s['nodes_before'] > 0),
                   nodes_before=sum(s['nodes_before'] for s in ok), nodes_after=sum(s['nodes_after'] for s in ok),
                   edges_before=sum(s['edges_before'] for s in ok), edges_after=sum(s['edges_after'] for s in ok),
                   length_before_mm=sum(s['length_before'] for s in ok), length_after_mm=sum(s['length_after'] for s in ok),
                   degradation=dict(pre), simplification=dict(ops))
    (a.output / 'degrade_manifest.json').write_text(json.dumps(dict(summary, per_patch=stats), indent=1, default=float) + '\n')
    src_manifest = a.source / 'simplify_manifest.json'
    source = json.loads(src_manifest.read_text())['source'] if src_manifest.exists() else str(a.source)
    (a.output / 'simplify_manifest.json').write_text(json.dumps(dict(source=source, min_edge_mm=LIMIT_MM, degraded_from=str(a.source),
                                                                     rejected=summary['rejected'], empty=summary['empty']), indent=1) + '\n')
    for name in ('generation_config.json', 'source_manifest.json'):
        if (a.source / name).exists() and not (a.output / name).exists():
            (a.output / name).write_text((a.source / name).read_text())
    print(json.dumps({k: v for k, v in summary.items() if k not in ('rejected', 'empty')}, indent=1, default=float))
    print('rejected', len(summary['rejected']), 'empty', len(summary['empty']))


if __name__ == '__main__':
    main()
