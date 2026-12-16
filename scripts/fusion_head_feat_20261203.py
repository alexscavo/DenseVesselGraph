#!/usr/bin/env python3
"""Learned patch-graph fusion head v2, step 2b: the frozen patch model's own features at every patch node and along
every patch edge (3 Dec 2026, GPU; user: "go ahead with v2").

v1 (fusion_head_*_20261202.py) reached validation edge F1 0.298 against a 0.520 ceiling: the strict keep / drop
decision (both ends within 2 mm of GT nodes joined by a GT edge) had holdout AP 0.32 from compact inputs only. v2 adds
what the patch model itself saw. For each window of the node-0.20 patch graphs (rows), one plain forward pass of the
frozen model (model.forward_image, no flips, bf16 autocast as the decoders), then trilinear samples of the window's own
maps (34 channels: the 32 feature channels, the heat and the centreline probability, both after sigmoid):
  node_feat (N, 68)  at the node: centre sample, mean over a 3^3 neighbourhood at -2 / 0 / +2 voxels;
  edge_feat (E, 68)  along the edge's 64-sample curve: mean and max per channel.
Order = PF.patch_graphs (the same filters: node score >= 0.2, both ends kept, P(edge) >= 0.75), i.e. the order of the
extraction files; with --data, counts, edge scores and end-node scores are asserted equal to them.
Alignment check (asserted): single-pass heat at the stored node positions correlates with the stored (flip-averaged)
node scores and exceeds the heat 3 voxels away.
Output <out>/<split>/<patient>.npz (atomic): node_feat, node_score, edge_ab (global node ids), edge_score, edge_feat.
usage: fusion_head_feat_20261203.py --rows DIR --split train|val --out DIR [--patients ...] [--data DIR]
"""
import argparse
import csv
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_traced_20261030 as T  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate  # noqa: E402

SIZE, NODE_T, EDGE_T = 64, 0.2, 0.75  # = patch_fusion_oracle_20261202 (the extraction's patch graphs)
CUBE = torch.tensor([(i, j, k) for i in (-2, 0, 2) for j in (-2, 0, 2) for k in (-2, 0, 2)], dtype=torch.float32)
CHANNELS = [f'f{c:02d}' for c in range(32)] + ['heat', 'prob']
NODE_NAMES = [f'node_{s}_{c}' for s in ('centre', 'cube') for c in CHANNELS]
EDGE_NAMES = [f'curve_{s}_{c}' for s in ('mean', 'max') for c in CHANNELS]


def sample(maps, pts):
    """maps (C, S, S, S), pts (M, 3) window voxels (d, h, w; centres at integers) -> (M, C); border values outside."""
    g = (pts / (SIZE - 1) * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
    return F.grid_sample(maps[None], g, mode='bilinear', padding_mode='border', align_corners=True).view(maps.shape[0], -1).T


def window(r):
    """The patch-graph filters of PF.patch_graphs for one row: kept local node ids, kept pair indices."""
    keep = r['node_scores'] >= NODE_T
    ids = np.flatnonzero(keep)
    eks = []
    if r['edge_scores'] is not None and len(r['pairs']):
        eks = [k for k, (a, b) in enumerate(r['pairs']) if keep[a] and keep[b] and r['edge_scores'][k] >= EDGE_T]
    return ids, eks


@torch.no_grad()
def volume_features(model, volume, rows, metric, patient, a, device):
    starts = [tuple(int(x) for x in r['start']) for r in rows]
    loader = torch.utils.data.DataLoader(P.GridPatches(volume, starts, metric, patient), batch_size=a.batch, num_workers=a.workers,
                                         collate_fn=collate)
    cube = CUBE.to(device)
    node_feat, node_score, edge_ab, edge_score, edge_feat = [], [], [], [], []
    chk_c, chk_s = [], []
    k = 0
    for images, _, _, _ in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            raw = model.forward_image(images.to(device))
        maps = torch.cat([raw[:, 5:].float(), raw[:, :1].float().sigmoid(), raw[:, 4:5].float().sigmoid()], 1)
        assert maps.shape[1] == len(CHANNELS), maps.shape
        for b in range(len(images)):
            r = rows[k]
            k += 1
            ids, eks = window(r)
            if not len(ids):
                continue
            loc = {int(i): len(node_score) + n for n, i in enumerate(ids)}
            vox = torch.as_tensor(np.asarray(r['nodes'])[ids] * SIZE, dtype=torch.float32, device=device)
            n = len(ids)
            pts = [vox, (vox[:, None] + cube[None]).reshape(-1, 3), (vox + 3.0).clamp(0, SIZE - 1)]
            if eks:
                cur = torch.as_tensor(np.stack([np.asarray(r['curves'][e], float) for e in eks]) * SIZE, dtype=torch.float32, device=device)
                pts.append(cur.reshape(-1, 3))
            s = sample(maps[b], torch.cat(pts, 0))
            centre, cub, shifted = s[:n], s[n:n + 27 * n].view(n, 27, -1).mean(1), s[n + 27 * n:n + 28 * n]
            node_feat.append(torch.cat([centre, cub], 1).cpu().numpy().astype(np.float16))
            node_score.extend(float(r['node_scores'][i]) for i in ids)
            chk_c.append(centre[:, 32].cpu().numpy())
            chk_s.append(shifted[:, 32].cpu().numpy())
            if eks:
                cs = s[29 * n:].view(len(eks), cur.shape[1], -1)  # after centre (n), cube (27 n), shifted (n)
                edge_feat.append(torch.cat([cs.mean(1), cs.amax(1)], 1).cpu().numpy().astype(np.float16))
                edge_ab.extend((loc[int(r['pairs'][e][0])], loc[int(r['pairs'][e][1])]) for e in eks)
                edge_score.extend(float(r['edge_scores'][e]) for e in eks)
    assert k == len(rows), (k, len(rows))
    W = len(CHANNELS)
    out = dict(node_feat=np.concatenate(node_feat) if node_feat else np.zeros((0, 2 * W), np.float16),
               node_score=np.asarray(node_score, np.float32), edge_ab=np.asarray(edge_ab, np.int32).reshape(-1, 2),
               edge_score=np.asarray(edge_score, np.float32),
               edge_feat=np.concatenate(edge_feat) if edge_feat else np.zeros((0, 2 * W), np.float16))
    hc, hs = np.concatenate(chk_c), np.concatenate(chk_s)
    check = dict(windows=len(rows), heat_at_nodes_median=float(np.median(hc)), heat_3vox_away_median=float(np.median(hs)),
                 heat_vs_node_score_r=float(np.corrcoef(hc, out['node_score'])[0, 1]))
    return out, check


def verify(out, data, split, patient):
    """Same decisions as the extraction file: counts, edge scores, end-node scores (min / max columns of edge_x)."""
    with np.load(data / split / f'{patient}.npz') as z:
        n_nodes, n_edges, ex = int(z['n_nodes']), int(z['n_edges']), z['edge_x']
    names = json.loads((data / 'features.json').read_text())['edge']
    assert (len(out['node_score']), len(out['edge_score'])) == (n_nodes, n_edges), (patient, len(out['node_score']), len(out['edge_score']), n_nodes, n_edges)
    sa, sb = out['node_score'][out['edge_ab'][:, 0]], out['node_score'][out['edge_ab'][:, 1]]
    d = dict(edge_score=float(np.abs(out['edge_score'] - ex[:, names.index('p_edge')]).max(initial=0)),
             min_score=float(np.abs(np.minimum(sa, sb) - ex[:, names.index('min_score')]).max(initial=0)),
             max_score=float(np.abs(np.maximum(sa, sb) - ex[:, names.index('max_score')]).max(initial=0)))
    assert max(d.values()) < 1e-5, (patient, d)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--run', default='traced_unet_wide_long_r1128')
    ap.add_argument('--rows', type=Path, required=True, help='grid folder with overlap/<patient>-node0.2.pkl')
    ap.add_argument('--split', choices=('train', 'val'), required=True)
    ap.add_argument('--patients', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--data', type=Path, help='extraction folder (fusion_head_extract_20261202.py) to verify the order against')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--redo', action='store_true')
    a = ap.parse_args()
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    source_root, normalization = Path(gen['source_root']), gen['normalization']
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    in_split = {index[i]['patient_id'] for i in plan['val_ids' if a.split == 'val' else 'train_ids']}
    missing = sorted(set(a.patients) - in_split)
    assert not missing, f'not in the {a.split} split: {missing}'
    device = 'cuda'
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32)).to(device)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location=device)['model'])
    model.eval()
    assert model.fc == 32, model.fc
    od = a.out / a.split
    od.mkdir(parents=True, exist_ok=True)
    (a.out / 'features.json').write_text(json.dumps(dict(node=NODE_NAMES, edge=EDGE_NAMES, channels=CHANNELS, cube_voxels=[-2, 0, 2],
                                                         node_t=NODE_T, edge_t=EDGE_T, run=a.run), indent=1) + '\n')
    print(f'{a.split}: {len(a.patients)} volumes, rows {a.rows}, out {od}, {torch.cuda.get_device_name(0)} on {platform.node()}', flush=True)
    for patient in sorted(a.patients):
        path = od / f'{patient}.npz'
        if path.exists() and not a.redo:
            print(f'{patient}: exists, skipped', flush=True)
            continue
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        rows = pickle.loads((a.rows / 'overlap' / f'{patient}-node{NODE_T:g}.pkl').read_bytes())
        raw = nib.load(str(source_root / 'raw' / f'{patient}.nii.gz'))
        A = raw.affine[:3, :3]
        metric = (A @ np.diag([SIZE] * 3)).astype(np.float32)
        volume = P.normalise(raw, normalization)
        t1 = time.perf_counter()
        out, check = volume_features(model, volume, rows, metric, patient, a, device)
        assert check['heat_vs_node_score_r'] > 0.5 and check['heat_at_nodes_median'] > check['heat_3vox_away_median'], (patient, check)
        if a.data is not None:
            check['max_abs_diff_vs_extraction'] = verify(out, a.data, a.split, patient)
        check.update(load_seconds=t1 - t0, features_seconds=time.perf_counter() - t1, peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
        tmp = path.with_name(f'{patient}.tmp{os.getpid()}.npz')
        with open(tmp, 'wb') as f:
            np.savez_compressed(f, n_nodes=len(out['node_score']), n_edges=len(out['edge_score']), check=json.dumps(check), **out)
        os.replace(tmp, path)
        print(f'{patient} {json.dumps(dict(nodes=len(out["node_score"]), edges=len(out["edge_score"]), **check))}', flush=True)
        del volume
        torch.cuda.empty_cache()
    print(f'done {time.strftime("%Y-%m-%dT%H:%M:%S")}', flush=True)


if __name__ == '__main__':
    main()
