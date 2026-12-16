#!/usr/bin/env python3
"""Fused maps + single-window heat at GT nodes, for the vessel-end figures (3 Dec 2026, GPU; validation, diagnostic).

Question (user, 3 Dec): why fuse-and-decode misses most real vessel ends. Two hypotheses, H1 "fuzzy tip /
localisation" vs H2 "drowned out / cropped" (experiments/tip_viz_20261203/README.md). fuse-and-decode never saved
its node heat, so this script reruns its fuse step unchanged and saves what the figures need:
1. Per validation volume, <out>/<patient>-maps.npz: heat_u8 (flip-averaged sigmoid node heat of the fusion,
   x255), prob_u8 (fused centreline probability, x255, as direction1_volume_decode_20261202 saves it), image_u8 (the
   model input: the dataset's whole-volume normalisation, clipped to [0, 1], x255), A (voxel -> mm), shape.
   The maps come from direction1_volume_decode_20261202.fuse(...), called as is (same model loading, same flags:
   NMS 5, flip-averaged node heat). Check: prob_u8 must equal the stored <ref>/<patient>-centreline.npz.
2. Per volume, <out>/<patient>-windows.npz: what each single 64^3 window (overlap grid, the fusion's own passes) sees
   at the GT nodes it contains. A hook on D.decoding_output (the function fuse calls per batch) reads each window's
   flip-averaged heat and centreline probability before they are averaged. Query points per window:
     tip       GT node of degree 1 (2 mm simplified GT, as the scorer) inside the window;
     junction  GT node of degree >= 3 inside the window;
     exit      where a GT edge polyline crosses the window boundary (the last sample inside; an exit with an earlier
               one of the same window within 2 mm is dropped): the window's equivalent of the caches' 'boundary' nodes.
   Per (window, point): distance to the nearest window face (voxels, faces at -0.5 / 63.5, and mm), max window heat
   and max window probability within 1 mm, and 'detected' = an NMS-5 peak of the window heat >= --patch-t within
   2 mm (any peak, not one-to-one). The GT node's distance to the volume faces is saved too (volume-border ends).
usage: tip_maps_20261203.py <entry> <run> --out DIR --ref DIR --patch-t T [--patients ...] [--workers 8 --batch 8]
"""
import argparse
import csv
import json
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
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import direction1_volume_decode_20261202 as DV  # noqa: E402
import predict_volume_grid_20261112 as P  # noqa: E402
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402
from node_heatmap_probe_20261030 import PLAN  # noqa: E402

SIZE = 64
KIND = {'tip': 0, 'junction': 1, 'exit': 2}


def ball(spacing, radius_mm):
    r = np.ceil(radius_mm / spacing).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1) for k in r], indexing='ij'), -1).reshape(-1, 3)
    return g[np.linalg.norm(g * spacing, axis=1) <= radius_mm + 1e-6]


class WindowProbe:
    """Called once per batch with the window outputs fuse is about to average; records samples at GT points."""

    def __init__(self, starts, nodes_v, node_kind, node_id, pts_v, pts_edge, A, patch_t, device):
        self.starts = torch.tensor(starts, device=device, dtype=torch.float32)
        self.nodes_v = torch.tensor(nodes_v, device=device, dtype=torch.float32)
        self.node_kind, self.node_id = node_kind, node_id
        self.pts_v = torch.tensor(pts_v, device=device, dtype=torch.float32)
        self.same = torch.tensor(pts_edge[1:] == pts_edge[:-1], device=device)
        self.A = torch.tensor(A, device=device, dtype=torch.float32)
        spacing = np.linalg.norm(A, axis=0)
        self.spacing = torch.tensor(spacing, device=device, dtype=torch.float32)
        self.ball1 = torch.tensor(ball(spacing, 1.0), device=device)
        self.patch_t = patch_t
        self.k = 0
        self.rec = {k: [] for k in ('window', 'kind', 'node', 'face_vox', 'face_mm', 'heat', 'prob', 'detected')}

    def __call__(self, raw, dec):
        heat = dec[:, :1].float().sigmoid()  # as fuse: dec.float() then sigmoid of channel 0
        prob = raw[:, 4].float().sigmoid()
        peak = (heat == F.max_pool3d(heat, 5, 1, 2)) & (heat >= self.patch_t)
        for b in range(len(raw)):
            k = self.k + b
            s = self.starts[k]
            lo, hi = s - 0.5, s + SIZE - 0.5
            inside = ((self.nodes_v >= lo) & (self.nodes_v <= hi)).all(1)
            q = [self.nodes_v[inside]]
            kinds = [torch.as_tensor(self.node_kind, device=s.device)[inside]]
            ids = [torch.as_tensor(self.node_id, device=s.device)[inside]]
            pin = ((self.pts_v >= lo) & (self.pts_v <= hi)).all(1)
            cross = (pin[1:] != pin[:-1]) & self.same
            j = cross.nonzero()[:, 0]
            if len(j):
                e = torch.where(pin[j], j, j + 1)  # the sample inside the window
                ex = self.pts_v[e]
                emm = ex @ self.A.T
                # dedupe (a polyline running along a face): drop an exit with an earlier one within 2 mm
                close = (torch.cdist(emm, emm) <= 2.0).tril(-1)
                ex = ex[~close.any(1)]
                q.append(ex)
                kinds.append(torch.full((len(ex),), KIND['exit'], device=s.device, dtype=torch.long))
                ids.append(torch.full((len(ex),), -1, device=s.device, dtype=torch.long))
            q, kinds, ids = torch.cat(q), torch.cat(kinds), torch.cat(ids)
            if not len(q):
                continue
            loc = q - s  # window voxel coordinates
            face = torch.minimum(loc + 0.5, SIZE - 0.5 - loc)  # (n, 3) voxels to the nearest face per axis
            face_vox = face.min(1).values
            face_mm = (face * self.spacing).min(1).values
            vi = loc.round().long()[:, None, :] + self.ball1[None]
            ok = ((vi >= 0) & (vi < SIZE)).all(-1)
            vc = vi.clamp(0, SIZE - 1)
            hv = heat[b, 0][vc[..., 0], vc[..., 1], vc[..., 2]].masked_fill(~ok, -1).max(1).values
            pv = prob[b][vc[..., 0], vc[..., 1], vc[..., 2]].masked_fill(~ok, -1).max(1).values
            pk = peak[b, 0].nonzero().float()
            if len(pk):
                det = (torch.cdist(loc @ self.A.T, pk @ self.A.T).min(1).values <= 2.0)
            else:
                det = torch.zeros(len(q), dtype=torch.bool, device=s.device)
            for name, v in (('window', torch.full((len(q),), k, device=s.device)), ('kind', kinds), ('node', ids), ('face_vox', face_vox),
                            ('face_mm', face_mm), ('heat', hv), ('prob', pv), ('detected', det)):
                self.rec[name].append(v.cpu())
        self.k += len(raw)

    def arrays(self):
        dt = dict(window=np.int32, kind=np.int8, node=np.int32, face_vox=np.float32, face_mm=np.float32, heat=np.float32, prob=np.float32,
                  detected=bool)
        return {k: (torch.cat(v).numpy().astype(dt[k]) if v else np.zeros(0, dt[k])) for k, v in self.rec.items()}


def gt_points(patient, A, shape):
    (gn, ge), _, _ = M.gt_of(patient)
    gn = np.asarray(gn, float).reshape(-1, 3)
    Ainv = np.linalg.inv(A)
    deg = np.zeros(len(gn), int)
    for a, b, _ in ge:
        deg[a] += 1
        deg[b] += 1
    nodes_v = gn @ Ainv.T
    sel = np.nonzero((deg == 1) | (deg >= 3))[0]
    kind = np.where(deg[sel] == 1, KIND['tip'], KIND['junction'])
    pts, owner = [], []
    for k, (_, _, pl) in enumerate(ge):
        d = S.densify(np.asarray(pl, float) @ Ainv.T, 0.5)  # 0.5 voxel steps
        pts.append(d)
        owner.append(np.full(len(d), k))
    pts, owner = np.concatenate(pts), np.concatenate(owner)
    vol_face = np.minimum(nodes_v + 0.5, np.asarray(shape) - 0.5 - nodes_v).min(1)
    return gn, deg, nodes_v, sel, kind, pts, owner, vol_face


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('entry')
    ap.add_argument('run')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ref', type=Path, required=True, help='fuse-and-decode output dir holding <patient>-centreline.npz')
    ap.add_argument('--patch-t', type=float, required=True, help="the run's own patch node threshold (window 'detected')")
    ap.add_argument('--patients', nargs='+')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--nms', type=int, default=5)
    a = ap.parse_args()
    run_dir = P.RUNS / a.entry / a.run
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)
    D.NMS, D.FLIP_AVERAGE, T.FLIP_AVERAGE_EDGES = a.nms, True, False  # as direction1_volume_decode main (flip-averaged nodes)
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
    gen = json.loads((original / 'generation_config.json').read_text())
    source_root, maximum_stride, normalization = Path(gen['source_root']), gen['maximum_stride'], gen['normalization']
    M.CTX.update(source_root=source_root)
    index = {r['sample_id']: r for r in csv.DictReader((original / 'patch_index.csv').open())}
    patients = sorted({index[i]['patient_id'] for i in plan['val_ids']})  # validation only
    if a.patients:
        missing = sorted(set(a.patients) - set(patients))
        assert not missing, f'not validation patients: {missing}'
        patients = sorted(a.patients)
    device = 'cuda'
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=T.MODE['two_hop'], passthrough=T.MODE['passthrough'],
                               backbone=final.get('backbone', 'unet'), feature_channels=final.get('feature_channels', 32)).to(device)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location=device)['model'])
    model.eval()
    a.out.mkdir(parents=True, exist_ok=True)
    print(f'{a.entry} {a.run}: val {len(patients)} volumes {patients}; patch threshold {a.patch_t}; MODE {T.MODE}; '
          f'{torch.cuda.get_device_name(0)} on {platform.node()}', flush=True)
    original_decoding = D.decoding_output
    for patient in patients:
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        raw = nib.load(str(source_root / 'raw' / f'{patient}.nii.gz'))
        A = raw.affine[:3, :3]
        metric = (A @ np.diag([SIZE] * 3)).astype(np.float32)
        volume = P.normalise(raw, normalization)
        axes = P.grid_starts(volume.shape, 'overlap', maximum_stride)
        starts = [(d, h, w) for d in axes[0] for h in axes[1] for w in axes[2]]
        gn, deg, nodes_v, sel, kind, pts, owner, vol_face = gt_points(patient, A, volume.shape)
        probe = WindowProbe(starts, nodes_v[sel], kind, sel, pts, owner, A, a.patch_t, device)

        def hooked(model_, images, raw_out, keep=None):
            dec = original_decoding(model_, images, raw_out, keep)
            probe(raw_out.float(), dec.float())
            return dec

        D.decoding_output = hooked
        try:
            heat_nodes, heat_feat, off, prob, feat = DV.fuse(model, volume, starts, metric, patient, a, device)
        finally:
            D.decoding_output = original_decoding
        torch.cuda.synchronize()
        assert probe.k == len(starts), (probe.k, len(starts))
        t1 = time.perf_counter()
        del heat_feat, off, feat
        q = (prob.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        h = (heat_nodes.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        del heat_nodes, prob
        torch.cuda.empty_cache()
        with np.load(a.ref / f'{patient}-centreline.npz') as z:
            ref = z['prob_u8']
        same = bool(ref.shape == q.shape and np.array_equal(ref, q))
        diff = int(np.abs(ref.astype(np.int16) - q.astype(np.int16)).max()) if ref.shape == q.shape else -1
        frac = float((ref == q).mean()) if ref.shape == q.shape else 0.0
        img = (np.clip(volume, 0, 1) * 255).round().astype(np.uint8)
        np.savez_compressed(a.out / f'{patient}-maps.npz', heat_u8=h, prob_u8=q, image_u8=img, A=A, shape=np.asarray(volume.shape))
        w = probe.arrays()
        np.savez_compressed(a.out / f'{patient}-windows.npz', starts=np.asarray(starts, np.int32), gt_nodes_mm=gn, gt_degree=deg,
                            gt_volume_face_vox=vol_face, A=A, patch_t=a.patch_t, **w)
        n = {k: int((w['kind'] == v).sum()) for k, v in KIND.items()}
        print(f'{patient}: shape {tuple(volume.shape)}, {len(starts)} windows, fuse {t1 - t0:.0f} s, total {time.perf_counter() - t0:.0f} s, '
              f'peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB; CHECK prob_u8 == stored: {same} (max |diff| {diff}, equal share '
              f'{frac:.6f}); window records {n}; heat max {h.max()}, voxels >= 0.2: {int((h >= 51).sum())}', flush=True)
        del q, h, img, volume
    print(f'done {time.strftime("%c")}', flush=True)


if __name__ == '__main__':
    main()
