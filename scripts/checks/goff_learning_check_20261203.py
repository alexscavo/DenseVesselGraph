"""Is the graph-offset stage 1 learning its long-range targets? (3 Dec 2026, CPU, training patches, diagnostic)
usage: goff_learning_check_20261203.py ENTRY [RUN ...] (default the stage-1 runs spline6_unet_wide_ft_{goff,ctl}_r1203;
stage-2 traced runs work too: only the U-Net weights are loaded) on 48 unaugmented
training patches; per run: offset L1 (mean per coordinate, voxels) on the graph-offset region vs predicting zero, by
target length, cosine(pred, target) where |target| > 2 voxels, and the same at heat peaks (>= 0.2) in the region."""
import json
import sys
from pathlib import Path

import torch

R = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph')
sys.path[:0] = [str(R), str(R / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate, make_dataset  # noqa: E402

entry = sys.argv[1]
O = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030') / entry
plan = json.loads(PLAN.read_text())['datasets'][entry]
ds = make_dataset(entry, plan['train_ids'][:480], augment=False)
batches = [collate([ds[i] for i in range(k, k + 8)]) for k in range(0, 480, 80)]
torch.set_num_threads(8)
for run in (sys.argv[2:] or ['spline6_unet_wide_ft_goff_r1203', 'spline6_unet_wide_ft_ctl_r1203']):
    st = torch.load(O / run / 'model.pt', map_location='cpu')
    a = st['args']
    D.OFFSET_HEAD = a.get('offset_head') == 'True'
    model = D.DenseGraph(a.get('mode', 'spline'), int(a.get('interior', 6)), backbone=a.get('backbone', 'unet_wide'),
                         feature_channels=int(a.get('feature_channels', 32)))
    missing, _ = model.load_state_dict({k: v for k, v in st['model'].items() if k.startswith(('unet.', 'offset_head.'))}, strict=False)
    assert not [k for k in missing if k.startswith(('unet.', 'offset_head.'))], ('weights missing', missing)
    model.eval()
    P, T, Pk, Tk = [], [], [], []
    with torch.no_grad():
        for images, nodes, edges, geometry in batches:
            out = model.forward_image(images).float()
            tgt, reg = D.graph_offset_field(nodes, edges, geometry, 'cpu')
            off = out[:, 1:4]
            P.append(off.permute(0, 2, 3, 4, 1)[reg]); T.append(tgt.permute(0, 2, 3, 4, 1)[reg])
            heat = out[:, :1].sigmoid()
            pk = ((heat == torch.nn.functional.max_pool3d(heat, 3, 1, 1)) & (heat >= 0.2))[:, 0] & reg
            Pk.append(off.permute(0, 2, 3, 4, 1)[pk]); Tk.append(tgt.permute(0, 2, 3, 4, 1)[pk])
    P, T, Pk, Tk = map(torch.cat, (P, T, Pk, Tk))
    L = T.norm(dim=1)
    print(f'== {entry} {run}: {len(T)} region voxels, {len(Tk)} peaks')
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 12), (12, 99)):
        m = (L >= lo) & (L < hi)
        if m.any():
            cos = torch.nn.functional.cosine_similarity(P[m], T[m], dim=1).mean() if lo >= 1 else float('nan')
            print(f'  |target| {lo}-{hi} vox (n {int(m.sum())}): L1 model {float((P[m] - T[m]).abs().mean()):.3f} vs zero '
                  f'{float(T[m].abs().mean()):.3f}; |pred| mean {float(P[m].norm(dim=1).mean()):.2f}; cos {float(cos):.3f}')
    Lk = Tk.norm(dim=1)
    far = Lk > 2
    m36 = (L >= 3) & (L < 6)
    res = dict(run=run, l1_3_6=float((P[m36] - T[m36]).abs().mean()), zero_3_6=float(T[m36].abs().mean()),
               pred_3_6=float(P[m36].norm(dim=1).mean()),
               peak_far_cos=float(torch.nn.functional.cosine_similarity(Pk[far], Tk[far], dim=1).mean()) if far.any() else float('nan'),
               peak_far_pred=float(Pk[far].norm(dim=1).mean()) if far.any() else 0.0)
    print('RESULT ' + json.dumps(res), flush=True)
    print(f'  peaks: L1 model {float((Pk - Tk).abs().mean()):.3f} vs zero {float(Tk.abs().mean()):.3f}; |target| median '
          f'{float(Lk.median()):.2f} vox; peaks with |target| > 2: {int(far.sum())}, |pred| mean {float(Pk[far].norm(dim=1).mean()) if far.any() else 0:.2f}, '
          f'cos {float(torch.nn.functional.cosine_similarity(Pk[far], Tk[far], dim=1).mean()) if far.any() else float("nan"):.3f}')
