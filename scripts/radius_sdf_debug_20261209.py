#!/usr/bin/env python3
"""Debug of the SDF readout (9 Dec 2026): per-voxel agreement of the v1 SDF channel with its target by region
(background at the +8 clip, shell 0..+8 voxels, inside the vessel, GT centreline voxels), eval vs train mode, and the
radius read at the GT centreline by nearest voxel (the convention under which the target equals the label).
Gate (9 Dec, radius v1b): --init-from <stage-1 model.pt> builds the --run architecture (a 33-channel stage-2 run used as
template) and loads the stage-1 tensors; --gate MM exits 1 unless the monitor_train centreline readout MAE < MM
(training patches only: the decision is never made on validation).
usage: radius_sdf_debug_20261209.py --run DIR --out JSON [--n 64] [--init-from PT] [--gate MM] [--splits monitor_train val]"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import node_heatmap_probe_20261030 as NHP
import radius_head_20261208 as RH
import dense_graph_traced_20261030 as T

p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
p.add_argument('--n', type=int, default=64); p.add_argument('--init-from', type=Path); p.add_argument('--gate', type=float)
p.add_argument('--splits', nargs='+', default=['monitor_train', 'val']); a = p.parse_args()
NHP.SDF_TARGET = True
dev = 'cuda'
model, final = RH.load_frozen(a.run, dev)
rep_ws = T.warm_start(model, a.init_from, dev) if a.init_from else None
model.eval()
ch = 4 + model.fc
plan = json.loads(NHP.PLAN.read_text())['datasets']['PARSE-simp2-radius']
rep = dict(channel=ch, out_channels=None, run=str(a.run), init_from=str(a.init_from), warm_start_loaded=rep_ws and rep_ws['loaded'], gate=a.gate)
for split, ids in [(k, plan['monitor_train' if k == 'monitor_train' else 'val_ids'][:a.n]) for k in a.splits]:
    ds = NHP.make_dataset('PARSE-simp2-radius', ids, augment=False)
    acc = {}
    def add(k, x):
        acc.setdefault(k, []).append(x)
    for i in range(len(ids)):
        b = ds[i]; img = b[0][0][None].to(dev); geo = b[4][0]; tgt = geo['sdf'].to(dev)
        res = {}
        for mode in ('eval', 'train'):
            model.train(mode == 'train')
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.forward_image(img)
            res[mode] = out[0].float()
        model.eval()
        rep['out_channels'] = int(res['eval'].shape[0])
        for mode, out in res.items():
            pr = out[ch]
            for reg, m in (('background', tgt >= 0.999), ('shell', (tgt > 0) & (tgt < 0.999)), ('inside', tgt <= 0)):
                if m.any():
                    add(f'{mode}|{reg}|mae_vox', float((pr[m] - tgt[m]).abs().mean() * 8)); add(f'{mode}|{reg}|bias_vox', float((pr[m] - tgt[m]).mean() * 8))
                    add(f'{mode}|{reg}|frac', float(m.float().mean()))
            # best other channel by correlation with target (is the SDF somewhere else?)
            if mode == 'eval' and float(tgt.std()) > 0:
                t = tgt.flatten(); corr = [float(torch.corrcoef(torch.stack([out[c].flatten(), t]))[0, 1]) for c in range(out.shape[0])]
                add('corr_target_channel', corr[ch]); add('corr_best_channel', int(np.nanargmax(np.abs(corr)))); add('corr_best', float(np.nanmax(np.abs(corr))))
            if len(geo['guides']):
                idx = (geo['guides'].reshape(-1, 3) * T.SIZE).round().long().clamp(0, T.SIZE - 1).to(dev)
                vox = T.voxel_size(geo['metric'] / T.SIZE)
                lab = geo['guide_radius_mm'].reshape(-1).to(dev)
                tr = -8 * tgt[idx[:, 0], idx[:, 1], idx[:, 2]] * vox
                pc = -8 * pr[idx[:, 0], idx[:, 1], idx[:, 2]] * vox
                add(f'{mode}|centre_nearest|target_minus_label_mm_median', float((tr - lab).median()))
                add(f'{mode}|centre_nearest|pred_mae_mm', float((pc - lab).abs().mean())); add(f'{mode}|centre_nearest|pred_bias_mm', float((pc - lab).mean()))
                add(f'{mode}|centre_nearest|pred_rel', float(((pc - lab).abs() / lab.clamp(min=1e-3)).mean()))
    rep[split] = {k: (float(np.mean(v)) if k != 'corr_best_channel' else np.bincount(v).argmax().item()) for k, v in acc.items()}
    print(split, json.dumps(rep[split], indent=1), flush=True)
a.out.write_text(json.dumps(rep, indent=1))
if a.gate is not None:
    v = rep['monitor_train']['eval|centre_nearest|pred_mae_mm']
    rep['gate_pass'] = bool(v < a.gate)
    a.out.write_text(json.dumps(rep, indent=1))
    print(f'GATE monitor_train centreline MAE {v:.3f} mm vs {a.gate} -> {"PASS" if v < a.gate else "FAIL"}', flush=True)
    sys.exit(0 if v < a.gate else 1)
