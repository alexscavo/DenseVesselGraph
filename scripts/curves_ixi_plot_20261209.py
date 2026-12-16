"""Learning curves of the IXI runs (9 Dec 2026; user: "do they show convergence, overfitting or what?").
Stage 1 spline6_unet_wide_long_r1111 (60k) and stage 2 ctl_r1209 / radius_r1209 / r1111 (7.5k): node and edge F1 on
monitor_train (256 training patches, 107 subjects) and the validation monitor (128 patches, 26 subjects), plain decoding,
thresholds picked on monitor_train at each point; plus training losses (mean over 500-update windows)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = os.path.expandvars('$SCRATCH/experiments/gnbm/dense_graph_20261030')
S1 = 'IXI-simp2/spline6_unet_wide_long_r1111'
S2 = {'ctl r1209': 'IXI-simp2-radius/traced_unet_wide_long_ctl_r1209', 'joint r1209': 'IXI-simp2-radius/traced_unet_wide_long_radius_r1209',
      'r1111 (adopted)': 'IXI-simp2/traced_unet_wide_long_r1111'}
COL = {'ctl r1209': '#2a6fdb', 'joint r1209': '#d9480f', 'r1111 (adopted)': '#5c5c5c'}
curve = lambda r: [json.loads(l) for l in open(f'{O}/{r}/learning-curve.jsonl')]
def losses(r, keys, w=5):
    L = [json.loads(l) for l in open(f'{O}/{r}/training.jsonl') if l.startswith('{')]
    L = [d for d in L if 'step' in d]
    s = np.array([d['step'] for d in L]); out = {}
    for k in keys:
        v = np.array([d.get(k, np.nan) for d in L], float)
        n = len(v) // w * w
        out[k] = (s[:n].reshape(-1, w).mean(1), v[:n].reshape(-1, w).mean(1))
    return out
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
C = curve(S1); st = [d['step'] / 1000 for d in C]
for j, m in enumerate(['node_f1', 'edge_f1']):
    a = ax[0, j]
    a.plot(st, [d['train_monitor'][m] for d in C], 'o-', c='k', label='training patches')
    a.plot(st, [d['validation_monitor'][m] for d in C], 's--', c='k', mfc='w', label='validation patches')
    a.set_title(f'Stage 1 (60k): {m.replace("_", " ")}'); a.set_xlabel('updates (k)'); a.legend(); a.grid(alpha=.3)
L1 = losses(S1, ['node', 'edge', 'geometry_mm', 'centerline'], w=50)
a = ax[0, 2]
for k, (x, y) in L1.items(): a.plot(x / 1000, y / y[0], label=k)
a.set_title('Stage 1 training losses (/ first window)'); a.set_xlabel('updates (k)'); a.legend(); a.grid(alpha=.3)
for j, m in enumerate(['node_f1', 'edge_f1']):
    a = ax[1, j]
    for n, r in S2.items():
        C = curve(r); st = [d['step'] / 1000 for d in C]
        a.plot(st, [d['train_monitor'][m] for d in C], 'o-', c=COL[n], label=f'{n} train')
        a.plot(st, [d['validation_monitor'][m] for d in C], 's--', c=COL[n], mfc='w', label=f'{n} val')
    a.set_title(f'Stage 2 (7.5k, whole model): {m.replace("_", " ")}'); a.set_xlabel('updates (k)'); a.grid(alpha=.3)
ax[1, 0].legend(fontsize=8, ncol=2)
a = ax[1, 2]
for n in ['ctl r1209', 'joint r1209']:
    keys = ['edge', 'geometry_mm'] + (['radius_l1_log'] if 'joint' in n else [])
    for k, (x, y) in losses(S2[n], keys).items():
        a.plot(x / 1000, y, c=COL[n], ls={'edge': '-', 'geometry_mm': '--', 'radius_l1_log': ':'}[k], label=f'{n}: {k}')
a.set_title('Stage 2 training losses'); a.set_xlabel('updates (k)'); a.legend(fontsize=8); a.grid(alpha=.3)
fig.tight_layout()
fig.savefig('experiments/radius_ixi_20261209/viz/curves.png', dpi=110)
print('saved')
