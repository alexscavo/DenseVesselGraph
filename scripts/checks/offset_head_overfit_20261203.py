"""Can the offset head fit its targets at all? (3 Dec 2026 evening, diagnostic, training patches only)
usage: offset_head_overfit_20261203.py ENTRY RUN. Loads the stage-1 run (with --offset-head), freezes everything but
the head, computes the frozen trunk outputs once on 8 fixed training patches (fit set) and 8 others (held-out), then
trains the head 400 Adam steps (lr 1e-3) on the fit set with the run's loss (peak L1 + 0.25 x dense L1), and also a
second copy on near-node voxels only (|target| <= 3 voxels). Reports L1 vs the zero-offset L1 and mean |offset| by target
length, before / after, fit and held-out. If even the fit set's near-node targets are not learned: optimisation or bug;
if the fit set is learned but held-out is not: the targets are not predictable from the inputs."""
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

R = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph')
sys.path[:0] = [str(R), str(R / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate, make_dataset  # noqa: E402

entry, run = sys.argv[1], sys.argv[2]
dev = 'cuda'
O = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030') / entry
st = torch.load(O / run / 'model.pt', map_location='cpu')
a = st['args']
D.OFFSET_HEAD = True
model = D.DenseGraph(a.get('mode', 'spline'), int(a.get('interior', 6)), backbone=a.get('backbone', 'unet_wide'),
                     feature_channels=int(a.get('feature_channels', 32)))
model.load_state_dict({k: v for k, v in st['model'].items() if k.startswith(('unet.', 'offset_head.'))}, strict=False)
model = model.to(dev).eval()
plan = json.loads(PLAN.read_text())['datasets'][entry]
ds = make_dataset(entry, plan['train_ids'][:800], augment=False)


def prep(ids):
    images, nodes, edges, geometry = collate([ds[i] for i in ids])
    with torch.no_grad():
        out = model.unet(images.to(dev)).float()
    x = torch.cat([out[:, 5:5 + model.fc], out[:, :1].sigmoid(), out[:, 4:5].sigmoid()], 1)
    tgt, reg = D.graph_offset_field(nodes, edges, geometry, dev)
    heat = out[:, :1].sigmoid()
    pk = ((heat == F.max_pool3d(heat, 3, 1, 1)) & (heat >= 0.2))[:, 0] & reg
    return x, out[:, 1:4], tgt, reg, pk


fit, held = prep(range(0, 800, 100)), prep(range(50, 800, 100))


def report(head, data, tag):
    x, base, tgt, reg, pk = data
    with torch.no_grad():
        off = base + head.net(x) * D.OFFSET_SCALE
    P, T = off.permute(0, 2, 3, 4, 1)[reg], tgt.permute(0, 2, 3, 4, 1)[reg]
    L = T.norm(dim=1)
    parts = []
    for lo, hi in ((1, 3), (3, 6), (6, 12)):
        m = (L >= lo) & (L < hi)
        parts.append(f'{lo}-{hi}: L1/zero {float((P[m] - T[m]).abs().mean() / T[m].abs().mean()):.2f} |off| {float(P[m].norm(dim=1).mean()):.2f}')
    Pk, Tk = off.permute(0, 2, 3, 4, 1)[pk], tgt.permute(0, 2, 3, 4, 1)[pk]
    far = Tk.norm(dim=1) > 2
    parts.append(f'peaks>2: L1/zero {float((Pk[far] - Tk[far]).abs().mean() / Tk[far].abs().mean()):.2f} |off| {float(Pk[far].norm(dim=1).mean()):.2f} (n {int(far.sum())})')
    print(f'  {tag}: ' + '; '.join(parts), flush=True)


def train(head, near_only):
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    x, base, tgt, reg, pk = fit
    m = reg & (tgt.norm(dim=1) <= 3) if near_only else reg
    for step in range(400):
        off = base + head.net(x) * D.OFFSET_SCALE
        mm = m.unsqueeze(1).expand_as(tgt)
        loss = 0.25 * F.l1_loss(off[mm], tgt[mm])
        if not near_only:
            pm = pk.unsqueeze(1).expand_as(tgt)
            loss = loss + F.l1_loss(off[pm], tgt[pm])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f'    step {step} loss {float(loss):.4f}', flush=True)


print(f'== {entry} {run}', flush=True)
report(model.offset_head, fit, 'trained head, fit set')
report(model.offset_head, held, 'trained head, held-out')
for near in (False, True):
    head = copy.deepcopy(model.offset_head).train()
    print(f' training the head on the fit set, {"near-node voxels only" if near else "full loss"}', flush=True)
    train(head, near)
    head.eval()
    report(head, fit, 'after, fit set')
    report(head, held, 'after, held-out')
