"""CPU check of the graph-partitioned long-range offsets (3 Dec 2026; D.OFFSET_MODE 'graph', T.MODE['bridge']).
usage: check_graph_offsets_20261203.py ENTRY  (a few real training patches of ENTRY are used in part 5)
1 synthetic patch: targets point to the nearer end of each voxel's own edge by arc length (reversed guide included);
2 the target region equals the centreline loss's mask (targets() line target) exactly;
3 graph_offset_loss is 0 for perfect offsets and counts a planted peak with the right target length;
4 D.peaks default output unchanged by the anchors option;
5 bridge: a node moved past the end of the centreline mask is traced to its neighbour only with its anchor; the
  whole-volume regions/contacts give the same pairs as the patch traced_pairs, with and without anchors;
6 real patches: region == line mask, distribution of target lengths (voxels)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph')
sys.path[:0] = [str(R), str(R / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import direction1_volume_decode_20261202 as V  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate, make_dataset, targets  # noqa: E402

S = D.SIZE
dev = 'cpu'


def guide(a, b, n=64):
    t = torch.linspace(0, 1, n)[:, None]
    return a[None] * (1 - t) + b[None] * t


# 1-3 synthetic: junction J, long branch J -> T1 along +z, short branch J -> T2 along +y (guide stored reversed)
J, T1, T2 = torch.tensor([32., 32., 20.]), torch.tensor([32., 32., 44.]), torch.tensor([32., 38., 20.])
nodes = [torch.stack([J, T1, T2]) / S]
edges = [torch.tensor([[0, 1], [0, 2]])]
geometry = [dict(guides=torch.stack([guide(J, T1), guide(T2, J)]) / S, metric=torch.eye(3) * 0.5 * S)]
tgt, reg = D.graph_offset_field(nodes, edges, geometry, dev)
for vox, want in [((32, 32, 40), T1), ((32, 32, 33), T1), ((32, 32, 31), J), ((32, 32, 22), J), ((32, 37, 20), T2),
                  ((32, 36, 20), T2), ((32, 34, 20), J), ((33, 32, 41), T1)]:
    v = torch.tensor(vox, dtype=torch.float32)
    assert reg[0][vox], f'{vox} not in region'
    got = tgt[0][:, vox[0], vox[1], vox[2]]
    assert torch.allclose(got, want - v), f'{vox}: target {got.tolist()} != {(want - v).tolist()}'
_, _, _, line = targets(nodes, geometry, dev)
assert torch.equal(reg, line[:, 0] > 0), 'region != centreline target mask (synthetic)'
print('1-2 synthetic targets and region OK:', int(reg.sum()), 'voxels; max target', float(tgt.norm(dim=1).max()), 'voxels')

out = torch.zeros(1, 5, S, S, S)
out[:, 0] = -10.0
out[:, 1:4] = tgt
out[0, 0, 32, 32, 40] = 5.0  # a peak 4 voxels short of T1
D.NODE_TERMS.clear()
loss = D.graph_offset_loss(out, nodes, edges, geometry, dev, 0.2)
assert float(loss) == 0.0 and D.NODE_TERMS['offset_peaks'] == 1 and abs(D.NODE_TERMS['offset_peak_target_vox'] - 4.0) < 1e-6, (float(loss), D.NODE_TERMS)
out2 = out.clone()
out2[:, 1:4] = 0.0
loss2 = D.graph_offset_loss(out2, nodes, edges, geometry, dev, 0.2)
assert abs(D.NODE_TERMS['offset_peak_l1'] - 4.0 / 3) < 1e-5, D.NODE_TERMS
print('3 loss OK: perfect 0, zero offsets ->', round(float(loss2), 4), D.NODE_TERMS)

# 4 peaks unchanged
torch.manual_seed(0)
rnd = torch.randn(2, 5, S, S, S)
p0, p1 = D.peaks(rnd, 0.6), D.peaks(rnd, 0.6, anchors=True)
for (a, s), (a1, s1, k1) in zip(p0, p1):
    assert torch.equal(a, a1) and torch.equal(s, s1) and len(k1) == len(a1)
    assert float((a1 - k1).abs().max()) <= float(rnd[:, 1:4].abs().max()) + 1e-5
print('4 peaks default unchanged OK:', [len(a) for a, _ in p0], 'peaks')

# 5 bridge: centreline mask = the J -> T1 segment up to z = 36 only; node 1 moved to z = 42 (6 voxels past the mask end),
# its peak (anchor) at z = 34 inside the mask
prob = torch.zeros(S, S, S)
prob[31:34, 31:34, 18:37] = 0.9
seeds = torch.tensor([[32., 32., 20.], [32., 32., 42.]])
anchors = torch.tensor([[32., 32., 20.], [32., 32., 34.]])
for mode in (False, True):
    T.MODE['bridge'] = mode
    anc = anchors if mode else None
    ref, _, _ = T.traced_pairs(prob[None], [seeds], None if anc is None else [anc])
    lo, m, dist, label, weight, _ = V.regions(prob, seeds, anc)
    mine = V.contacts(m, dist, label, weight)
    assert set(ref[0]) == set(mine), (mode, set(ref[0]), set(mine))
    assert ((0, 1) in ref[0]) == mode, f'bridge {mode}: pairs {set(ref[0])}'
    print(f'5 bridge={mode}: traced pairs {sorted(ref[0])} (patch == volume functions)')
T.MODE['bridge'] = False

# 7 offset head: zero-initialised, so a model with the head == the same weights without it; gradient reaches the head
torch.manual_seed(1)
D.OFFSET_HEAD = False
base = D.DenseGraph('spline', 6, backbone='unet_wide').eval()
D.OFFSET_HEAD = True
withh = D.DenseGraph('spline', 6, backbone='unet_wide').eval()
missing, unexpected = withh.load_state_dict(base.state_dict(), strict=False)
assert all(k.startswith('offset_head.') for k in missing) and not unexpected, (missing, unexpected)
x = torch.randn(1, 1, S, S, S)
with torch.no_grad():
    o0, o1 = base.forward_image(x), withh.forward_image(x)
assert torch.equal(o0, o1), float((o0 - o1).abs().max())
withh.train()
withh.forward_image(x)[:, 1:4].abs().mean().backward()
g = withh.offset_head.net[-1].weight.grad
assert g is not None and float(g.abs().sum()) > 0
D.OFFSET_HEAD = False
print('7 offset head OK: identical outputs at init, gradient reaches the head;', sum(p.numel() for p in withh.offset_head.parameters()), 'parameters')

# 6 real training patches
entry = sys.argv[1] if len(sys.argv) > 1 else 'PARSE-simp2'
plan = json.loads(PLAN.read_text())['datasets'][entry]
ds = make_dataset(entry, plan['train_ids'][:64], augment=True)
images, nodes, edges, geometry = collate([ds[i] for i in range(0, 64, 4)])
tgt, reg = D.graph_offset_field(nodes, edges, geometry, dev)
_, _, _, line = targets(nodes, geometry, dev)
same = torch.equal(reg, line[:, 0] > 0)
L = tgt.permute(0, 2, 3, 4, 1)[reg].norm(dim=1).numpy()
mm = float(geometry[0]['metric'].norm(dim=0).mean() / S)
print(f'6 {entry}: {len(images)} patches, region == line mask: {same}; region voxels {int(reg.sum())}; target length (voxels) '
      f'median {np.median(L):.1f}, p75 {np.percentile(L, 75):.1f}, p95 {np.percentile(L, 95):.1f}, max {L.max():.1f} '
      f'(~{mm:.2f} mm / voxel)')
assert same, 'region != centreline target mask (real patches)'
print('ALL CHECKS PASSED')
