"""Test 1 of the tip_graph offset plan (4 Dec 2026, CPU, synthetic only): targets / region / tip basin on a patch with an
interior tip, a junction and a window exit; crop invariance of a tip basin; zero loss on exact targets; flip
equivariance of decoding_output's averaged offsets; dedup_shifted. Default modes are restored at the end."""
import sys
from pathlib import Path

import torch

R = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph')
sys.path[:0] = [str(R), str(R / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402

S = D.SIZE
mm = torch.eye(3) * 0.5 * S  # 0.5 mm voxels (metric is voxel->mm x SIZE)


def guide(a, b, n=64):
    t = torch.linspace(0, 1, n)[:, None]
    return a[None] * (1 - t) + b[None] * t


def field(nodes_vox, edges, guides):
    return D.tip_offset_field([nodes_vox / S], [torch.tensor(edges)], [dict(guides=torch.stack(guides) / S, metric=mm)], 'cpu')


# 1 J (32,32,10) junction-like (degree 2), T1 (32,32,50) interior tip, X (32,63,10) window exit (0.5 voxel from the face)
J, T1, X = torch.tensor([32., 32., 10.]), torch.tensor([32., 32., 50.]), torch.tensor([32., 63., 10.])
tgt, reg, tip = field(torch.stack([J, T1, X]), [[0, 1], [0, 2]], [guide(J, T1), guide(X, J)])
def at(v):
    return bool(reg[0][v]), tgt[0][:, v[0], v[1], v[2]].tolist(), bool(tip[0][v])
cases = [((32, 32, 47), True, [0, 0, 3], True), ((32, 32, 40), True, [0, 0, 10], True), ((32, 32, 30), False, None, None),
         ((32, 32, 36), False, None, None), ((32, 32, 15), True, [0, 0, -5], False), ((32, 62, 10), True, [0, 1, 0], False),
         ((32, 58, 10), False, None, None), ((32, 40, 10), True, [0, -8, 0], False)]
for v, r_exp, t_exp, tip_exp in cases:
    r, t, tb = at(v)
    assert r == r_exp, (v, 'region', r)
    if r_exp:
        assert torch.allclose(torch.tensor(t), torch.tensor(t_exp, dtype=torch.float32)), (v, t, t_exp)
        assert tb == tip_exp, (v, 'tip basin', tb)
print('1 targets / region / tip basin OK:', int(reg.sum()), 'voxels,', int(tip.sum()), 'in the tip basin')
out = torch.zeros(1, 5, S, S, S)
out[:, 1:4] = tgt
D.OFFSET_MODE = 'tip_graph'
nodes, edges, geo = [torch.stack([J, T1, X]) / S], [torch.tensor([[0, 1], [0, 2]])], [dict(guides=torch.stack([guide(J, T1), guide(X, J)]) / S, metric=mm)]
assert float(D.tip_offset_loss(out, nodes, edges, geo, 'cpu')) == 0.0
print('1b loss 0 on exact targets OK', {k: v for k, v in D.NODE_TERMS.items() if k.startswith('offset_')})

# 2 crop invariance: the same tip T at z = 40 (crop A: its edge runs to a junction at z = 4 with a second branch; crop B:
# shifted by 20 voxels, the edge leaves through the face as a window exit at z = 0.2)
TA, JA, KA = torch.tensor([32., 32., 40.]), torch.tensor([32., 32., 4.]), torch.tensor([32., 50., 4.])
tA, rA, _ = field(torch.stack([JA, TA, KA]), [[0, 1], [0, 2]], [guide(JA, TA), guide(JA, KA)])
TB, XB = torch.tensor([32., 32., 20.]), torch.tensor([32., 32., 0.2])
tB, rB, _ = field(torch.stack([XB, TB]), [[0, 1]], [guide(XB, TB)])
n_cmp = 0
for z in range(20, 41):  # within 11 voxels (5.5 mm) of T, away from the 6 mm edge: crop A z 29..40, crop B z 9..20
    va, vb = (32, 32, z), (32, 32, z - 20)
    if z >= 29:
        assert rA[0][va] and rB[0][vb], z
        assert torch.allclose(tA[0][:, 32, 32, z], tB[0][:, 32, 32, z - 20]), z
        n_cmp += 1
assert not any(bool(rB[0][32, 32, z]) for z in range(3, 8)), 'deep voxels of the exit edge must have no target in crop B'
print('2 crop invariance OK:', n_cmp, 'tip-basin voxels identical; no pull toward the face')

# 3 flip equivariance of the averaged offsets (random model, float32 CPU) + dedup
torch.manual_seed(0)
D.OFFSET_HEAD, D.FLIP_AVERAGE = True, True
model = D.DenseGraph('spline', 6, backbone='unet_wide').eval()
with torch.no_grad():
    model.offset_head.net[-1].weight.normal_(0, 0.05)  # make the head's contribution visible
    x = torch.rand(1, 1, S, S, S)
    oa = D.decoding_output(model, x, model.forward_image(x))
    xb = x.flip(2)
    ob = D.decoding_output(model, xb, model.forward_image(xb))
back = ob[:, 1:4].flip(2).clone()
back[:, 0] = -back[:, 0]
err = float((back - oa[:, 1:4]).abs().max())
herr = float((ob[:, :1].flip(2) - oa[:, :1]).abs().max())
assert err < 1e-3 and herr < 1e-3, (err, herr)
print(f'3 flip equivariance OK: max offset diff {err:.2e} voxel, heat diff {herr:.2e} (offset scale {float(oa[:, 1:4].abs().max()):.2f})')
pos = torch.tensor([[10., 10., 10.], [10., 10., 12.5], [10., 10., 20.]])
sc, an = torch.tensor([0.9, 0.5, 0.8]), torch.tensor([[10., 10., 8.], [10., 10., 15.], [10., 10., 20.]])
p2, s2, a2 = D.dedup_shifted(pos, sc, an, torch.eye(3) * 0.5)
assert len(p2) == 2 and torch.equal(s2, torch.tensor([0.9, 0.8])) and torch.equal(a2[0], an[0]), (p2, s2, a2)
print('3b dedup OK: 3 nodes -> 2 (the 1.25 mm duplicate dropped, anchors follow)')
# 4 tip_only (iteration 2): junction J (degree 4) with tips T1 (30 voxels away), K (20), M (6) and a window exit X
J, T1, K, M, X = (torch.tensor(x, dtype=torch.float32) for x in ([32, 32, 10], [32, 32, 40], [32, 52, 10], [32, 26, 10], [63, 32, 10]))
nodes4 = [torch.stack([J, T1, K, M, X]) / S]
edges4 = [torch.tensor([[0, 1], [0, 2], [0, 3], [0, 4]])]
geo4 = [dict(guides=torch.stack([guide(J, T1), guide(J, K), guide(M, J), guide(J, X)]) / S, metric=mm)]
t4, c4 = D.tip_only_field(nodes4, edges4, geo4, 'cpu')
def at4(v):
    return int(c4[0][v]), t4[0][:, v[0], v[1], v[2]].tolist()
cases4 = [((32, 32, 37), 2, [0, 0, 3]), ((33, 32, 37), 2, [-1, 0, 3]), ((35, 32, 37), -1, None), ((37, 32, 37), 0, [0, 0, 0]),
          ((32, 32, 22), 0, [0, 0, 0]), ((32, 32, 11), 1, [0, 0, -1]), ((32, 33, 10), 1, [0, -1, 0]), ((62, 32, 10), 1, [1, 0, 0]),
          ((55, 32, 10), 0, [0, 0, 0]), ((32, 29, 10), 2, [0, -3, 0]), ((32, 31, 10), 1, [0, 1, 0]), ((32, 47, 10), 2, [0, 5, 0])]
for v, c_exp, t_exp in cases4:
    c, t = at4(v)
    assert c == c_exp, (v, 'class', c, 'expected', c_exp)
    if t_exp is not None:
        assert torch.allclose(torch.tensor(t), torch.tensor(t_exp, dtype=torch.float32)), (v, t, t_exp)
out4 = torch.zeros(1, 5, S, S, S)
out4[:, 1:4] = t4
D.OFFSET_MODE = 'tip_only'
assert float(D.tip_only_loss(out4, nodes4, edges4, geo4, 'cpu')) == 0.0
print('4 tip_only classes / targets / stop rule / exit local / zero loss OK:', {k: int((c4 == x).sum()) for k, x in (('tip', 2), ('local', 1), ('ignore', -1))})
# 4b crop invariance (tip edge to a junction vs leaving through the face)
TA, JA, KA = torch.tensor([32., 32., 40.]), torch.tensor([32., 32., 4.]), torch.tensor([32., 50., 4.])
LA = torch.tensor([32., 14., 4.])
tA4, cA4 = D.tip_only_field([torch.stack([JA, TA, KA, LA]) / S], [torch.tensor([[0, 1], [0, 2], [0, 3]])], [dict(guides=torch.stack([guide(JA, TA), guide(JA, KA), guide(JA, LA)]) / S, metric=mm)], 'cpu')
TB, XB = torch.tensor([32., 32., 20.]), torch.tensor([32., 32., 0.2])
tB4, cB4 = D.tip_only_field([torch.stack([XB, TB]) / S], [torch.tensor([[0, 1]])], [dict(guides=torch.stack([guide(XB, TB)]) / S, metric=mm)], 'cpu')
for z in range(29, 41):
    for dx in (-1, 0, 1):
        va, vb = (32 + dx, 32, z), (32 + dx, 32, z - 20)
        assert int(cA4[0][va]) == int(cB4[0][vb]) == 2, (va, int(cA4[0][va]), int(cB4[0][vb]))
        assert torch.allclose(tA4[0][:, va[0], va[1], va[2]], tB4[0][:, vb[0], vb[1], vb[2]])
print('4b tip_only crop invariance OK')
D.OFFSET_MODE, D.OFFSET_HEAD, D.FLIP_AVERAGE = 'ball', False, False
print('ALL TIP CHECKS PASSED')
