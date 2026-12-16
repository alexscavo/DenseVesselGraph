"""Readout after the iteration-2 gate failed (4 Dec 2026, user: "Run the 5-minute readout ... if tips_after still doesn't
beat 213 without dedup_shifted, we close the offset line right there"). Same head training as the gate (retrained, same
seed and data; the gate did not save its head; this run saves it), same held-out patches and peaks.
At the frozen fuse-and-decode node threshold (PARSE 0.20, IXI 0.30) and the patch threshold: GT tips / junctions / exits
matched (one-to-one within 2 mm) before, after with the 1.5 mm merge (dedup_shifted), after without it; tips rescued
and lost. For every GT tip matched before and lost after (with the merge, and without it), the bucket of the peak that
matched it before:
  a  its moved position is still <= 2 mm from the tip but the merge dropped it (with the merge only);
  b  moved > 2 mm from the tip, beyond it along the branch's outward tangent (overshoot);
  c  moved > 2 mm from the tip, not beyond it (drift inward / sideways);
  d  still <= 2 mm and kept, the tip went to another node in the one-to-one matching (reassigned).
STOP / GO (fixed before the run, user's rule): GO only if on PARSE, without the merge, tips matched at 0.20 exceed the
before count and junctions do not drop, and bucket a is the largest bucket of the tips lost with the merge; IXI must
hold (tips matched at 0.30 without the merge >= before). Otherwise the offset line closes.
usage: tip_offset_readout_20261204.py ENTRY [MODE]
The training part below is the gate script's, unchanged:
usage: tip_offset_gate_20261204.py ENTRY [MODE]   MODE = tip_graph (iteration 1) | tip_only (iteration 2, default)

The training subjects are split, every 5th (sorted) held out. With the adopted stage 1 frozen, the offset head
(OffsetHeadV2, the MODE's targets and loss) is trained 3,000 AdamW steps (batch 8, lr 1e-3, augmented) on patches of
the other subjects. Read out, single pass (no flip average), on 256 unaugmented patches of the held-out subjects;
positions = peak voxel + offset; peaks = heat local maxima (3^3) >= 0.20.
  (1) tip-class voxels with targets 3-8 voxels: L1 / zero-offset L1, cosine (before = the frozen stage-1 offsets);
  (2) short-end peaks: within 1.5 mm of a real GT tip's own branch (its edge's guide) and 2-12 voxels from that tip
      (the tip nearest the peak among those): median distance (mm) to the tip before / after, share within 2 mm;
      also the head's move (mm) and its cosine with the direction to the tip;
  (3) peaks within 2 mm of their nearest GT node before: share pushed beyond 2 mm of it after;
  (4) one-to-one matching within 2 mm (D.match) of peaks >= T, before (as decoded today) / after (+ dedup_shifted 1.5 mm),
      at T = the frozen fuse-and-decode node threshold (PARSE 0.20, IXI 0.30) and at the patch threshold (PARSE 0.30,
      IXI 0.35): GT real tips, junctions (degree >= 3) and exits matched; predicted nodes.
GATE (fixed before the iteration-2 run on 4 Dec; PARSE decides, IXI reported): PASS if (1) <= 0.80, (2) median drops
>= 0.5 mm, and at the fuse-and-decode threshold tips matched go up and junctions matched do not go down.
Iteration 1 (tip_graph, 4 Dec ~10:40) used a 6 mm sphere around tips for (2) and only the patch threshold for (4); its
files are tip_gate_{parse,ixi}_20261204.json.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

R = Path('/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph')
sys.path[:0] = [str(R), str(R / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate, make_dataset  # noqa: E402

entry = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else 'tip_only'
assert mode in D.TIP_MODES
RUN = {'PARSE-simp2': 'spline6_unet_wide_long_r1128', 'IXI-simp2': 'spline6_unet_wide_long_r1111'}[entry]
T_VOL = {'PARSE-simp2': 0.20, 'IXI-simp2': 0.30}[entry]    # frozen fuse-and-decode node threshold
T_PATCH = {'PARSE-simp2': 0.30, 'IXI-simp2': 0.35}[entry]  # adopted patch decoding node threshold
STEPS, BATCH, LR = 3000, 8, 1e-3
dev = 'cuda'
torch.manual_seed(364505)
O = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030') / entry
plan = json.loads(PLAN.read_text())['datasets'][entry]
original = Path(json.loads((Path(plan['root']) / 'simplify_manifest.json').read_text())['source'])
pid = {r['sample_id']: r['patient_id'] for r in csv.DictReader((original / 'patch_index.csv').open())}
patients = sorted({pid[i] for i in plan['train_ids']})
held = set(patients[::5])
fit_ids = [i for i in plan['train_ids'] if pid[i] not in held]
held_ids = [i for i in plan['train_ids'] if pid[i] in held]
held_ids = held_ids[::max(1, len(held_ids) // 256)][:256]
print(f'{entry} {mode}: {len(patients)} training subjects, {len(held)} held out; fit patches {len(fit_ids)}, held-out patches {len(held_ids)}', flush=True)

D.OFFSET_MODE, D.OFFSET_HEAD = mode, True
model = D.DenseGraph('spline', 6, backbone='unet_wide', feature_channels=32)
st = torch.load(O / RUN / 'model.pt', map_location='cpu')['model']
missing, _ = model.load_state_dict({k: v for k, v in st.items() if k.startswith('unet.')}, strict=False)
assert not [k for k in missing if k.startswith('unet.')]
model = model.to(dev)
model.requires_grad_(False)
model.offset_head.requires_grad_(True)
model.eval()
model.offset_head.train()
opt = torch.optim.AdamW(model.offset_head.parameters(), lr=LR, weight_decay=1e-4)
fit_ds = make_dataset(entry, fit_ids, augment=True)
loader = torch.utils.data.DataLoader(fit_ds, batch_size=BATCH, sampler=torch.utils.data.RandomSampler(fit_ds, replacement=True, num_samples=STEPS * BATCH),
                                     num_workers=8, collate_fn=collate, drop_last=True)
t0 = time.time()
for step, (images, nodes, edges, geometry) in enumerate(loader, 1):
    images = images.to(dev)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        with torch.no_grad():
            trunk = model.unet(images)
        out = D.add_long_offsets(model, trunk, images)
    loss = D.tip_mode_loss(out.float(), nodes, edges, geometry, dev)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.offset_head.parameters(), 5.0)
    opt.step()
    if step % 500 == 0 or step == 1:
        print(f'step {step} loss {float(loss):.4f} ' + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in D.NODE_TERMS.items() if k.startswith('offset_')}) + f' {time.time() - t0:.0f} s', flush=True)
model.offset_head.eval()



def dedup_keep(pos, score, vox_to_mm, r=D.DEDUP_MM):
    """Keep mask in the original order, the same greedy rule as D.dedup_shifted."""
    keep = torch.zeros(len(pos), dtype=torch.bool, device=pos.device)
    if len(pos) == 0:
        return keep
    order = score.argsort(descending=True)
    p = pos.float() @ vox_to_mm.T
    kept = []
    for i in order.tolist():
        if not kept or float((p[kept] - p[i]).norm(dim=1).min()) > r:
            keep[i] = True
            kept.append(i)
    return keep


save = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/graph_offsets_20261204')
save.mkdir(parents=True, exist_ok=True)
torch.save(dict(head=model.offset_head.state_dict(), entry=entry, mode=mode, run=RUN), save / f'head_{entry.split("-")[0].lower()}_{mode}.pt')
held_ds = make_dataset(entry, held_ids, augment=False)
TS = {'vol': T_VOL, 'patch': T_PATCH}
cnt = {f'{k}_{v}_{w}': 0 for k in ('tips', 'junc', 'exit', 'pred') for v in ('before', 'dedup', 'nodedup') for w in TS}
cnt.update({f'{k}_{w}': 0 for k in ('rescued_dedup', 'lost_dedup', 'rescued_nodedup', 'lost_nodedup') for w in TS})
buckets = {f'{v}_{w}': dict(a=0, b=0, c=0, d=0) for v in ('dedup', 'nodedup') for w in TS}
with torch.no_grad():
    for k in range(0, len(held_ds), BATCH):
        images, nodes, edges, geometry = collate([held_ds[i] for i in range(k, min(k + BATCH, len(held_ds)))])
        images = images.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            trunk = model.unet(images)
            out = D.add_long_offsets(model, trunk, images)
        trunk, out = trunk.float(), out.float()
        heat = trunk[:, :1].sigmoid()
        pk = (heat == F.max_pool3d(heat, 3, 1, 1)) & (heat >= 0.20)
        for b in range(len(images)):
            v = nodes[b].to(dev).float() * D.SIZE
            e = edges[b].to(dev).long().reshape(-1, 2)
            if not len(v) or not len(e):
                continue
            mm = geometry[b]['metric'].to(dev).float() / D.SIZE
            deg = torch.bincount(e.reshape(-1), minlength=len(v))
            exit_ = (deg == 1) & (torch.minimum(v + 0.5, D.SIZE - 0.5 - v).min(1).values < 1.5)
            real_tip, junc = (deg == 1) & ~exit_, deg >= 3
            idx = pk[b, 0].nonzero().float()
            if not len(idx):
                continue
            sc = heat[b, 0][pk[b, 0]]
            ii = idx.long()
            before = idx + trunk[b, 1:4][:, ii[:, 0], ii[:, 1], ii[:, 2]].T
            after = idx + out[b, 1:4][:, ii[:, 0], ii[:, 1], ii[:, 2]].T
            g = geometry[b]['guides'].to(dev).float() * D.SIZE
            for w, thr in TS.items():
                th = (sc >= thr).nonzero()[:, 0]
                if not len(th):
                    continue
                keep = dedup_keep(after[th], sc[th], mm)
                variants = {'before': (th, before), 'dedup': (th[keep], after), 'nodedup': (th, after)}
                maps = {}
                for name, (sel, P) in variants.items():
                    mp = D.match(P[sel] @ mm.T, v @ mm.T)
                    maps[name] = {int(sel[i]): gj for i, gj in mp.items()}  # peak index -> GT node
                    gi = torch.tensor(sorted(mp.values()), dtype=torch.long, device=dev)
                    cnt[f'pred_{name}_{w}'] += len(sel)
                    if len(gi):
                        cnt[f'tips_{name}_{w}'] += int(real_tip[gi].sum()); cnt[f'junc_{name}_{w}'] += int(junc[gi].sum()); cnt[f'exit_{name}_{w}'] += int(exit_[gi].sum())
                tips_of = {name: {gj for gj in mp.values() if bool(real_tip[gj])} for name, mp in maps.items()}
                peak_of_tip_before = {gj: i for i, gj in maps['before'].items() if bool(real_tip[gj])}
                kept_set = set(th[keep].tolist())
                for name in ('dedup', 'nodedup'):
                    cnt[f'rescued_{name}_{w}'] += len(tips_of[name] - tips_of['before'])
                    lost = tips_of['before'] - tips_of[name]
                    cnt[f'lost_{name}_{w}'] += len(lost)
                    for t in lost:
                        i = peak_of_tip_before[t]
                        dt = float(((after[i] - v[t]) @ mm.T).norm())
                        if dt <= 2.0:
                            bk = 'a' if (name == 'dedup' and i not in kept_set) else 'd'
                        else:
                            kk = int(((e[:, 0] == t) | (e[:, 1] == t)).nonzero()[0, 0])
                            dense = F.interpolate(g[kk:kk + 1].transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)[0]
                            if (dense[-1] - v[t]).norm() < (dense[0] - v[t]).norm():
                                dense = dense.flip(0)  # from the tip inward
                            arc = torch.cat([torch.zeros(1, device=dev), ((dense[1:] - dense[:-1]) @ mm.T).norm(dim=1).cumsum(0)])
                            j = int(torch.searchsorted(arc, torch.tensor([2.0], device=dev)).clamp(max=len(arc) - 1))
                            u = (v[t] - dense[j]) @ mm.T
                            u = u / u.norm().clamp_min(1e-6)  # outward tangent (mm)
                            bk = 'b' if float(((after[i] - v[t]) @ mm.T) @ u) > 0 else 'c'
                        buckets[f'{name}_{w}'][bk] += 1
c = cnt
res = dict(entry=entry, mode=mode, run=RUN, held_patches=len(held_ids), thresholds=TS, matching=cnt, lost_tip_buckets=buckets)
bk = buckets['dedup_vol']
a_largest = bk['a'] >= max(bk['b'], bk['c'], bk['d']) and bk['a'] > 0
res['parse_go'] = bool(c['tips_nodedup_vol'] > c['tips_before_vol'] and c['junc_nodedup_vol'] >= c['junc_before_vol'] and a_largest)
res['ixi_hold'] = bool(c['tips_nodedup_vol'] >= c['tips_before_vol'])
out_path = R / f'experiments/graph_offsets_20261203/tip_readout_{entry.split("-")[0].lower()}_{mode}_20261204.json'
out_path.write_text(json.dumps(res, indent=1, default=float) + '\n')
print('RESULT ' + json.dumps(res), flush=True)
for w, thr in TS.items():
    print(f'{entry} at {thr}: tips before {c[f"tips_before_{w}"]}, with merge {c[f"tips_dedup_{w}"]} (+{c[f"rescued_dedup_{w}"]} / -{c[f"lost_dedup_{w}"]}), '
          f'without merge {c[f"tips_nodedup_{w}"]} (+{c[f"rescued_nodedup_{w}"]} / -{c[f"lost_nodedup_{w}"]}); junctions {c[f"junc_before_{w}"]} / {c[f"junc_dedup_{w}"]} / '
          f'{c[f"junc_nodedup_{w}"]}; exits {c[f"exit_before_{w}"]} / {c[f"exit_dedup_{w}"]} / {c[f"exit_nodedup_{w}"]}; predicted {c[f"pred_before_{w}"]} / '
          f'{c[f"pred_dedup_{w}"]} / {c[f"pred_nodedup_{w}"]}; lost-tip buckets with merge {buckets[f"dedup_{w}"]}, without {buckets[f"nodedup_{w}"]}', flush=True)
print(f'DECISION {entry}: ' + (f'PARSE GO={res["parse_go"]}' if entry.startswith('PARSE') else f'IXI HOLD={res["ixi_hold"]}'), flush=True)
