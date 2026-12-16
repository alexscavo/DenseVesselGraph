"""Head-only generalisation gate for the tip offset modes (4 Dec 2026, 1 GPU, training data only).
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


def tip_field(nodes, edges, geometry):
    if mode == 'tip_only':
        tgt, cls = D.tip_only_field(nodes, edges, geometry, dev)
        return tgt, cls == 2
    tgt, reg, tipb = D.tip_offset_field(nodes, edges, geometry, dev)
    return tgt, reg & tipb


held_ds = make_dataset(entry, held_ids, augment=False)
acc = dict(l1=0.0, zero=0.0, l1_before=0.0, cos=[], se_before=[], se_after=[], se_move=[], se_move_cos=[], se_in_tip=[], pushed=0, matched_total=0)
TS = {'vol': T_VOL, 'patch': T_PATCH}
cnt = {f'{k}_{tag}_{w}': 0 for k in ('tips', 'junc', 'exit', 'pred') for tag in ('before', 'after') for w in TS}
cnt.update(gt_tips=0, gt_junc=0)
with torch.no_grad():
    for k in range(0, len(held_ds), BATCH):
        images, nodes, edges, geometry = collate([held_ds[i] for i in range(k, min(k + BATCH, len(held_ds)))])
        images = images.to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            trunk = model.unet(images)
            out = D.add_long_offsets(model, trunk, images)
        trunk, out = trunk.float(), out.float()
        tgt, tipm = tip_field(nodes, edges, geometry)
        L = tgt.norm(dim=1)
        m = tipm & (L >= 3) & (L <= 8)
        if m.any():
            P, Pb, T = (x.permute(0, 2, 3, 4, 1)[m] for x in (out[:, 1:4], trunk[:, 1:4], tgt))
            acc['l1'] += float((P - T).abs().sum()); acc['l1_before'] += float((Pb - T).abs().sum()); acc['zero'] += float(T.abs().sum())
            acc['cos'].append(F.cosine_similarity(P, T, dim=1).cpu().numpy())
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
            cnt['gt_tips'] += int(real_tip.sum()); cnt['gt_junc'] += int(junc.sum())
            idx = pk[b, 0].nonzero().float()
            if not len(idx):
                continue
            sc = heat[b, 0][pk[b, 0]]
            ii = idx.long()
            before = idx + trunk[b, 1:4][:, ii[:, 0], ii[:, 1], ii[:, 2]].T
            after = idx + out[b, 1:4][:, ii[:, 0], ii[:, 1], ii[:, 2]].T
            # (2) short-end peaks: on the tip's own branch (<= 1.5 mm from its guide), 2-12 voxels from the tip
            g = geometry[b]['guides'].to(dev).float() * D.SIZE
            best_d = torch.full((len(idx),), float('inf'), device=dev)
            best_t = torch.full((len(idx),), -1, dtype=torch.long, device=dev)
            for t in real_tip.nonzero()[:, 0].tolist():
                kk = int(((e[:, 0] == t) | (e[:, 1] == t)).nonzero()[0, 0])
                dense = F.interpolate(g[kk:kk + 1].transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)[0]
                lat = torch.cdist(idx @ mm.T, dense @ mm.T).min(1).values
                dt = (idx - v[t]).norm(dim=1)
                ok = (lat <= 1.5) & (dt >= 2) & (dt <= 12) & (dt < best_d)
                best_d = torch.where(ok, dt, best_d)
                best_t = torch.where(ok, torch.full_like(best_t, t), best_t)
            se = best_t >= 0
            if se.any():
                tip_mm = v[best_t[se]] @ mm.T
                acc['se_before'] += ((before[se] @ mm.T) - tip_mm).norm(dim=1).tolist()
                acc['se_after'] += ((after[se] @ mm.T) - tip_mm).norm(dim=1).tolist()
                mv = after[se] - before[se]
                acc['se_move'] += (mv @ mm.T).norm(dim=1).tolist()
                acc['se_move_cos'] += F.cosine_similarity(mv, v[best_t[se]] - idx[se], dim=1).tolist()
                js = ii[se]
                acc['se_in_tip'] += tipm[b][js[:, 0], js[:, 1], js[:, 2]].tolist()
            # (3) already matched peaks pushed out
            db = torch.cdist(before @ mm.T, v @ mm.T)
            nb_, dmin = db.argmin(1), db.min(1).values
            okm = dmin <= 2.0
            acc['matched_total'] += int(okm.sum())
            if okm.any():
                acc['pushed'] += int((((after[okm] @ mm.T) - (v[nb_[okm]] @ mm.T)).norm(dim=1) > 2.0).sum())
            # (4) matching at two thresholds
            for w, thr in TS.items():
                th = sc >= thr
                for tag, pos in (('before', before[th]), ('after', after[th])):
                    s_, anc = sc[th], idx[th]
                    if tag == 'after':
                        pos, s_, anc = D.dedup_shifted(pos, s_, anc, mm)
                    mp = D.match(pos @ mm.T, v @ mm.T)
                    gi = torch.tensor(sorted(mp.values()), dtype=torch.long, device=dev)
                    cnt[f'pred_{tag}_{w}'] += len(pos)
                    if len(gi):
                        cnt[f'tips_{tag}_{w}'] += int(real_tip[gi].sum()); cnt[f'junc_{tag}_{w}'] += int(junc[gi].sum()); cnt[f'exit_{tag}_{w}'] += int(exit_[gi].sum())
q = lambda x: [round(float(y), 3) for y in np.percentile(x, [25, 50, 75])] if len(x) else None
l1z, l1zb = acc['l1'] / max(acc['zero'], 1e-9), acc['l1_before'] / max(acc['zero'], 1e-9)
cos = float(np.mean(np.concatenate(acc['cos']))) if acc['cos'] else float('nan')
seb, sea = np.asarray(acc['se_before']), np.asarray(acc['se_after'])
res = dict(entry=entry, mode=mode, run=RUN, held_subjects=sorted(held), held_patches=len(held_ids), steps=STEPS, thresholds=TS,
           tip_basin_3_8=dict(l1_over_zero=l1z, l1_over_zero_before=l1zb, cosine=cos),
           short_end_peaks=dict(n=int(len(seb)), median_mm_before=float(np.median(seb)) if len(seb) else None,
                                median_mm_after=float(np.median(sea)) if len(sea) else None,
                                within_2mm_before=float((seb <= 2).mean()) if len(seb) else None, within_2mm_after=float((sea <= 2).mean()) if len(sea) else None,
                                move_mm_quartiles=q(acc['se_move']), move_cos_quartiles=q(acc['se_move_cos']),
                                in_tip_class=float(np.mean(acc['se_in_tip'])) if acc['se_in_tip'] else None),
           matched_before_pushed_out=dict(n=acc['matched_total'], share=acc['pushed'] / max(acc['matched_total'], 1)),
           matching=cnt)
gate = bool(l1z <= 0.80 and len(seb) and (np.median(seb) - np.median(sea)) >= 0.5
            and cnt['tips_after_vol'] > cnt['tips_before_vol'] and cnt['junc_after_vol'] >= cnt['junc_before_vol'])
res['gate'] = 'PASS' if gate else 'FAIL'
out_path = R / f'experiments/graph_offsets_20261203/tip_gate_{entry.split("-")[0].lower()}_{mode}_20261204.json'
out_path.write_text(json.dumps(res, indent=1, default=float) + '\n')
print('RESULT ' + json.dumps(res, default=float), flush=True)
c = cnt
print(f'GATE {res["gate"]} ({mode}): tip class 3-8 L1/zero {l1z:.2f} (before {l1zb:.2f}, cosine {cos:.2f}); short-end peaks n {len(seb)} '
      f'median {np.median(seb) if len(seb) else float("nan"):.2f} -> {np.median(sea) if len(sea) else float("nan"):.2f} mm, within 2 mm '
      f'{res["short_end_peaks"]["within_2mm_before"]} -> {res["short_end_peaks"]["within_2mm_after"]}, in tip class {res["short_end_peaks"]["in_tip_class"]}, '
      f'move {res["short_end_peaks"]["move_mm_quartiles"]} mm, cos {res["short_end_peaks"]["move_cos_quartiles"]}; '
      f'at {T_VOL}: tips {c["tips_before_vol"]} -> {c["tips_after_vol"]} of {c["gt_tips"]}, junctions {c["junc_before_vol"]} -> {c["junc_after_vol"]} of {c["gt_junc"]}, '
      f'exits {c["exit_before_vol"]} -> {c["exit_after_vol"]}, predicted {c["pred_before_vol"]} -> {c["pred_after_vol"]}; '
      f'at {T_PATCH}: tips {c["tips_before_patch"]} -> {c["tips_after_patch"]}, junctions {c["junc_before_patch"]} -> {c["junc_after_patch"]}; '
      f'matched peaks pushed out {res["matched_before_pushed_out"]["share"]:.3f}', flush=True)
