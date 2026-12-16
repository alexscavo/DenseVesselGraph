#!/usr/bin/env python3
"""Radius head v0 on the frozen PARSE model (8 Dec 2026; design in docs/research/radius_20261208.md).

Question: can the stage-2 corridor features of the adopted model (frozen: traced_unet_wide_long_r1128) predict the vessel
radius along each edge? Nothing of the frozen model changes; only a new head is trained, so the graph is identical.

Head   x (the edge features path_features() gives the edge and geometry heads) -> MLP 256 -> K_R = 6 controls of a
       clamped cubic B-spline of log radius (voxels) over the same 64 samples t as the shape curve (models/spline.py).
       Last layer zero, bias = log of the median training guide radius: the head starts as a constant.
Target guide_radius_mm of the radius cache (scripts/radius_cache_20261208.py): the GT radius at the 64 guide points of
       each GT edge, oriented as D.guide_for orients the guide.
Loss   per positive pair (candidate pair matched to a GT edge), L1 on log radius (voxels, floor R_MIN), matched by
       nearest point in mm in both directions between the frozen predicted curve (detached) and the GT guide, averaged.
       Pairs from both candidate sources the model was trained with: GT nodes jittered 0.5 mm, and predicted peaks at
       --peak-threshold (0.2 = the PARSE training value and the adopted PARSE node threshold).
Eval   monitor_train (training patches) and the validation patches (reporting only: no choice is made on them). Sources:
       'gt' = exact GT nodes (every GT edge that becomes a candidate, thick ones included); 'pred' = predicted peaks at
       --peak-threshold, plain heat (no flip averaging), the positive candidate pairs; 'pred_accepted' = those with edge
       score >= --edge-threshold (0.70 = the adopted PARSE edge threshold, plain edge logit). Error at each GT guide
       point against the prediction at the nearest curve sample; length-weighted. Predictors: head; head's own edge mean
       (does r(t) beat one radius per edge?); constant = training median; GT K6 / GT K1 projections (floors).
       Patient-paired bootstrap CIs over the patients of the split.
--joint (8 Dec 2026): evaluate the radius head trained INSIDE --frozen (a stage-2 run with --radius-controls; joint
training), with the same evaluation; nothing is trained.
usage: radius_head_20261208.py --output DIR [--updates N] [--smoke] [--evaluate-only] [--frozen RUN --joint]
"""
import argparse
import json
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_traced_20261030 as T  # noqa: E402
import dense_graph_20261030 as D  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, collate, make_dataset  # noqa: E402
from models.spline import cubic_basis  # noqa: E402

K_R, R_MIN = 6, 0.25  # controls; log floor in voxels
FROZEN = Path('/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/dense_graph_20261030/PARSE-simp2/traced_unet_wide_long_r1128')
CACHE_JSON = ROOT / 'experiments/radius_v0_20261208/radius_cache.json'
BINS = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, np.inf)  # mm


class JointHead(nn.Module):
    """The radius head of a jointly trained model (T.TracedDenseGraph.path_radius), with RadiusHead's interface."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.path_radius(x)


class RadiusHead(nn.Module):
    def __init__(self, width, bias, controls=K_R):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, controls))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, float(bias))
        self.register_buffer('basis', cubic_basis(controls, T.SAMPLES)[0])  # (64, K)

    def forward(self, x):
        """log radius (voxels) at the 64 curve samples, (P, 64)."""
        return self.net(x) @ self.basis.T


def load_frozen(run_dir, device):
    final = json.loads((run_dir / 'final.json').read_text())
    T.apply_saved_mode(final)  # includes radius_k of a joint run (its head is then built and loaded)
    ns = Namespace(evaluate_only=True, backbone=None, sigma=None, nms=None)
    D.configure_node_ideas(ns, run_dir)
    assert D.OFFSET_MODE == 'ball' and not T.MODE['roles'] and not T.MODE['two_hop'], 'v0 assumes the adopted decoding'
    D.resolve_heat(ns, run_dir)  # D.NMS = the run's window (5)
    T.MODE['bridge'] = False
    model = T.TracedDenseGraph(gap_features=T.MODE['gap_features'], two_hop=False, passthrough=False,
                               backbone=D.resolve_backbone(ns, run_dir), feature_channels=final['feature_channels']).to(device)
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location=device)['model'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, final


def oriented_targets(pairs, mapping, gt_edges, guides, radii, gt_vox):
    """Guides and their radii for positive pairs, oriented from the GT node matched to a (rule of D.guide_for)."""
    index = {tuple(sorted(map(int, e))): k for k, e in enumerate(gt_edges.tolist())}
    refs, rads, ids = [], [], []
    for a, b in pairs.tolist():
        k = index[tuple(sorted((mapping[a], mapping[b])))]
        g, r = guides[k], radii[k]
        if (g[0] - gt_vox[mapping[a]]).norm() > (g[-1] - gt_vox[mapping[a]]).norm():
            g, r = g.flip(0), r.flip(0)
        refs.append(g), rads.append(r), ids.append(k)
    return torch.stack(refs), torch.stack(rads), ids


@torch.no_grad()
def positive_edges(model, feats, heat, prob, cand, mapping, gt_vox, gt_edges, guides, radii, metric, contacts, dist_b, label_b):
    """Features, frozen curves and oriented GT targets of the positive candidate pairs of one patch (None if none)."""
    if len(cand) < 2:
        return None
    pairs = T.patch_candidates(cand, metric, contacts)
    if len(pairs) == 0:
        return None
    pos = D.pair_labels(pairs, mapping, gt_edges).bool()
    if not pos.any():
        return None
    pairs = pairs[pos]
    paths, traced = T.build_paths(cand, pairs, contacts, dist_b, label_b)
    x = model.path_features(feats, heat, paths, prob)
    m = metric[None].expand(len(paths), 3, 3)
    interior = T.choose_interior(T.to_mm(paths, m), traced, T.voxel_size(metric))
    curve = model.path_curves(x, paths, interior, traced)
    ref, rad, ids = oriented_targets(pairs, mapping, gt_edges, guides, radii, gt_vox)
    score = model.edge_head(x).squeeze(-1).sigmoid()
    return dict(x=x, curve=curve, ref=ref, rad_vox=rad / T.voxel_size(metric), m=m, ids=ids, traced=traced, score=score)


def nearest(curve, ref, m):
    d = torch.cdist(T.to_mm(curve, m), T.to_mm(ref, m))  # (P, 64 curve, 64 guide)
    return d.argmin(2), d.argmin(1)  # curve -> guide, guide -> curve


def radius_loss(lr, e):
    lg = e['rad_vox'].clamp_min(R_MIN).log()
    c2g, g2c = nearest(e['curve'], e['ref'], e['m'])
    return 0.5 * ((lr - lg.gather(1, c2g)).abs().mean(1) + (lr.gather(1, g2c) - lg).abs().mean(1))


@torch.no_grad()
def forward_sources(model, images, nodes, edges, geometry, device, threshold, jitter):
    """Per source ('gt', 'pred'): list over patches of positive_edges() results (None where none)."""
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        out = model.forward_image(images.to(device))
    feats, heat, prob = out[:, 5:].float(), out[:, :1].float().sigmoid(), out[:, 4].float().sigmoid()
    found = D.peaks(out, threshold)
    result = {}
    for kind in ('gt', 'pred'):
        cands, maps = [], []
        for b in range(len(images)):
            metric = geometry[b]['metric'].to(device) / T.SIZE
            gt_vox = nodes[b].to(device) * T.SIZE
            if kind == 'gt':
                c = gt_vox + (torch.randn_like(gt_vox) * (0.5 / (metric.norm(dim=0) if T.JITTER_PER_AXIS else float(metric[0].norm()))) if jitter else 0)
                mp = {i: i for i in range(len(gt_vox))}
            else:
                c = found[b][0][:D.MAX_PEAKS]
                mp = D.match(c @ metric.T, gt_vox @ metric.T)
            cands.append(c), maps.append(mp)
        contacts, dist, label = T.traced_pairs(prob, cands, None)
        result[kind] = [positive_edges(model, feats[b], heat[b], prob[b], cands[b], maps[b], nodes[b].to(device) * T.SIZE,
                                       edges[b].to(device), geometry[b]['guides'].to(device) * T.SIZE,
                                       geometry[b]['guide_radius_mm'].to(device), geometry[b]['metric'].to(device) / T.SIZE,
                                       contacts[b], dist[b], label[b]) for b in range(len(images))]
    return result


def train(a, model, head, plan, device, out_dir):
    ids = plan['train_ids'][:8] if a.smoke else plan['train_ids']
    ds = make_dataset(a.entry, ids, augment=True, flip=False)  # the frozen run's augmentation (rotations, no flips)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=a.updates * a.batch)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers, collate_fn=collate,
                                         drop_last=True, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.updates, pct_start=0.05)
    log = (out_dir / 'training.jsonl').open('w')
    start, step = time.time(), 0
    for images, nodes, edges, geometry in loader:
        step += 1
        src = forward_sources(model, images, nodes, edges, geometry, device, a.peak_threshold, jitter=True)
        terms, counts = [], {}
        for kind, per in src.items():
            es = [e for e in per if e is not None]
            counts[kind] = sum(len(e['ids']) for e in es)
            terms += [radius_loss(head(e['x']), e) for e in es]
        if not terms:
            continue
        loss = torch.cat(terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1 or a.smoke:
            row = dict(step=step, seconds=time.time() - start, radius_l1_log=float(loss), pairs=counts,
                       max_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print('STEP ' + json.dumps(row), flush=True)
    torch.save(dict(head=head.state_dict(), k_r=K_R, r_min=R_MIN, frozen=str(a.frozen), args={k: str(v) for k, v in vars(a).items()}),
               out_dir / 'radius_head.pt')


@torch.no_grad()
def evaluate(a, model, head, ids, device):
    ds = make_dataset(a.entry, ids, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers, collate_fn=collate)
    rows, offset, gt_len = [], 0, {}
    for images, nodes, edges, geometry in loader:
        src = forward_sources(model, images, nodes, edges, geometry, device, a.peak_threshold, jitter=False)
        for b in range(len(images)):
            sid = ds.records[offset + b].sample_id
            patient = patient_of(sid)
            g = geometry[b]['guides'] * T.SIZE @ (geometry[b]['metric'] / T.SIZE).T
            gt_len[patient] = gt_len.get(patient, 0.0) + float((g[:, 1:] - g[:, :-1]).norm(dim=-1).sum())
            for kind, per in src.items():
                e = per[b]
                if e is None:
                    continue
                lr = head(e['x'])
                _, g2c = nearest(e['curve'], e['ref'], e['m'])
                vox = T.voxel_size(geometry[b]['metric'].to(device) / T.SIZE)
                pred = (lr.gather(1, g2c).exp() * vox).cpu().numpy()  # mm, at each GT guide point
                mean = (lr.mean(1, keepdim=True).exp() * vox).expand(-1, T.SAMPLES).cpu().numpy()
                ref_mm = T.to_mm(e['ref'], e['m'])
                length = (ref_mm[:, 1:] - ref_mm[:, :-1]).norm(dim=-1).sum(-1).cpu().numpy()
                gt = (e['rad_vox'] * vox).cpu().numpy()
                for k in range(len(e['ids'])):
                    rows.append(dict(sample=sid, patient=patient, source=kind, edge=e['ids'][k], length_mm=float(length[k]),
                                     gt=gt[k], head=pred[k], head_mean=mean[k], score=float(e['score'][k]),
                                     traced=bool(e['traced'][k])))
        offset += len(images)
    return rows, gt_len


def patient_of(sid):
    """9 Dec 2026: patient id of sample_<patient>_<index> (PARSE, IXI, BRAVA, TopBrain, SyntheticMRI); other naming
    (e.g. pretraining sources train_plants_sample_000078, which have no patients) -> the sample itself."""
    import re
    m = re.fullmatch(r'sample_([^_]+)_\d+', sid)
    return m.group(1) if m else sid


def binned(v, W, binidx, i):
    w = W[binidx == i].sum()
    return float((v * W)[binidx == i].sum() / w) if w > 0 else None


def entry_voxel_mm(plan):
    """9 Dec 2026: mean voxel edge (mm) of the entry's first training patch (spline cache metric: normalised -> mm),
    for the radius head's initial bias; PARSE 0.5 (the constant used before), IXI ~0.58."""
    root = Path(plan['root'])
    metric = np.load(root / 'train' / 'spline' / f"{plan['train_ids'][0]}.npz")['metric']
    return float(np.linalg.norm(metric, axis=0).mean() / T.SIZE)


def summarise(rows, gt_len, const_mm, edge_threshold, seed=0):
    basis = cubic_basis(K_R, T.SAMPLES)[0].double().numpy()
    proj = basis @ np.linalg.pinv(basis)
    res = {}
    subsets = dict(gt=lambda r: r['source'] == 'gt', pred=lambda r: r['source'] == 'pred',
                   pred_accepted=lambda r: r['source'] == 'pred' and r['score'] >= edge_threshold)
    rng = np.random.default_rng(seed)
    for name, keep in subsets.items():
        rs = [r for r in rows if keep(r)]
        if not rs:
            continue
        G = np.stack([r['gt'] for r in rs]).astype(float)
        W = np.stack([np.full(T.SAMPLES, r['length_mm'] / T.SAMPLES) for r in rs])
        lg = np.log(np.maximum(G, 1e-6))
        preds = dict(head=np.stack([r['head'] for r in rs]), head_edge_mean=np.stack([r['head_mean'] for r in rs]),
                     constant=np.full_like(G, const_mm), gt_k6=np.exp(lg @ proj.T), gt_k1=np.exp(lg.mean(1, keepdims=True)) * np.ones_like(G))
        pat = np.array([r['patient'] for r in rs])
        patients = sorted(set(pat))
        out = dict(edges=len(rs), length_mm=float(W.sum()),
                   coverage_of_gt_length=float(W.sum() / sum(gt_len.values())) if name != 'pred_accepted' else None,  # 9 Dec: all evaluated patients
                   patients=len(patients), bins_mm=[str(b) for b in BINS])
        binidx = np.digitize(G, BINS[1:-1])
        out['length_share_by_bin'] = [float(W[binidx == i].sum() / W.sum()) for i in range(len(BINS) - 1)]
        per_patient = {}
        for k, P in preds.items():
            err, rel, logr = np.abs(P - G), np.abs(P - G) / np.maximum(G, 1e-6), np.log(np.maximum(P, 1e-6)) - lg
            out[k] = dict(mae_mm=float((err * W).sum() / W.sum()), rel=float((rel * W).sum() / W.sum()),
                          log_bias=float((logr * W).sum() / W.sum()),
                          within_0p25mm=float((W * (err <= 0.25)).sum() / W.sum()),
                          mae_mm_by_bin=[binned(err, W, binidx, i) for i in range(len(BINS) - 1)],  # 9 Dec: None for an empty bin
                          rel_by_bin=[binned(rel, W, binidx, i) for i in range(len(BINS) - 1)])
            per_patient[k] = np.array([[(err * W)[pat == p].sum(), W[pat == p].sum()] for p in patients])
        boots = {}
        for other in ('constant', 'head_edge_mean'):
            a_, b_ = per_patient['head'], per_patient[other]
            diff = a_[:, 0].sum() / a_[:, 1].sum() - b_[:, 0].sum() / b_[:, 1].sum()
            draws = []
            for _ in range(2000):
                i = rng.integers(0, len(patients), len(patients))
                draws.append(a_[i, 0].sum() / a_[i, 1].sum() - b_[i, 0].sum() / b_[i, 1].sum())
            boots[f'head_minus_{other}_mae_mm'] = dict(diff=float(diff), ci95=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                                                       patients_better=int(sum(a_[j, 0] / a_[j, 1] < b_[j, 0] / b_[j, 1] for j in range(len(patients)))))
        out['paired'] = boots
        res[name] = out
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--entry', default='PARSE-simp2-radius')
    p.add_argument('--frozen', type=Path, default=FROZEN)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--updates', type=int, default=4000)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--peak-threshold', type=float, default=0.2)
    p.add_argument('--edge-threshold', type=float, default=0.7)
    p.add_argument('--seed', type=int, default=364505)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--evaluate-only', action='store_true')
    p.add_argument('--cache-json', type=Path, help='radius cache stats (constant baseline); default PARSE (9 Dec 2026: IXI)')
    p.add_argument('--joint', action='store_true', help='evaluate the radius head inside --frozen (joint training)')
    p.add_argument('--jitter-per-axis', action='store_true', help='9 Dec 2026, opt-in: GT-node jitter per voxel axis (as the trainer flag)')
    a = p.parse_args()
    T.JITTER_PER_AXIS = bool(a.jitter_per_axis)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    a.output.mkdir(parents=True, exist_ok=True)
    model, final = load_frozen(a.frozen, device)
    plan = json.loads(PLAN.read_text())['datasets'][a.entry]
    stats = json.loads((a.cache_json or CACHE_JSON).read_text())['radius_mm_train']
    const_mm = stats['p50']
    width = model.edge_head[0].in_features
    head = RadiusHead(width, np.log(const_mm / entry_voxel_mm(plan))).to(device)  # initial bias only (9 Dec: the entry's voxel size; PARSE 0.5)
    if a.joint:
        assert T.MODE.get('radius_k') == K_R, f'{a.frozen} has no K_R={K_R} radius head'
        head = JointHead(model)
    elif a.evaluate_only:
        head.load_state_dict(torch.load(a.output / 'radius_head.pt', map_location=device)['head'])
    else:
        train(a, model, head, plan, device, a.output)
    head.eval()
    report = dict(definition=__doc__, frozen=str(a.frozen), joint=a.joint, entry=a.entry, k_r=K_R, r_min_vox=R_MIN, constant_mm=const_mm,
                  peak_threshold=a.peak_threshold, edge_threshold=a.edge_threshold, nms=D.NMS, updates=a.updates, lr=a.lr)
    for split, ids in (('monitor_train', plan['monitor_train']), ('val', plan['val_ids'])):
        ids = ids[:16] if a.smoke else ids
        t0 = time.time()
        rows, gt_len = evaluate(a, model, head, ids, device)
        report[split] = dict(patches=len(ids), seconds=time.time() - t0, **summarise(rows, gt_len, const_mm, a.edge_threshold))
        np.savez_compressed(a.output / f'rows_{split}.npz', **{k: np.array([r[k] for r in rows]) for k in rows[0]} if rows else {})
        print(split, json.dumps({k: v for k, v in report[split].items()}, indent=1)[:4000], flush=True)
    (a.output / ('radius_eval_smoke.json' if a.smoke else 'radius_eval.json')).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
