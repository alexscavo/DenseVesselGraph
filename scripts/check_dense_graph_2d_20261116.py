#!/usr/bin/env python3
"""Checks of the 2D twin (scripts/dense_graph_2d_20261116.py, dense_graph_traced_2d_20261116.py), 16 Nov 2026.

1. Coordinates: rotate_points / the flip rule against torch.rot90 / flip of a one-hot image; loader augmentation keeps the
   centreline target on the rotated / flipped image (target map of augmented sample == transformed target map).
2. Orientation against the image: contrast of the image on the GT centreline vs off it, for (row, col) and for the
   transposed order; the (row, col) order must give the larger contrast.
3. Oracle decoding through the real evaluation (D.evaluate): heat logits from the targets, offsets from the targets,
   edge scores = labels of the candidate pairs -> node / edge F1 (should be ~1).
4. Tracing coverage: centreline probability = GT centreline target, seeds = GT nodes; share of GT edges whose endpoint
   regions touch (traced candidates), as the 3D candidate coverage.
5. Flip mirroring: grid_sample of a flipped map at mirrored points equals the original sample.
6. One training step of each stage (both candidate sources), then predict + D.evaluate, with flip-averaged nodes and edges.
usage: check_dense_graph_2d_20261116.py --out report.json [--crops 32]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import dense_graph_20261030 as D  # noqa: E402
import dense_graph_traced_20261030 as T  # noqa: E402
import dense_graph_2d_20261116 as D2  # noqa: E402
import dense_graph_traced_2d_20261116 as T2  # noqa: E402

SIZE = D2.SIZE


def check_transforms():
    out = {}
    for k in range(4):
        bad = 0
        for _ in range(50):
            r, c = random.randrange(SIZE), random.randrange(SIZE)
            img = torch.zeros(1, SIZE, SIZE)
            img[0, r, c] = 1
            rot = torch.rot90(img, k, dims=(1, 2))
            got = (rot[0] == 1).nonzero()[0].float()
            want = D2.rotate_points(torch.tensor([float(r), float(c)]), k)
            bad += int(not torch.equal(got, want))
        out[f'rot{k}_mismatches'] = bad
    bad = 0
    for axis in range(2):
        r, c = 5.0, 77.0
        img = torch.zeros(1, SIZE, SIZE)
        img[0, int(r), int(c)] = 1
        got = (img.flip(1 + axis)[0] == 1).nonzero()[0].float()
        want = torch.tensor([r, c])
        want[axis] = SIZE - 1 - want[axis]
        bad += int(not torch.equal(got, want))
    out['flip_mismatches'] = bad
    return out


def augmented_target_agreement(dataset, ids):
    """Line target of an augmented sample vs the same transform applied to the line target of the plain sample."""
    D2._NOISE = lambda image: image  # no image noise for this check
    plain = D2.make_dataset(dataset, ids, augment=False)
    agree = []
    for flip in (False, True):
        aug = D2.make_dataset(dataset, ids, augment=True, flip=flip)
        for i in range(len(ids)):
            state = random.getstate()
            image_a, nodes_a, _, geo_a = aug[i]
            random.setstate(state)  # replay the same draws on a plain image to recover k and the flips
            k = random.randint(0, 3)
            flips = [random.random() < 0.5 for _ in range(2)] if flip else [False, False]
            image_p, nodes_p, _, geo_p = plain[i]
            want = torch.rot90(image_p, k, dims=(1, 2))
            for axis, f in enumerate(flips):
                if f:
                    want = want.flip(1 + axis)
            line_a = D2.targets([nodes_a], [geo_a], 'cpu')[3][0, 0]
            line_p = D2.targets([nodes_p], [geo_p], 'cpu')[3][0, 0]
            line_w = torch.rot90(line_p, k, dims=(0, 1))
            for axis, f in enumerate(flips):
                if f:
                    line_w = line_w.flip(axis)
            agree.append(dict(image_equal=bool(torch.equal(image_a, want)),
                              line_iou=float((line_a.bool() & line_w.bool()).sum() / (line_a.bool() | line_w.bool()).sum().clamp_min(1))))
    D2._NOISE = None
    return dict(image_equal=all(a['image_equal'] for a in agree), line_iou_min=min(a['line_iou'] for a in agree),
                line_iou_mean=float(np.mean([a['line_iou'] for a in agree])))


def orientation_contrast(dataset, ids):
    ds = D2.make_dataset(dataset, ids, augment=False)
    res = {'row_col': [], 'transposed': []}
    for i in range(len(ids)):
        image, nodes, _, geo = ds[i]
        line = D2.targets([nodes], [geo], 'cpu')[3][0, 0].bool()
        if line.sum() < 10:
            continue
        gray = image.mean(0)
        for name, m in (('row_col', line), ('transposed', line.T)):
            res[name].append(float((gray[m].mean() - gray[~m].mean()).abs()))
    return {k: float(np.mean(v)) for k, v in res.items()}


def oracle(dataset, ids):
    ds = D2.make_dataset(dataset, ids, augment=False)
    rows, covered, total = [], 0, 0
    for i in range(len(ids)):
        image, nodes, edges, geo = ds[i]
        heat, offset, peak, line = D2.targets([nodes], [geo], 'cpu')
        out = torch.zeros(1, D2.FEAT, SIZE, SIZE)
        out[:, :1] = torch.logit(heat.clamp(1e-6, 1 - 1e-6))
        out[:, 1:3] = offset
        p, score = D2.peaks(out, 0.5, nms=3)[0]
        metric = geo['metric'] / SIZE
        pairs = D.candidate_pairs(p @ metric.T)
        mapping = D.match(p @ metric.T, (nodes * SIZE) @ metric.T)
        labels = D.pair_labels(pairs, mapping, edges).numpy() if len(pairs) else np.zeros(0)
        rows.append(dict(sample_id=ds.records[i].sample_id, cache=str(ds.records[i].cache), nodes=D2.lift((p / SIZE).numpy()),
                         node_scores=np.ones(len(p)), pairs=pairs.numpy(), edge_scores=labels if len(pairs) else None, curves=None))
        gt = nodes * SIZE
        contacts, _, _ = T2.traced_pairs(line[:, 0], [gt])
        for a, b in edges.tolist():
            total += 1
            covered += int((min(a, b), max(a, b)) in contacts[0])
    ev = D.evaluate(rows, 0.5, 0.5, geometry=True)
    return dict(node_f1=ev['node_f1'], edge_f1=ev['edge_f1'], beta0_mae=ev['beta0_mae'], common_curve_f1=ev.get('common_curve_f1'),
                traced_gt_edge_coverage=covered / max(1, total), gt_edges=total)


def mirror_check():
    vol = torch.randn(3, SIZE, SIZE)
    pts = torch.rand(100, 2) * (SIZE - 1)
    sample = lambda v, q: F.grid_sample(v[None], (q / (SIZE - 1) * 2 - 1).flip(-1).view(1, -1, 1, 2), align_corners=True).view(3, -1)
    return {str(dims): float((sample(vol.flip([d - 1 for d in dims]), T2.mirror_points(pts, dims)) - sample(vol, pts)).abs().max())
            for dims in D2.FLIPS}


def tiny_training(dataset, ids):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    report = {}
    ds = D2.make_dataset(dataset, ids, augment=True)
    images, nodes, edges, geometry = D2.collate([ds[i] for i in range(min(4, len(ids)))])
    # stage 1
    model = D2.DenseGraph2D(backbone='unet_wide').to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    heat_t, offset_t, peak_t, line_t = D2.targets(nodes, geometry, device)
    out = model.forward_image(images.to(device))
    out = torch.cat([out[:, :1] + 6 * heat_t, out[:, 1:]], 1)  # make predicted peaks exist for the predicted-candidate branch
    terms = []
    for b, (p, _) in enumerate(D2.peaks(out.detach(), 0.2)):
        metric = geometry[b]['metric'].to(device) / SIZE
        for pred in (False, True):
            r = D2.patch_terms(model, out[b, D2.FEAT:].float(), out[b, :1].sigmoid(), p[:D.MAX_PEAKS] if pred else None, nodes[b].to(device) * SIZE,
                               edges[b].to(device), geometry[b]['guides'].to(device) * SIZE, metric, pred, 0.5, float(metric[0].norm()))
            if r is not None:
                terms.append(r[0] + (r[1].mean() if r[1] is not None else 0))
    loss = torch.stack(terms).mean() + D.focal(out[:, :1].float(), heat_t)
    opt.zero_grad()
    loss.backward()
    opt.step()
    report['stage1_loss'] = float(loss)
    stage1 = Path(ROOT / 'experiments/native2d_graphs_20261116/check-stage1.pt')
    torch.save(dict(model=model.state_dict(), args=dict(backbone='unet_wide')), stage1)
    # stage 2 (current recipe)
    T.MODE.update(arc_penalty=0.1, k_rule='fixed24', compress_tol=0.5, single_head=True)
    model2 = T2.TracedDenseGraph2D(backbone='unet_wide').to(device)
    report['warm_start'] = {k: v for k, v in D.warm_start(model2, stage1, device).items() if k != 'source'}
    stage1.unlink()
    opt = torch.optim.AdamW(model2.parameters(), lr=3e-4)
    out = model2.forward_image(images.to(device))
    prob = D2.targets(nodes, geometry, device)[3][:, 0]  # GT centreline as the tracing probability
    cands = [n.to(device) * SIZE for n in nodes]
    contacts, dist, label = T2.traced_pairs(prob, cands)
    terms, traced = [], []
    for b in range(len(cands)):
        metric = geometry[b]['metric'].to(device) / SIZE
        r = T2.patch_terms(model2, out[b, D2.FEAT:].float(), out[b, :1].sigmoid(), cands[b], nodes[b].to(device) * SIZE, edges[b].to(device),
                           geometry[b]['guides'].to(device) * SIZE, metric, {i: i for i in range(len(cands[b]))}, contacts[b], dist[b], label[b])
        if r is not None:
            terms.append(r[0] + (r[1].mean() if r[1] is not None else 0))
            traced.append(float(r[2].float().mean()))
    loss2 = torch.stack(terms).mean()
    opt.zero_grad()
    loss2.backward()
    opt.step()
    report.update(stage2_loss=float(loss2), stage2_traced_pair_fraction=float(np.mean(traced)), offsets_mask_pixels=int(T2.neighbourhood_offsets(nodes, device, 1.75)[1].sum()))
    # predict + evaluate with the adopted decoding (flip-averaged nodes and edges, window 5)
    D.NMS, D.FLIP_AVERAGE, T2.FLIP_AVERAGE_EDGES = 5, True, True
    eval_ds = D2.make_dataset(dataset, ids[:8], augment=False)
    rows = T2.predict(model2, eval_ds, device, 0.1, 0, 4)
    ev = D.evaluate(rows, 0.1, 0.5)
    report['predict_evaluate'] = dict(patches=ev['patches'], node_f1=ev['node_f1'], edge_f1=ev['edge_f1'],
                                      pairs=[len(r['pairs']) for r in rows], interior=sorted({int(x) for r in rows if r['interior'] is not None for x in r['interior']}),
                                      compressed=sorted({int(x) for r in rows if r.get('interior_compressed') is not None for x in r['interior_compressed']}))
    report['length_breakdown_bins'] = list(T.length_breakdown(rows, 0.1, 0.5))
    D.NMS, D.FLIP_AVERAGE, T2.FLIP_AVERAGE_EDGES = 3, False, False
    return report


class OracleImages(D2.Native2DDataset):
    """Image channels = (GT heat, GT centreline, 0): with OracleNet the network outputs follow the image, so flipped
    passes stay consistent and predict() runs tracing, curves, compression and flip-averaged edges on real candidates."""

    def __getitem__(self, index):
        image, nodes, edges, geo = super().__getitem__(index)
        heat, _, _, line = D2.targets([nodes], [geo], 'cpu')
        return torch.cat([heat[0], line[0], torch.zeros_like(line[0])]), nodes, edges, geo


def predict_path_check(dataset, ids):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    T.MODE.update(arc_penalty=0.1, k_rule='fixed24', compress_tol=0.5, single_head=True)
    model = T2.TracedDenseGraph2D(backbone='unet').to(device)
    base = model.forward_image

    def forward(images):
        out = base(images).float()
        logit = lambda x: torch.logit(x.clamp(1e-4, 1 - 1e-4))
        return torch.cat([logit(images[:, :1]), torch.zeros_like(out[:, 1:3]), logit(images[:, 1:2]), out[:, D2.FEAT:]], 1)
    model.forward_image = forward
    report = {}
    for nms, fa, fe in ((3, False, False), (5, True, True)):
        D.NMS, D.FLIP_AVERAGE, T2.FLIP_AVERAGE_EDGES = nms, fa, fe
        ds = OracleImages(D2.records(dataset, ids), augment=False)
        rows = T2.predict(model, ds, device, 0.5, 0, 4)
        ev = D.evaluate(rows, 0.5, 0.5)
        report[f'nms{nms}_flipavg{int(fa)}'] = dict(
            node_f1=ev['node_f1'], edge_f1=ev['edge_f1'], common_curve_f1=ev['common_curve_f1'],
            pairs_per_crop=float(np.mean([len(r['pairs']) for r in rows])),
            traced_fraction=float(np.mean(np.concatenate([r['traced'] for r in rows if r['traced'] is not None]))),
            interior=sorted({int(x) for r in rows if r['interior'] is not None for x in r['interior']}),
            compressed=sorted({int(x) for r in rows if r.get('interior_compressed') is not None for x in r['interior_compressed']}))
    D.NMS, D.FLIP_AVERAGE, T2.FLIP_AVERAGE_EDGES = 3, False, False
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--crops', type=int, default=32)
    p.add_argument('--only-predict', action='store_true')
    a = p.parse_args()
    if a.only_predict:
        report = {d: predict_path_check(d, D2.plan_entry(d)['monitor_train'][:a.crops]) for d in ('avwide-simp2', 'reaver-simp2', 'octasynth-simp2')}
        print('CHECK ' + json.dumps(report), flush=True)
        a.out.write_text(json.dumps(report, indent=1))
        return
    random.seed(0)
    torch.manual_seed(0)
    report = dict(transforms=check_transforms(), mirror_max_abs=mirror_check())
    print('CHECK ' + json.dumps(report), flush=True)
    for dataset in ('avwide-simp2', 'reaver-simp2', 'octasynth-simp2', 'avwide'):
        e = D2.plan_entry(dataset)
        ids = [i for i in e['monitor_train']][:a.crops]
        r = dict(augmentation=augmented_target_agreement(dataset, ids[:12]), orientation=orientation_contrast(dataset, ids),
                 oracle=oracle(dataset, ids))
        report[dataset] = r
        print('CHECK ' + json.dumps({dataset: r}), flush=True)
    report['tiny_training'] = tiny_training('avwide-simp2', D2.plan_entry('avwide-simp2')['monitor_train'][:16])
    print('CHECK ' + json.dumps({'tiny_training': report['tiny_training']}), flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
