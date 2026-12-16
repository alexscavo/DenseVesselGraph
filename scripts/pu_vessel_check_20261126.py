#!/usr/bin/env python3
"""Do the false node detections sit on vessel that the GT does not label? (26 Nov 2026; check before idea 1 of
docs/research/node_literature_20261126.md, positive-unlabelled node loss.)

Hypothesis: the node focal loss treats every unannotated voxel as background. If many real vessels / junctions in a
training patch are unannotated, the network is trained to suppress heat at structures that look exactly like
labelled ones, which would explain weak heat at real junctions that persists on training patches.

Measured on the TRAINING monitor (plan monitor_train, 256 patches per dataset), deployed model and decoding:
traced_unet_wide_long_r1111, node heat averaged over the 8 axis flips (D.decoding_output), 5x5x5 peak window, node
threshold of final-v2-nms5-flipavg-edges.json (selected on the training monitor). No test or validation data.

Vessel evidence independent of the GT: Frangi vesselness (skimage.filters.frangi, bright tubes, sigmas 0.75-3 voxels)
of the network input image, expressed as the within-patch percentile (0-100) so that patches with different
contrast are comparable; a point's value = max over its 3x3x3 neighbourhood. Reference distributions: true peaks
(matched to a GT node) and random voxels of the same patches. tau = 10th percentile of the true peaks' values
(per dataset): "on vessel" means at least as vessel-like as 90% of correct detections.

Groups of detections at the deployed threshold (2 mm one-to-one matching, inserted loop anchors don't-care, as the
evaluation): TP; FP duplicate (within 2 mm of a matched GT node); FP on a GT centreline (<= 1.5 mm, between nodes);
FP off the GT (the rest), split into patch face (<= 3 voxels) and interior. The model's own centreline probability
at each point is recorded too.

Decision rule (fixed before running): idea 1 is worth a fine-tune on a dataset if off-GT detections are >= 30% of
the false ones AND >= 50% of them are on vessel AND that share is >= 2x the random-voxel share. Also reported: the
share of strongly vessel-like voxels (>= tau) farther than 2 mm from every GT centreline (how much visible vessel the
GT leaves out).

usage: pu_vessel_check_20261126.py <entry> [--smoke]       (GPU job)
Output: experiments/node_literature_20261126/pu_vessel_check_<entry>[-smoke].json
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
OUT = ROOT / 'experiments/node_literature_20261126'
RUNS = Path(os.environ.get('SCRATCH', '/tmp')) / 'experiments/gnbm/dense_graph_20261030'
RUN = 'traced_unet_wide_long_r1111'
DECODING = 'final-v2-nms5-flipavg-edges.json'
TOL, CL_TOL, FACE = 2.0, 1.5, 3
SIGMAS = (0.75, 1.0, 1.5, 2.0, 3.0)
N_RANDOM = 200


def vesselness_percentile(image):
    """Within-patch percentile (0-100) of Frangi vesselness for bright tubes, 3x3x3 max-filtered."""
    from scipy.ndimage import maximum_filter
    from scipy.stats import rankdata
    from skimage.filters import frangi
    v = frangi(image.astype(np.float64), sigmas=SIGMAS, black_ridges=False, mode='reflect')
    v = np.nan_to_num(v)
    pct = (rankdata(v.ravel(), method='average') / v.size * 100).reshape(v.shape).astype(np.float32)
    return maximum_filter(pct, size=3, mode='nearest')


def at(volume, pts_vox):
    if len(pts_vox) == 0:
        return np.zeros(0, np.float32)
    q = np.clip(np.rint(pts_vox).astype(int), 0, volume.shape[0] - 1)
    return volume[q[:, 0], q[:, 1], q[:, 2]]


def collect(a):
    import torch
    import dense_graph_20261030 as D
    import dense_graph_traced_20261030 as T
    from node_heatmap_probe_20261030 import PLAN, collate, make_dataset
    from node_decode_study_20261113 import gt_of
    from diagnose_branch_relations import match_nodes

    run_dir = RUNS / a.entry / RUN
    final = json.loads((run_dir / 'final.json').read_text())
    thr = json.loads((run_dir / DECODING).read_text())['thresholds']['node']
    T.apply_saved_mode(final)
    model = T.TracedDenseGraph(backbone=final['backbone'], feature_channels=final['feature_channels']).cuda()
    model.load_state_dict(torch.load(run_dir / 'model.pt', map_location='cuda')['model'])
    model.eval()
    D.FLIP_AVERAGE, D.NMS = True, 5
    ids = json.loads(PLAN.read_text())['datasets'][a.entry]['monitor_train']
    ids = ids[:16] if a.smoke else ids
    ds = make_dataset(a.entry, ids, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4, collate_fn=collate)
    S = D.SIZE
    rng = np.random.default_rng(0)
    groups = {g: dict(vessel=[], centreline=[], score=[]) for g in
              ('tp', 'fp_duplicate', 'fp_gt_centreline', 'fp_off_gt_face', 'fp_off_gt_interior', 'random')}
    uncovered, strong_total, per_patch, offset, t0 = [], [], [], 0, time.time()
    pool = Pool(max(1, int(os.environ.get('SLURM_CPUS_PER_TASK', '8')) - 4))
    with torch.no_grad():
        for images, _, _, _ in loader:
            images = images.cuda()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model.forward_image(images)
                dec = D.decoding_output(model, images, out)
            found = D.peaks(dec, thr, 5)
            prob = out[:, 4].float().sigmoid().cpu().numpy()
            imgs = images[:, 0].float().cpu().numpy()
            vess = pool.map(vesselness_percentile, list(imgs))
            for b in range(len(images)):
                rec = ds.records[offset + b]
                gt = gt_of(str(rec.graph.parent.parent / 'spline' / f'{rec.sample_id}.npz'))
                pos = found[b][0].cpu().numpy()
                score = found[b][1].float().cpu().numpy()
                p_mm = (pos / S) @ gt['M'].T
                mp = match_nodes(p_mm, gt['g'], TOL) if len(p_mm) and len(gt['g']) else {}
                matched_gt = np.zeros(len(gt['g']), bool)
                matched_gt[list(mp.values())] = True
                V, P = vess[b], prob[b]
                counts = dict.fromkeys(groups, 0)
                for q in range(len(pos)):
                    if q in mp:
                        if gt['ins'][mp[q]]:
                            continue  # matched to an inserted loop anchor: don't-care
                        g = 'tp'
                    else:
                        d = np.linalg.norm(gt['g'] - p_mm[q], axis=1) if len(gt['g']) else np.zeros(0)
                        if (d <= TOL).any():
                            g = 'fp_duplicate'
                        elif gt['tree'] is not None and gt['tree'].query(p_mm[q])[0] <= CL_TOL:
                            g = 'fp_gt_centreline'
                        else:
                            face = min(pos[q].min(), (S - 1 - pos[q]).min()) <= FACE
                            g = 'fp_off_gt_face' if face else 'fp_off_gt_interior'
                    groups[g]['vessel'].append(float(at(V, pos[q:q + 1])[0]))
                    groups[g]['centreline'].append(float(at(P, pos[q:q + 1])[0]))
                    groups[g]['score'].append(float(score[q]))
                    counts[g] += 1
                r = rng.integers(0, S, size=(N_RANDOM, 3))
                groups['random']['vessel'] += at(V, r).tolist()
                groups['random']['centreline'] += at(P, r).tolist()
                # voxel distance to the GT centreline, for the coverage measure (computed after tau is known)
                if gt['tree'] is not None:
                    grid = np.argwhere(V >= 90)  # candidate strong voxels; final cut at tau below
                    dmm = gt['tree'].query((grid / S) @ gt['M'].T)[0] if len(grid) else np.zeros(0)
                    uncovered.append(np.stack([V[tuple(grid.T)], dmm], 1) if len(grid) else np.zeros((0, 2)))
                counts['sample_id'] = rec.sample_id
                per_patch.append(counts)
            offset += len(images)
    pool.close()
    return thr, groups, uncovered, per_patch, time.time() - t0


def summarise(entry, thr, groups, uncovered, per_patch, seconds):
    q = lambda x, p: float(np.percentile(x, p)) if len(x) else float('nan')
    tp = np.asarray(groups['tp']['vessel'])
    tau = q(tp, 10)
    res = dict(entry=entry, run=RUN, decoding=DECODING, node_threshold=thr, split='monitor_train', patches=len(per_patch),
               seconds=round(seconds), tau_vessel_percentile=tau, groups={})
    for g, d in groups.items():
        v = np.asarray(d['vessel'])
        res['groups'][g] = dict(n=len(v), vessel_median=q(v, 50), vessel_q25=q(v, 25), on_vessel_share=float((v >= tau).mean()) if len(v) else float('nan'),
                                centreline_prob_median=q(np.asarray(d['centreline']), 50),
                                score_median=q(np.asarray(d['score']), 50) if g != 'random' else None)
    fp = sum(res['groups'][g]['n'] for g in res['groups'] if g.startswith('fp_'))
    off = [g for g in ('fp_off_gt_face', 'fp_off_gt_interior')]
    n_off = sum(res['groups'][g]['n'] for g in off)
    v_off = np.asarray(groups['fp_off_gt_face']['vessel'] + groups['fp_off_gt_interior']['vessel'])
    on_off = float((v_off >= tau).mean()) if len(v_off) else float('nan')
    rand = res['groups']['random']['on_vessel_share']
    allu = np.concatenate(uncovered) if uncovered else np.zeros((0, 2))
    strong = allu[allu[:, 0] >= max(tau, 90)] if len(allu) else allu
    res['summary'] = dict(false_detections=fp, off_gt_share_of_false=n_off / fp if fp else float('nan'),
                          off_gt_on_vessel_share=on_off, random_on_vessel_share=rand,
                          strong_vessel_voxels_beyond_2mm_of_gt=float((strong[:, 1] > TOL).mean()) if len(strong) else float('nan'),
                          strong_cut=max(tau, 90))
    s = res['summary']
    res['decision'] = dict(rule='off-GT >= 30% of false AND >= 50% of them on vessel AND >= 2x random share',
                           pass_=bool(s['off_gt_share_of_false'] >= 0.30 and on_off >= 0.50 and on_off >= 2 * rand))
    res['per_patch'] = per_patch
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('entry')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    res = summarise(a.entry, *collect(a))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"pu_vessel_check_{a.entry}{'-smoke' if a.smoke else ''}.json"
    path.write_text(json.dumps(res, indent=1))
    g = res['groups']
    print(f"RESULT {a.entry} patches {res['patches']} thr {res['node_threshold']} tau {res['tau_vessel_percentile']:.1f} | "
          + ' | '.join(f"{k} n={v['n']} on={v['on_vessel_share']:.2f} cl={v['centreline_prob_median']:.2f}" for k, v in g.items()), flush=True)
    print('SUMMARY ' + json.dumps(dict(entry=a.entry, **res['summary'], **res['decision'])), flush=True)


if __name__ == '__main__':
    main()
