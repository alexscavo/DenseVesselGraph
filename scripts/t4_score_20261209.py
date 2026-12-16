#!/usr/bin/env python3
"""T4 readout (9 Dec 2026; docs/research/scale_normalisation_20261209.md). The frozen IXI model (traced_unet_wide_long_r1111,
fuse-and-decode at its frozen point 0.30 / 0.80, chosen on IXI training volumes) decoded on TopBrain MRA TRAINING volumes
at three voxel sizes (arms): native (0.30 x 0.30 x 0.6 mm), IXI's own spacing (0.469 x 0.469 x 0.8) and 0.469 isotropic.
Each arm is scored against the same GT graph (world coordinates; stitch_select_20261202.gt_of on that arm's source root,
2 mm cleaning) with the frozen scorer (graph_d1 traced-only + stitch_volume_20261112.score): pooled node / edge F1,
centreline precision / recall; paired differences between arms over volumes (bootstrap 2000, seed 261209).
Descriptive: the question is whether matching the training scale helps a model applied to another dataset of the same
modality (the premise of the vessel-scale normalisation); nothing is selected or tuned here.
usage: t4_score_20261209.py --arm name=DECODE_DIR=SOURCE_ROOT ... --out JSON
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import stitch_select_20261202 as M  # noqa: E402
import stitch_volume_20261112 as S  # noqa: E402

NODE_T, EDGE_T = 0.3, 0.8
KEYS = ('edge_f1', 'edge_precision', 'edge_recall', 'node_f1', 'node_precision', 'node_recall', 'centreline_precision', 'centreline_recall')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', action='append', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    arms = [x.split('=') for x in a.arm]
    per = {}
    for name, dec, src in arms:
        M.CTX['source_root'] = Path(src)
        pids = sorted(p.stem for p in Path(dec).glob('*.pkl'))
        per[name] = {}
        for pid in pids:
            gt = M.gt_of(pid)[0]
            per[name][pid] = S.score(M.graph_d1(dec, pid, NODE_T, EDGE_T, {}, traced_only=True), gt)
        print(name, len(pids), 'volumes', flush=True)
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    pooled = {n: {k: float(S.pooled([per[n][p] for p in common])[k]) for k in KEYS} for n in per}
    rng = np.random.default_rng(261209)
    paired = {}
    names = [n for n, _, _ in arms]
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            row = {}
            for k in ('edge_f1', 'node_f1', 'centreline_recall', 'centreline_precision'):
                d = pooled[x][k] - pooled[y][k]
                boot = []
                for _ in range(2000):
                    ix = rng.integers(len(common), size=len(common))
                    ps = [common[j] for j in ix]
                    boot.append(float(S.pooled([per[x][p] for p in ps])[k]) - float(S.pooled([per[y][p] for p in ps])[k]))
                better = sum(float(S.pooled([per[x][p]])[k]) > float(S.pooled([per[y][p]])[k]) for p in common)
                row[k] = dict(diff=d, ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], better=int(better), n=len(common))
            paired[f'{x}-{y}'] = row
    for n in names:
        print(f'{n:12s} ' + ' '.join(f'{k} {pooled[n][k]:.3f}' for k in KEYS), flush=True)
    for k, v in paired.items():
        print(k, ' | '.join(f'{m} {r["diff"]:+.4f} [{r["ci95"][0]:+.4f}, {r["ci95"][1]:+.4f}] {r["better"]}/{r["n"]}' for m, r in v.items()), flush=True)
    a.out.write_text(json.dumps(dict(definition=__doc__, volumes=common, pooled=pooled, paired=paired), indent=1) + '\n')


if __name__ == '__main__':
    main()
