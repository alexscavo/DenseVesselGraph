#!/usr/bin/env python3
"""Learned edge re-scoring across overlapping patches (option 2, 30 Nov 2026, GPU): train, then re-score rows.

Input: the per-volume instance graphs of scripts/refine_features_20261130.py (training and validation volumes).
Model (small, pure PyTorch): instance features -> 64-d embedding; 3 rounds of message passing over the instance links
(message = MLP([h_neighbour, link features]), mean-aggregated, residual update + LayerNorm); head -> logit of 'this
candidate is a correct GT segment'. Two variants, identical except the input columns:
  pos    base + positional features (where the instance sits in its patch);
  nopos  base features only.
Training: binary cross-entropy on the FIT training volumes, one volume per step, Adam (lr 1e-3, weight decay 1e-4),
EPOCHS epochs, gradient clipping 1; the epoch with the lowest loss on the HOLDOUT training volumes is kept (no
validation volume is used for any choice). Feature scaling from the fit volumes. Then every holdout and validation
volume is re-scored: a copy of its rows with edge_scores replaced by the model's probability (instances below the
feature builder's S_MIN get 0), written as <out>/<variant>/overlap/<patient>-node<t>.pkl with its meta, so the
unchanged stitcher can read it.
usage: refine_gnn_20261130.py --train-features DIR --val-features DIR --fit P.. --holdout P.. --out DIR [--variants pos nopos]
"""
import argparse
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

EPOCHS, HIDDEN, LAYERS, SEED = 60, 64, 3, 261130


def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


class Refiner(nn.Module):
    def __init__(self, n_in, n_edge):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN))
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(HIDDEN + n_edge, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN)) for _ in range(LAYERS)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN)) for _ in range(LAYERS)])
        self.norm = nn.ModuleList([nn.LayerNorm(HIDDEN) for _ in range(LAYERS)])
        self.head = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 1))

    def forward(self, x, src, dst, e):
        h = self.enc(x)
        deg = torch.zeros(len(x), device=x.device).index_add_(0, dst, torch.ones(len(dst), device=x.device)).clamp_min(1)[:, None]
        for msg, upd, norm in zip(self.msg, self.upd, self.norm):
            m = msg(torch.cat([h[src], e], 1))
            agg = torch.zeros_like(h).index_add_(0, dst, m) / deg
            h = norm(h + upd(torch.cat([h, agg], 1)))
        return self.head(h).squeeze(1)


def tensors(d, cols, mean, std, device):
    x = np.concatenate([d['base'], d['pos']], 1)[:, cols] if 'pos' in d else d['base'][:, cols]
    x = (x - mean) / std
    e = d['edges']
    src = np.r_[e[:, 0], e[:, 1]]
    dst = np.r_[e[:, 1], e[:, 0]]
    ef = np.r_[d['efeat'], d['efeat']]
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    return t(x), t(src, torch.long), t(dst, torch.long), t(ef), t(d['label'])


def average_precision(p, y):
    order = np.argsort(-p)
    y = y[order]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


def rescore(d, prob, out_dir, node_t):
    rows = pickle.loads(Path(str(d['rows_path'])).read_bytes())
    new = [dict(r) for r in rows]
    for r in new:
        if r['edge_scores'] is not None:
            r['edge_scores'] = np.zeros_like(np.asarray(r['edge_scores'], float))
    for ri, pi, p in zip(d['row'], d['pair'], prob):
        new[int(ri)]['edge_scores'][int(pi)] = float(p)
    src = Path(str(d['rows_path']))
    patient = src.name.split('-node')[0]
    (out_dir / 'overlap' / 'meta').mkdir(parents=True, exist_ok=True)
    (out_dir / 'overlap' / f'{patient}-node{node_t:g}.pkl').write_bytes(pickle.dumps(new))
    shutil.copy(src.parent / 'meta' / f'{patient}.json', out_dir / 'overlap' / 'meta' / f'{patient}.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-features', type=Path, required=True)
    ap.add_argument('--val-features', type=Path, required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--holdout', nargs='+', required=True)
    ap.add_argument('--variants', nargs='+', default=['pos', 'nopos'], choices=('pos', 'nopos'))
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    assert not set(a.fit) & set(a.holdout), 'fit and holdout volumes overlap'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    info = json.loads((a.train_features / 'features.json').read_text())
    node_t = info['thresholds']['node']
    n_base, n_pos = len(info['base']), len(info['pos'])
    fit = {p: load(a.train_features / f'{p}.npz') for p in a.fit}
    hold = {p: load(a.train_features / f'{p}.npz') for p in a.holdout}
    val = {p.stem: load(p) for p in sorted(a.val_features.glob('*.npz'))}
    print(f'device {device}; fit {list(fit)} ({sum(len(d["label"]) for d in fit.values())} instances, '
          f'{np.mean(np.concatenate([d["label"] for d in fit.values()])):.3f} positive); holdout {list(hold)}; val {list(val)}', flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for variant in a.variants:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        cols = list(range(n_base + (n_pos if variant == 'pos' else 0)))
        allx = np.concatenate([np.concatenate([d['base'], d['pos']], 1)[:, cols] for d in fit.values()])
        mean, std = allx.mean(0), allx.std(0) + 1e-6
        T = lambda dd: {p: tensors(d, cols, mean, std, device) for p, d in dd.items()}  # noqa: E731
        tf, th, tv = T(fit), T(hold), T(val)
        model = Refiner(len(cols), 3).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        best, best_state, log = np.inf, None, []
        t0 = time.time()
        for ep in range(a.epochs):
            model.train()
            tr = []
            for p in np.random.permutation(list(tf)):
                x, s, dd, e, y = tf[p]
                loss = lossf(model(x, s, dd, e), y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tr.append(float(loss))
            model.eval()
            with torch.no_grad():
                hl = float(np.mean([float(lossf(model(*v[:4]), v[4])) for v in th.values()]))
            log.append(dict(epoch=ep, train_loss=float(np.mean(tr)), holdout_loss=hl))
            if hl < best:
                best, best_state = hl, {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep % 5 == 0 or ep == a.epochs - 1:
                print(f'{variant} epoch {ep}: train {np.mean(tr):.4f} holdout {hl:.4f} (best {best:.4f}) {time.time() - t0:.0f} s', flush=True)
        model.load_state_dict(best_state)
        model.eval()
        vdir = a.out / variant
        vdir.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best_state, cols=cols, mean=mean, std=std, variant=variant), vdir / 'model.pt')
        aps = {}
        with torch.no_grad():
            for name, group, raw in (('holdout', th, hold), ('val', tv, val)):
                ap_m, ap_r = [], []
                for p, v in group.items():
                    prob = torch.sigmoid(model(*v[:4])).cpu().numpy()
                    y = raw[p]['label'].astype(float)
                    ap_m.append(average_precision(prob, y))
                    ap_r.append(average_precision(raw[p]['score'].astype(float), y))
                    rescore(raw[p], prob, vdir, node_t)
                aps[name] = dict(model_ap=float(np.mean(ap_m)), raw_score_ap=float(np.mean(ap_r)))
        print(f'{variant}: best holdout loss {best:.4f}; instance AP (mean over volumes) {json.dumps(aps)}', flush=True)
        summary[variant] = dict(columns=[*info['base'], *info['pos']][:len(cols)], best_holdout_loss=best, ap=aps, log=log)
    (a.out / 'training.json').write_text(json.dumps(dict(definition=__doc__, fit=a.fit, holdout=a.holdout, val=list(val), epochs=a.epochs,
                                                          hidden=HIDDEN, layers=LAYERS, seed=SEED, variants=summary), indent=1) + '\n')


if __name__ == '__main__':
    main()
