#!/usr/bin/env python3
"""A volume-level edge head for Direction 1 (2 Dec 2026, GPU; user: arms (a) and (b) side by side). The patch model is
frozen; only this head is trained, on the candidate pairs of the whole-volume decoding of training volumes
(scripts/d1_pairs_dump_20261202.py) and their GT labels (scripts/d1_pairs_labels_20261202.py).
Head = the frozen edge head's design (corridor CNN 32 -> 64 -> 64 -> 64 on the 24 x 11 x 11 feature tube, then an MLP
6,983 + 5 -> 256 -> 1); the 5 extra inputs are statistics of the AVERAGED centreline map along the path.
  arm a  random initialisation;
  arm b  initialised from the frozen corridor CNN + edge head, the 5 new inputs with zero weights (so at step 0 it
         reproduces the frozen head exactly: checked).
Training: BCE with positive weight min(#neg / #pos, 20) (as the model's own edge loss), AdamW, cosine schedule, on the
FIT volumes; the epoch is chosen by the lowest BCE on the HOLDOUT training volumes (validation never used). Then the
holdout and validation pairs are scored and written in Direction 1's per-volume format (graphs are built and scored by
scripts/stitch_select_20261202.py, which chooses the edge threshold on the holdout volumes).
usage: d1_head_train_20261202.py --pairs DIR --labels DIR --arm a|b --fit IDS --holdout IDS --out DIR [--epochs N] [--lr X]
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
RUNS = Path(os.environ['SCRATCH']) / 'experiments/gnbm/dense_graph_20261030'


class VolHead(nn.Module):
    def __init__(self, fc=32, extra=71, gap=5):
        super().__init__()
        self.corridor = nn.Sequential(nn.Conv3d(fc, 64, 3, padding=1), nn.GELU(), nn.Conv3d(64, 64, 3, stride=2, padding=1), nn.GELU(),
                                      nn.Conv3d(64, 64, 3, stride=(1, 2, 2), padding=1), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(64 * 12 * 3 * 3 + extra + gap, 256), nn.GELU(), nn.Linear(256, 1))
        self.n_old = 64 * 12 * 3 * 3 + extra

    def forward(self, corridor, extra, gap):
        return self.mlp(torch.cat([self.corridor(corridor).flatten(1), extra, gap], -1)).squeeze(-1)

    def load_frozen(self, state):
        for k in (0, 2, 4):
            self.corridor[k].weight.data.copy_(state[f'corridor.{k}.weight'])
            self.corridor[k].bias.data.copy_(state[f'corridor.{k}.bias'])
        w = state['edge_head.0.weight']
        assert w.shape[1] == self.n_old, (w.shape, self.n_old)
        self.mlp[0].weight.data.zero_()
        self.mlp[0].weight.data[:, :self.n_old] = w
        self.mlp[0].bias.data.copy_(state['edge_head.0.bias'])
        self.mlp[2].weight.data.copy_(state['edge_head.2.weight'])
        self.mlp[2].bias.data.copy_(state['edge_head.2.bias'])


def load(pairs_dir, labels_dir, ids, device, with_labels=True):
    out = {}
    for p in ids:
        f = next(pairs_dir.glob(f'*/{p}.npz'))
        z = np.load(f)
        d = dict(corridor=torch.from_numpy(z['corridor']).to(device), extra=torch.from_numpy(z['extra']).to(device),
                 gap=torch.from_numpy(z['gap']).to(device), frozen=z['frozen_logit'], z=z, split=f.parent.name)
        if with_labels:
            d['label'] = torch.from_numpy(np.load(labels_dir / f'{p}_labels.npz')['label'].astype(np.float32)).to(device)
        out[p] = d
    return out


def ap_score(y, s):
    o = np.argsort(-s)
    y = np.asarray(y)[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))


@torch.no_grad()
def predict(head, d, bs=512):
    head.eval()
    out = []
    for k in range(0, len(d['extra']), bs):
        out.append(head(d['corridor'][k:k + bs].float(), d['extra'][k:k + bs], d['gap'][k:k + bs]))
    return torch.cat(out) if out else torch.zeros(0, device=d['extra'].device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True)
    ap.add_argument('--arm', choices=('a', 'b'), required=True)
    ap.add_argument('--fit', nargs='+', required=True)
    ap.add_argument('--holdout', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--entry', default='PARSE-simp2')
    ap.add_argument('--run', default='traced_unet_wide_long_r1128')
    ap.add_argument('--seed', type=int, default=261202)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = 'cuda'
    a.out.mkdir(parents=True, exist_ok=True)
    fit = load(a.pairs, a.labels, a.fit, device)
    hold = load(a.pairs, a.labels, a.holdout, device)
    val_ids = sorted(f.stem for f in (a.pairs / 'val').glob('*.npz'))
    val = load(a.pairs, a.labels, val_ids, device)
    head = VolHead().to(device)
    state = torch.load(RUNS / a.entry / a.run / 'model.pt', map_location=device)['model']
    if a.arm == 'b':
        head.load_frozen(state)
        d0 = next(iter(hold.values()))
        diff = float((predict(head, d0)[:2000].cpu() - torch.from_numpy(d0['frozen'][:2000])).abs().max())
        print(f'CHECK arm b at step 0 reproduces the frozen logits: max abs diff {diff:.2e}', flush=True)
        if diff > 1e-2:
            raise SystemExit('CHECK FAILED')
    C = torch.cat([d['corridor'] for d in fit.values()])
    E = torch.cat([d['extra'] for d in fit.values()])
    G = torch.cat([d['gap'] for d in fit.values()])
    Y = torch.cat([d['label'] for d in fit.values()])
    pos = float(Y.sum())
    pw = torch.tensor(min((len(Y) - pos) / max(pos, 1.0), 20.0), device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(Y) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    hy = np.concatenate([d['label'].cpu().numpy() for d in hold.values()])
    hf = np.concatenate([d['frozen'] for d in hold.values()])
    vy = np.concatenate([d['label'].cpu().numpy() for d in val.values()])
    vf = np.concatenate([d['frozen'] for d in val.values()])
    log = dict(arm=a.arm, fit=a.fit, holdout=a.holdout, val=val_ids, fit_pairs=int(len(Y)), fit_positive=pos, pos_weight=float(pw),
               holdout_ap_frozen=ap_score(hy, hf), val_ap_frozen=ap_score(vy, vf), epochs=[])
    print(f'arm {a.arm}: {len(Y)} fit pairs ({pos:.0f} positive), pos_weight {float(pw):.2f}; frozen head AP holdout '
          f'{log["holdout_ap_frozen"]:.4f} val {log["val_ap_frozen"]:.4f}', flush=True)
    best = (np.inf, None, -1)
    for ep in range(a.epochs):
        head.train()
        t0 = time.time()
        perm = torch.randperm(len(Y), device=device)
        tot = 0.0
        for k in range(0, len(Y), a.batch):
            ix = perm[k:k + a.batch]
            loss = lossf(head(C[ix].float(), E[ix], G[ix]), Y[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(ix)
        hl = torch.cat([predict(head, d) for d in hold.values()])
        hlab = torch.cat([d['label'] for d in hold.values()])
        hloss = float(lossf(hl, hlab))
        hap = ap_score(hy, hl.cpu().numpy())
        log['epochs'].append(dict(epoch=ep + 1, fit_loss=tot / len(Y), holdout_loss=hloss, holdout_ap=hap))
        print(f'epoch {ep + 1}: fit loss {tot / len(Y):.4f}, holdout loss {hloss:.4f}, holdout AP {hap:.4f}, {time.time() - t0:.0f} s', flush=True)
        if hloss < best[0]:
            best = (hloss, {k: v.detach().clone() for k, v in head.state_dict().items()}, ep + 1)
    head.load_state_dict(best[1])
    torch.save(dict(state=best[1], epoch=best[2], arm=a.arm), a.out / 'head.pt')
    log['chosen_epoch'] = best[2]
    vl = torch.cat([predict(head, d) for d in val.values()]).cpu().numpy()
    log['val_ap'] = ap_score(vy, vl)
    log['holdout_ap'] = ap_score(hy, torch.cat([predict(head, d) for d in hold.values()]).cpu().numpy())
    for split, group in (('train', hold), ('val', val)):  # holdout volumes go to 'train' (threshold choice); fit volumes never
        (a.out / split).mkdir(exist_ok=True)
        for p, d in group.items():
            z = d['z']
            s = torch.sigmoid(predict(head, d)).cpu().numpy()
            r = dict(node_threshold=float(z['node_threshold']), nodes_mm=z['nodes_mm'], node_scores=z['node_scores'], pairs=z['pairs'],
                     scores=s, traced=np.ones(len(s), bool), curves_mm=z['curves_mm'])
            (a.out / split / f'{p}.pkl').write_bytes(pickle.dumps(dict(patient=p, per_threshold={round(float(z['node_threshold']), 4): r},
                                                                       head_arm=a.arm, chosen_epoch=best[2])))
    (a.out / 'train_log.json').write_text(json.dumps(log, indent=1) + '\n')
    print(f'arm {a.arm}: chosen epoch {best[2]}; pair AP holdout {log["holdout_ap"]:.4f} (frozen {log["holdout_ap_frozen"]:.4f}), '
          f'val {log["val_ap"]:.4f} (frozen {log["val_ap_frozen"]:.4f})', flush=True)


if __name__ == '__main__':
    main()
