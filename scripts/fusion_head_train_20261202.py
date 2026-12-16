#!/usr/bin/env python3
"""Learned patch-graph fusion head, step 3: train the three decision heads (2 Dec 2026, GPU; patch model frozen).

Inputs: the per-volume decisions of fusion_head_extract_20261202.py. Fit volumes: the 66 training volumes outside the
fixed holdout (HOLD, the same 6 as every threshold choice so far); epoch chosen on the holdout loss; validation volumes
only predicted (AP reported as a diagnostic, never used to choose anything).
Heads (small MLPs, 2 x 128 hidden units, GELU, dropout 0.1; inputs sign(x) log(1 + |x|), then standardised with fit
statistics and clipped to +-6):
  edge  2 logits: keep under the geometric rule, keep under the strict rule (BCE each);
  pair  3-class same / connected / neither (cross-entropy) + 1 logit connected under the strict rule (BCE);
  on    1 logit: the node is the same point as the curve sample (BCE).
Reference: AP of the frozen model's own P(edge) for keep / drop (what the patch graphs already know).
v2 (3 Dec 2026, --feat DIR of fusion_head_feat_20261203.py): the edge head also reads the frozen patch model's own
features (34 channels: 32 features, heat, centreline probability) at its two end nodes (centre + 3^3 mean; the end
with the lower node score first) and along its curve (mean, max): 31 + 2 x 68 + 68 = 235 inputs; --edge-width sets
its hidden width. Order checked against edge_x (edge score, min / max end-node score) per volume.
Output <out>/heads.pt, <out>/train_log.json, and per holdout / validation volume <out>/pred/<split>/<patient>.npz
(edge_p (E, 2), pair_p (P, 4) = p(neither), p(same), p(connected), p(connected, strict), on_p (O)).
usage: fusion_head_train_20261202.py --data DIR --out DIR [--epochs 40] [--hold ...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HOLD = '000080 000082 000090 000091 000092 000096'.split()


def ap_score(y, s):
    y = np.asarray(y, float)
    if y.sum() == 0:
        return float('nan')
    o = np.argsort(-np.asarray(s, float), kind='stable')
    tp = np.cumsum(y[o])
    return float((tp / np.arange(1, len(y) + 1))[y[o] > 0].sum() / y.sum())


class MLP(nn.Module):
    def __init__(self, d_in, d_out, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, width), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(width, d_out))

    def forward(self, x):
        return self.net(x)


def squash(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load(data, split, ids, feat=None, names=None):
    out = {}
    for p in ids:
        with np.load(data / split / f'{p}.npz') as z:
            out[p] = {k: z[k] for k in z.files}
        if feat is not None:
            out[p]['edge_x'] = with_features(out[p]['edge_x'], feat / split / f'{p}.npz', names, p)
    return out


def with_features(ex, path, names, p):
    """edge_x + [weaker end node, stronger end node, curve] frozen-model features, after checking the order."""
    with np.load(path) as z:
        nf, ns, ab, es, ef = z['node_feat'].astype(np.float32), z['node_score'], z['edge_ab'], z['edge_score'], z['edge_feat'].astype(np.float32)
    assert len(es) == len(ex), (p, len(es), len(ex))
    sa, sb = ns[ab[:, 0]], ns[ab[:, 1]]
    diff = max(float(np.abs(es - ex[:, names.index('p_edge')]).max(initial=0)),
               float(np.abs(np.minimum(sa, sb) - ex[:, names.index('min_score')]).max(initial=0)),
               float(np.abs(np.maximum(sa, sb) - ex[:, names.index('max_score')]).max(initial=0)))
    assert diff < 1e-5, (p, diff)
    weak = np.where(sa <= sb, ab[:, 0], ab[:, 1])
    strong = np.where(sa <= sb, ab[:, 1], ab[:, 0])
    return np.concatenate([ex, nf[weak], nf[strong], ef], 1).astype(np.float32)


def targets(kind, d):
    if kind == 'edge':
        return np.stack([d['edge_y_geom'], d['edge_y_strict']], 1).astype(np.float32)
    if kind == 'pair':
        return np.stack([d['pair_y'], d['pair_y_strict']], 1).astype(np.int64)
    return d['on_y'][:, None].astype(np.float32)


def loss_fn(kind, logit, y, pw):
    if kind == 'pair':
        return nn.functional.cross_entropy(logit[:, :3], y[:, 0], weight=pw['ce']) + \
            nn.functional.binary_cross_entropy_with_logits(logit[:, 3], y[:, 1].float(), pos_weight=pw['bce'])
    return nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=pw['bce'])


def probs(kind, logit):
    if kind == 'pair':
        return torch.cat([logit[:, :3].softmax(1), logit[:, 3:].sigmoid()], 1)
    return logit.sigmoid()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--hold', nargs='+', default=HOLD)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=8192)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=261202)
    ap.add_argument('--feat', type=Path, help='v2: frozen-model features (fusion_head_feat_20261203.py) for the edge head')
    ap.add_argument('--edge-width', type=int, default=128)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_ids = sorted(f.stem for f in (a.data / 'train').glob('*.npz'))
    val_ids = sorted(f.stem for f in (a.data / 'val').glob('*.npz'))
    assert set(a.hold) <= set(train_ids), sorted(set(a.hold) - set(train_ids))
    fit_ids = [p for p in train_ids if p not in a.hold]
    names = json.loads((a.data / 'features.json').read_text())
    ename = list(names['edge'])
    fit, hold, val = (load(a.data, s, ids, a.feat, ename) for s, ids in (('train', fit_ids), ('train', a.hold), ('val', val_ids)))
    if a.feat is not None:
        fn = json.loads((a.feat / 'features.json').read_text())
        names['edge'] = ename + [f'weak_{n}' for n in fn['node']] + [f'strong_{n}' for n in fn['node']] + fn['edge']
    print(f'{len(fit)} fit, {len(hold)} holdout, {len(val)} validation volumes on {dev}', flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    log = dict(fit=fit_ids, holdout=a.hold, val=val_ids, feat=str(a.feat) if a.feat else None, edge_width=a.edge_width, heads={})
    heads, stats = {}, {}
    for kind, n_out in (('edge', 2), ('pair', 4), ('on', 1)):
        X = np.concatenate([d[f'{kind}_x'] for d in fit.values()])
        Y = np.concatenate([targets(kind, d) for d in fit.values()])
        Xs = squash(X)
        mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
        stats[kind] = (mu, sd)

        def prep(x, mu=mu, sd=sd):
            return torch.from_numpy(np.clip((squash(x) - mu) / sd, -6, 6).astype(np.float32)).to(dev)
        Xt, Yt = prep(X), torch.from_numpy(Y).to(dev)
        if kind == 'pair':
            cnt = np.bincount(Y[:, 0], minlength=3).astype(float)
            pw = dict(ce=torch.tensor(np.sqrt(cnt.sum() / np.maximum(cnt, 1)) / np.sqrt(cnt.sum() / np.maximum(cnt, 1)).mean(), dtype=torch.float32, device=dev),
                      bce=torch.tensor(min((len(Y) - Y[:, 1].sum()) / max(Y[:, 1].sum(), 1), 20.0), dtype=torch.float32, device=dev))
        else:
            pos = Y.sum(0)
            pw = dict(bce=torch.tensor(np.minimum((len(Y) - pos) / np.maximum(pos, 1), 20.0), dtype=torch.float32, device=dev))
        hx = {p: prep(d[f'{kind}_x']) for p, d in hold.items()}
        hy = {p: torch.from_numpy(targets(kind, d)).to(dev) for p, d in hold.items()}
        assert X.shape[1] == len(names[kind]), (kind, X.shape, len(names[kind]))
        net = MLP(X.shape[1], n_out, a.edge_width if kind == 'edge' else 128).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        steps = a.epochs * ((len(Yt) + a.batch - 1) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
        entry = dict(fit_rows=int(len(Y)), features=names[kind], positives=Y.sum(0).tolist() if kind != 'pair' else np.bincount(Y[:, 0], minlength=3).tolist(),
                     epochs=[])
        print(f'== {kind}: {len(Y)} fit rows, {X.shape[1]} inputs, {sum(p.numel() for p in net.parameters())} parameters, positives {entry["positives"]}', flush=True)
        best = (np.inf, None, 0)
        for ep in range(a.epochs):
            net.train()
            t0 = time.time()
            perm = torch.randperm(len(Yt), device=dev)
            tot = 0.0
            for k in range(0, len(Yt), a.batch):
                ix = perm[k:k + a.batch]
                loss = loss_fn(kind, net(Xt[ix]), Yt[ix], pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss) * len(ix)
            net.eval()
            with torch.no_grad():
                hl = sum(float(loss_fn(kind, net(hx[p]), hy[p], pw)) * len(hy[p]) for p in hold) / sum(len(hy[p]) for p in hold)
            entry['epochs'].append(dict(epoch=ep + 1, fit_loss=tot / len(Yt), holdout_loss=hl))
            print(f'{kind} epoch {ep + 1}: fit loss {tot / len(Yt):.4f}, holdout loss {hl:.4f}, {time.time() - t0:.1f} s', flush=True)
            if hl < best[0]:
                best = (hl, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep + 1)
        net.load_state_dict(best[1])
        net.eval()
        entry['chosen_epoch'] = best[2]
        heads[kind] = net
        # diagnostics: AP per target on holdout and validation (+ the frozen P(edge) for keep / drop)
        for split, group in (('holdout', hold), ('val', val)):
            with torch.no_grad():
                pr = np.concatenate([probs(kind, net(prep(d[f'{kind}_x']))).cpu().numpy() for d in group.values()])
            ty = np.concatenate([targets(kind, d) for d in group.values()])
            if kind == 'edge':
                fz = np.concatenate([d['edge_x'][:, 0] for d in group.values()])
                entry[f'{split}_ap'] = dict(keep_geom=ap_score(ty[:, 0], pr[:, 0]), keep_strict=ap_score(ty[:, 1], pr[:, 1]),
                                            frozen_keep_geom=ap_score(ty[:, 0], fz), frozen_keep_strict=ap_score(ty[:, 1], fz))
            elif kind == 'pair':
                entry[f'{split}_ap'] = dict(same=ap_score(ty[:, 0] == 1, pr[:, 1]), connected=ap_score(ty[:, 0] == 2, pr[:, 2]),
                                            connected_strict=ap_score(ty[:, 1], pr[:, 3]))
            else:
                entry[f'{split}_ap'] = dict(same=ap_score(ty[:, 0], pr[:, 0]))
        print(f'{kind}: chosen epoch {best[2]}; AP holdout {json.dumps(entry["holdout_ap"])}; validation {json.dumps(entry["val_ap"])}', flush=True)
        log['heads'][kind] = entry
    torch.save(dict(state={k: v.state_dict() for k, v in heads.items()}, stats=stats, names=names), a.out / 'heads.pt')
    for split, group, sub in (('train', hold, 'train'), ('val', val, 'val')):  # holdout volumes only from the training split
        (a.out / 'pred' / sub).mkdir(parents=True, exist_ok=True)
        for p, d in group.items():
            res = {}
            for kind, net in heads.items():
                mu, sd = stats[kind]
                x = torch.from_numpy(np.clip((squash(d[f'{kind}_x']) - mu) / sd, -6, 6).astype(np.float32)).to(dev)
                with torch.no_grad():
                    res[f'{kind}_p'] = probs(kind, net(x)).cpu().numpy().astype(np.float32)
            np.savez_compressed(a.out / 'pred' / sub / f'{p}.npz', **res)
    (a.out / 'train_log.json').write_text(json.dumps(log, indent=1) + '\n')
    print(f'done {time.strftime("%Y-%m-%dT%H:%M:%S")}', flush=True)


if __name__ == '__main__':
    main()
