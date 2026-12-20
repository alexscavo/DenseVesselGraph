#!/usr/bin/env python3
"""WS3 two-stage dense vessel-graph model (30 Oct 2026).

Stage 1 (nodes): 3D U-Net -> CenterNet node heatmap + sub-voxel offsets + centerline
aux + 32 feature channels (--feature-channels). Nodes = heatmap local maxima (3^3 NMS; --nms) above a threshold.
Stage 2 (edges): candidate pairs = each node's 16 nearest nodes (mm). For each pair the
features in a corridor around the chord feed a shared 3D CNN with two heads: an edge
logit and the M interior points of a cubic B-spline (or polyline / chord arm).

There is no Hungarian assignment. Edge labels come from the same physical matching
used by evaluation: candidate pairs are built on *predicted* peaks, a peak inherits the
GT node it is matched to within 2 mm, and a pair is positive iff its matched GT nodes
share a GT edge. GT-node pairs (with 0.5 mm jitter) are used alone during warm-up and
alongside predicted-peak pairs afterwards. The candidate rule (16 nearest retained nodes)
is the same at training and inference; at inference it is applied to the nodes retained
at the selected node threshold. Thresholds (node, edge) are selected on the training
monitor only: node threshold by node F1, then edge threshold by edge F1.
Evaluation reuses match_nodes / edge_accounting / evaluate_common_vessels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from models.spline import cubic_basis  # noqa: E402
from node_heatmap_probe_20261030 import PLAN, SIGMA, collate, make_dataset, targets, focal, node_types  # noqa: E402
from oracle_geometry_20261030 import frame, polyline, chamfer, to_mm  # noqa: E402

SIZE = 64
# Node decoding window (13 Nov 2026): peaks() keeps local maxima of the heatmap in an NMS x NMS x NMS window. 3 = every
# run before 13 Nov 2026. A run sets it from --nms (training) or from its record (re-evaluation, stage-2 warm start), so
# helper scripts that call peaks() without an argument decode with the module value.
NMS_DEFAULT = 3
NMS = NMS_DEFAULT
# Test-time flip averaging of the node heat (13 Nov 2026, --flip-average; evaluation only, default off = every earlier
# run). Set by a run from its flag; read by decoding_output(), which both predict() functions (stage 1 here, stage 2 in
# dense_graph_traced_20261030) use for node decoding. Training decodes its predicted candidates single-pass.
FLIP_AVERAGE = False
L, S = 24, 11
NEIGHBOURS = 16
MAX_NEGATIVES = 256
MAX_PEAKS = 200  # IXI has up to 153 GT nodes per patch
NODE_THRESHOLDS = [round(t, 2) for t in np.arange(0.1, 0.71, 0.05)]
EDGE_THRESHOLDS = [round(t, 2) for t in np.arange(0.1, 0.91, 0.05)]


# Size-matched backbone controls (6 Nov 2026): U-Net widened to the DSC3 backbone size (15.57M vs 15.89M) and DSC3
# narrowed to the U-Net backbone size (5.78M vs 5.75M); channel counts of dsc3_slim are multiples of 4 (GroupNorm).
WIDTHS = {'unet_wide': (56, 56, 104, 208, 424, 56), 'dsc3_slim': (20, 20, 40, 76, 152, 20)}
BACKBONES = ['unet', 'unet_wide', 'ukan', 'ukan_mlp', 'ukan_add', 'dsc3', 'dsc3_slim', 'dsc9']
# Decision (user, 12 Nov 2026): U-Net wide is the backbone of new training runs (docs/research/dense_traced_model, 4.15).
# A run that is re-evaluated, or a stage 2 warm-started from a checkpoint, takes the backbone recorded for that run or
# checkpoint, so runs made before this date (U-Net unless stated) need no extra flag.
BACKBONE_DEFAULT = 'unet_wide'


def resolve_backbone(a, out_dir, device='cpu'):
    """--backbone if given; else the backbone recorded for the run being re-evaluated or for the --init-from
    checkpoint ('unet' when none is recorded: every run before the option existed); else BACKBONE_DEFAULT."""
    if a.backbone is not None:
        return a.backbone
    if getattr(a, 'evaluate_only', False):
        for name in ('final.json', 'final-v2.json'):
            if (out_dir / name).exists():
                return json.loads((out_dir / name).read_text()).get('backbone', 'unet')
        return torch.load(out_dir / 'model.pt', map_location=device).get('args', {}).get('backbone', 'unet')
    if getattr(a, 'init_from', None):
        return torch.load(a.init_from, map_location=device).get('args', {}).get('backbone', 'unet')
    return BACKBONE_DEFAULT


def recorded_heat(a, out_dir, device='cpu'):
    """Heatmap target width and decoding window recorded for the run being re-evaluated (--evaluate-only: its
    final.json, else its model.pt args) or for the --init-from checkpoint (the final.json next to it, else the
    checkpoint args); SIGMA / NMS (1.5, 3) where nothing is recorded (every run before 13 Nov 2026) or for a new run."""
    record = None
    if getattr(a, 'evaluate_only', False):
        for name in ('final.json', 'final-v2.json'):
            if (out_dir / name).exists():
                record = json.loads((out_dir / name).read_text())
                break
        else:
            record = torch.load(out_dir / 'model.pt', map_location=device).get('args', {})
    elif getattr(a, 'init_from', None):
        source = Path(a.init_from)
        if (source.parent / 'final.json').exists():
            record = json.loads((source.parent / 'final.json').read_text())
        else:
            record = torch.load(source, map_location=device).get('args', {})
    record = record or {}
    return dict(sigma=float(record.get('sigma', SIGMA)), nms=int(record.get('nms', NMS_DEFAULT)))


def resolve_heat(a, out_dir, device='cpu'):
    """--sigma / --nms if given, else recorded_heat(). Sets the module decoding window NMS and returns the record (the
    values the run / checkpoint was trained with), which names the output of evaluations at another window."""
    record = recorded_heat(a, out_dir, device)
    for key in ('sigma', 'nms'):
        if getattr(a, key) is None:
            setattr(a, key, record[key])
        elif (getattr(a, 'evaluate_only', False) or getattr(a, 'init_from', None)) and getattr(a, key) != record[key]:
            print(f'NOTE --{key} {getattr(a, key)} differs from the value recorded for the run / checkpoint ({record[key]})', flush=True)
    a.sigma, a.nms = float(a.sigma), int(a.nms)
    assert a.nms >= 1 and a.nms % 2 == 1, '--nms must be an odd positive integer'
    global NMS
    NMS = a.nms
    return record


def eval_name(base, nms, trained_nms, flip_average=False, flip_average_edges=False):
    """Output name of an evaluation: `base` at the window the run was trained with, else base-nms<K>.json; with
    flip-averaged decoding (--flip-average) '-flipavg' is appended (base[-nms<K>]-flipavg.json); with flip-averaged
    stage-2 edge scores (--flip-average-edges, 16 Nov 2026) '-edges' follows (base[-nms<K>]-flipavg-edges.json, or
    base[-nms<K>]-edgeflipavg.json without --flip-average)."""
    name = base if nms == trained_nms else base.replace('.json', f'-nms{nms}.json')
    name = name.replace('.json', '-flipavg.json') if flip_average else name
    if flip_average_edges:
        name = name.replace('.json', '-edges.json' if flip_average else '-edgeflipavg.json')
    return name


# Positive-unlabelled node loss (26 Nov 2026, docs/research/node_literature_20261126.md idea 1; off by default = every
# earlier run). Unannotated vessel should not be trained as node background. A FROZEN teacher (the U-Net of a fixed
# checkpoint, --pu-teacher) gives its centreline probability p on the same augmented batch; the negative term of the node
# focal loss is multiplied by 1 - c * maxpool3(p), but only farther than r mm from every GT centreline voxel, so annotated
# vessels (incl. mid-vessel false peaks) stay fully supervised and positives are never touched. Soft weight, no vessel
# decision; a gap in p simply leaves the current loss. The teacher is never updated (no feedback loop).
PU = None


def load_pu_teacher(path, c, radius_mm, device):
    """Frozen BasicUNet of a plain U-Net checkpoint (stage 1 or 2); sets the module PU config."""
    global PU
    from monai.networks.nets import BasicUNet
    ck = torch.load(path, map_location=device)
    args = ck.get('args', {})
    backbone = args.get('backbone', 'unet')
    assert backbone in ('unet', 'unet_wide'), f'PU teacher must be a plain U-Net, got {backbone}'
    fc = int(args.get('feature_channels', 32))
    net = BasicUNet(spatial_dims=3, in_channels=1, out_channels=5 + fc, features=WIDTHS.get(backbone, (32, 32, 64, 128, 256, 32)))
    net.load_state_dict({k[len('unet.'):]: v for k, v in ck['model'].items() if k.startswith('unet.')})
    net.to(device).eval().requires_grad_(False)
    PU = dict(teacher=net, c=float(c), radius_mm=float(radius_mm), path=str(path))
    return PU


def pu_negative_weight(images, line_t, geometry):
    """(B,1,S,S,S) factor on the node focal loss's negative term, or None when PU is off."""
    if PU is None:
        return None
    with torch.no_grad():
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=images.is_cuda):
            p = PU['teacher'](images)[:, 4:5].float().sigmoid()
        p = F.max_pool3d(p, 3, 1, 1)
        far = torch.ones_like(p, dtype=torch.bool)
        for b in range(len(images)):
            vox_mm = float((geometry[b]['metric'] / SIZE).norm(dim=0).min())
            r = int(np.ceil(PU['radius_mm'] / vox_mm))
            near = F.max_pool3d(line_t[b:b + 1].float(), 2 * r + 1, 1, r) > 0
            far[b] = ~near[0]
        w = 1 - PU['c'] * p * far.float()
        if not PU.get('logged'):
            PU['logged'] = True
            print('PU first batch: share of voxels with negative weight < 0.5: %.4f | mean weight %.4f | share far from GT '
                  'centreline %.3f | teacher %s' % (float((w < 0.5).float().mean()), float(w.mean()), float(far.float().mean()),
                                                     PU['path']), flush=True)
        return w


def add_pu_arguments(p):
    p.add_argument('--pu-teacher', type=Path, default=None,
                   help='Positive-unlabelled node loss (26 Nov 2026): frozen checkpoint whose centreline map down-weights '
                        'node negatives off the GT centreline (pu_negative_weight). Default off = every earlier run')
    p.add_argument('--pu-c', type=float, default=1.0, help='PU strength c: negative weight 1 - c * p_teacher')
    p.add_argument('--pu-radius-mm', type=float, default=2.0, help='PU applies only farther than this from the GT centreline')


# Node ideas 2 and 3 of docs/research/node_literature_20261126.md (27 Nov 2026). Both off by default = every earlier run.
# Idea 2, VOTE: a vote head on the shared U-Net features (channels 5..5+F) predicts, at every centreline voxel, the offsets
#   (voxels) to the two end nodes of its GT edge; trained with an order-free L1 (min over the two assignments) at the
#   rasterised GT centreline voxels that belong to exactly one edge. Voxels with centreline probability >= VOTE_TAU cast
#   both votes, weighted by that probability, splatted trilinearly into a vote density; a learned 2-layer conv of
#   log(1 + density) is ADDED to the node heat logit (last layer zero-initialised, so a warm start is unchanged at step 0).
#   Votes and centreline probability enter the density detached: the vote head learns only from its L1 term, the fusion
#   only from the node focal loss. Every consumer of forward_image (peaks, flip average, stage 2) sees the fused heat.
# Idea 3, TERMINAL_BAG_MM > 0: each GT terminal (degree 1, farther than 1.5 voxels from every patch face) is a bag of
#   positions along its vessel within TERMINAL_BAG_MM: back along its edge's guide (arc length) and forward along the end
#   tangent. Its single positive voxel is replaced by a multiple-instance positive on the bag maximum,
#   -(1 - p_max)^2 log p_max, and bag voxels carry no negative penalty. Matching tolerance at evaluation is 2 mm, so a
#   2 mm bag never rewards a position the evaluation would reject along the vessel. Training only.
VOTE = False
VOTE_SCALE = 8.0  # vote head output x VOTE_SCALE = offset in voxels
VOTE_TAU = 0.5
TERMINAL_BAG_MM = 0.0
# Window exits (3 Dec 2026; docs/research/parse_dvg_20261128.md: at patch level 69% of the degree-1 GT nodes the model
# learns are vessels leaving the window and real vessel ends have recall 0.04). EXIT_NODES = 'ignore': every GT node of
# degree 1 within 1.5 voxels of a patch face (a window exit; the rule of terminal_bags) loses its heat positive, and the
# voxels within EXIT_RADIUS voxels of it (and farther than EXIT_RADIUS from every other GT node) carry no node loss at
# all: the model is neither asked to put a node where a vessel leaves the window nor punished for it (it cannot see
# whether the vessel continues). 'keep' (default) = every earlier run.
EXIT_NODES = 'keep'
EXIT_RADIUS = 4.5  # voxels = 3 sigma of the heat target (sigma 1.5)
NODE_TERMS = {}  # last step's extra loss terms, for the training log
# Graph-partitioned long-range offsets (3 Dec 2026; docs/research/parse_dvg_20261128.md "Vessel ends"; user: "learn to
# move a bit or more based on the real distance of the peak from the GT node"). OFFSET_MODE = 'graph': every voxel of the
# GT centreline target region (each GT guide sample's rounded voxel and its 3x3x3 neighbours, the centreline loss's mask)
# gets offset target = (the nearer end node of its nearest guide sample, by arc length along that sample's own GT edge,
# i.e. the edge split at its midpoint) - voxel. No distance constant: the reach is half the local edge length. Added to
# each stage's own offset term (stage 1: GT voxel; stage 2: --offset-radius ball):
#   peaks  L1 at the model's own heat peaks (detached heat, module NMS, >= the training peak threshold) that lie in the
#          region: the offset is trained where decoding reads it, toward the node the peak belongs to;
#   dense  OFFSET_DENSE_WEIGHT x L1 over the whole region (a smooth field wherever a peak may fall, e.g. after averaging).
# Decoding is unchanged (node = peak + offset); stage 2 sets its MODE['bridge'] so a moved node stays connected to its
# vessel when traced. 'ball' (default) = every earlier run.
OFFSET_MODE = 'ball'
OFFSET_DENSE_WEIGHT = 0.25
# OFFSET_HEAD (3 Dec 2026 evening, --offset-head; needs OFFSET_MODE 'graph'): the graph offsets through the U-Net's shared
# last 1x1 layer did not learn (moves ~0.02 voxel for 3-6 voxel targets on PARSE). A dedicated head reads the 32 output
# features + the detached heat and centreline probability through three 3x3x3 convolutions (dilation 1, 2, 4: ~7 voxels
# of context each side) and ADDS OFFSET_SCALE x its output to offset channels 1:4 (last layer zero-initialised, so a
# warm start is unchanged at step 0). Every consumer of forward_image (peaks, fusion, stage 2) sees the summed offsets.
OFFSET_HEAD = False
OFFSET_SCALE = 8.0
# T2 context stream (10 Dec 2026, --context-stream; docs/research/scale_normalisation_20261209.md, "How the two streams
# work together (v1)" and the "T2 + thick-vessel follow-up" pilot). Opt-in module flag, set by configure_node_ideas before
# the model is built (from the args, the --init-from checkpoint or the re-evaluated run); False = every earlier run, whose
# model, forward pass and losses are unchanged. With it, the input carries a second channel: a 64^3 context crop at
# CONTEXT_FACTOR x the fine spacing centred on the fine window (the fine window = its central 16^3; built by
# scripts/context_stream_20261210.context_crop, block-averaged). A lighter BasicUNet (half the widths) runs on it; the
# central part of its last decoder features is upsampled x4 (trilinear) onto the fine grid and concatenated with the fine
# U-Net's last decoder features before a widened final 1x1 conv, which produces the same outputs as before (heat,
# offsets, centreline, F). Its own final conv gives an auxiliary centreline logit at context resolution, trained with BCE
# (pos_weight 5, as the fine centreline) against geometry['context_line'] with weight CONTEXT_WEIGHT (deep supervision).
CONTEXT_STREAM = False
CONTEXT_FACTOR = 4
CONTEXT_WEIGHT = 0.5


# 15 Dec 2026 (docs/research/end_fixes_20261215.md; user: "we can try both in parallel"), two opt-in objective changes;
# the defaults (NODE_CLASSES False, CENTRELINE_LOSS 'bce') are every earlier run, bit for bit.
#   A --node-classes: the node heat becomes three class channels (junction = degree >= 3, end = free degree-1 node,
#     other = patch exits / degree-2 / inserted anchors), each GT node a positive of exactly one channel; one
#     multi-class CenterNet focal (positives of all channels / their total count, as the single-channel loss). Channel 0
#     of the output is no longer trained: it is derived, logit(max_c sigmoid(z_c) * class_scale_c), so peaks, decoding,
#     the volume decoder and stage 2 read one heat as before; class_scale = CLASS_T_REF / t_c sets a per-class operating
#     point t_c chosen on the training monitor (calibrate_node_classes), the global threshold then scales all of them.
#   B --centreline-loss tversky_ds: the centreline objective becomes BCE (pos_weight 5, as before) + Tversky (FN 0.75,
#     FP 0.25, batch sums) at full, 1/2, 1/4, 1/8 resolution (side heads on the decoder levels; targets max-pooled;
#     weights 1, 1/2, 1/4, 1/8 normalised to sum 1, as nnU-Net deep supervision). Side heads are used only by the loss.
# Loss scale (both): each new objective replaces the baseline objective of the same output and is rescaled online so
# that its gradient norm on the shared U-Net trunk equals that of the baseline objective on the same batch (NormMatch):
# the change is in the direction of the supervision, not in its weight relative to the other tasks.
NODE_CLASSES = False
NODE_CLASS_NAMES = ('junction', 'end', 'other')
CLASS_T_REF = 0.3
CLASS_GRID = tuple(round(t, 2) for t in np.arange(0.05, 0.71, 0.05))
CENTRELINE_LOSS = 'bce'
# Tuning flags (16 Dec 2026, docs/research/hyperparameters_inventory_20261210.md sections 6-7). Defaults = every earlier
# run, bit for bit. NODE_WEIGHT (--node-weight) multiplies the node loss in both stages; CENTRELINE_POS_WEIGHT
# (--centreline-pos-weight) is the BCE pos_weight of the centreline channel (both stages, every deep-supervision level);
# WEIGHT_DECAY (--weight-decay) is the AdamW decay of both stages; --save-every N (opt-in) also keeps
# checkpoints/model-<step>.pt every N updates (save_checkpoint). Set by configure_node_ideas; recorded in model.pt args.
NODE_WEIGHT, CENTRELINE_POS_WEIGHT, WEIGHT_DECAY = 1.0, 5.0, 1e-4
# CLAMP_JITTER (--clamp-jitter, 18 Dec 2026, audit #14; docs/research/audit_fixes_20261216.md): the 0.5 mm-jittered GT
# candidates are clamped to the patch [-0.5, SIZE - 0.5] (detected nodes always lie inside it). 22-33% of jittered GT
# nodes fell outside (exit nodes sit within 1 voxel of a face). Stage 1: GT warm-up; stage 2: the GT source of every
# update. False = every earlier run. Set by configure_node_ideas; recorded in model.pt args.
CLAMP_JITTER = False
DS_WEIGHTS = (1.0, 0.5, 0.25, 0.125)
TVERSKY_FN, TVERSKY_FP = 0.75, 0.25
NORM_MATCH_EVERY = 25
NORM_MATCH_EMA = 0.9
NORM_MATCH_CLAMP = (0.05, 20.0)
TARGET_SIGMA = None  # the run's --sigma (set by configure_node_ideas), for the class heat targets


def unet_decoder(unet, x):
    """MONAI BasicUNet decoder levels (u4 1/8, u3 1/4, u2 1/2, u1 full resolution); final_conv(u1) == unet(x)."""
    x0 = unet.conv_0(x)
    x1 = unet.down_1(x0)
    x2 = unet.down_2(x1)
    x3 = unet.down_3(x2)
    x4 = unet.down_4(x3)
    u4 = unet.upcat_4(x4, x3)
    u3 = unet.upcat_3(u4, x2)
    u2 = unet.upcat_2(u3, x1)
    return u4, u3, u2, unet.upcat_1(u2, x0)


def trunk_parameters(model):
    """The shared U-Net trunk: every BasicUNet parameter except the output convolution."""
    return [q for n, q in model.unet.named_parameters() if not n.startswith('final_conv') and q.requires_grad]


def grad_norm(loss, params):
    g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))


class NormMatch:
    """Online scale of a new objective: lambda = EMA of ||grad_trunk L_ref|| / ||grad_trunk L_new||, measured on the
    first call and every NORM_MATCH_EVERY calls after (one call per training update); returns lambda * L_new with
    lambda a constant (no gradient through it)."""

    def __init__(self, name):
        self.name, self.lam, self.calls, self.last = name, None, 0, {}

    def __call__(self, model, new, ref):
        if torch.is_grad_enabled() and new.requires_grad and self.calls % NORM_MATCH_EVERY == 0:
            trunk = trunk_parameters(model)
            gn, gr = grad_norm(new, trunk), grad_norm(ref, trunk)
            raw = gr / max(gn, 1e-12)
            r = float(np.clip(raw, *NORM_MATCH_CLAMP))
            self.lam = r if self.lam is None else NORM_MATCH_EMA * self.lam + (1 - NORM_MATCH_EMA) * r
            self.clamped = getattr(self, 'clamped', 0) + int(r != raw)
            self.last = dict(grad_new=gn, grad_ref=gr, ratio=float(raw), clamped_total=self.clamped)
        if torch.is_grad_enabled():
            self.calls += 1
        lam = 1.0 if self.lam is None else self.lam
        NODE_TERMS[f'{self.name}_lambda'] = lam
        for k, v in self.last.items():
            NODE_TERMS[f'{self.name}_{k}'] = v
        return lam * new


NORM = {'node': NormMatch('node'), 'centreline': NormMatch('centreline')}


def node_class_ids(nodes_b, edges_b):
    """0 junction (degree >= 3), 1 end (degree 1, not at a patch face), 2 other (face exits, degree 2, inserted anchors)."""
    t = node_types(nodes_b, edges_b)
    return np.where(t == 'junction', 0, np.where(t == 'terminal', 1, 2))


def class_heat_targets(nodes, edges, geometry, device, sigma=None):
    """(B, 3, S, S, S) heat targets, channel c from the GT nodes of class c only (same Gaussians as targets())."""
    heats = []
    cls = [node_class_ids(n, e) for n, e in zip(nodes, edges)]
    for c in range(3):
        sub_n, sub_g = [], []
        for n, g, k in zip(nodes, geometry, cls):
            m = torch.from_numpy(k == c)
            sub_n.append(n[m])
            if isinstance(g, dict) and 'node_radius_mm' in g:
                g = dict(g, node_radius_mm=g['node_radius_mm'][m])
            sub_g.append(g)
        heats.append(targets(sub_n, sub_g, device, sigma=sigma)[0])
    return torch.cat(heats, 1)


def class_focal(logits, heat):
    """Multi-class CenterNet focal: (B, C, ...) logits and targets; summed over channels, divided by the number of
    positive voxels of all channels (the single-channel focal() of one channel is the C = 1 case)."""
    p = logits.float().sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = heat.eq(1).float()
    neg = (1 - pos) * (1 - heat) ** 4 * p ** 2 * (1 - p).log()
    return -(pos * (1 - p) ** 2 * p.log() + neg).sum() / pos.sum().clamp_min(1)


def tversky(logits, y):
    p = logits.float().sigmoid()
    tp, fn, fp = (p * y).sum(), ((1 - p) * y).sum(), (p * (1 - y)).sum()
    return 1 - (tp + 1) / (tp + TVERSKY_FN * fn + TVERSKY_FP * fp + 1)


def centreline_objective(model, out, line_t):
    """Centreline loss of both stages. Default (CENTRELINE_LOSS 'bce'): BCE with pos_weight 5 on channel 4, the
    expression of every earlier run. 'tversky_ds' (B): sum over levels w_k (BCE + Tversky), norm-matched to the default."""
    bce = F.binary_cross_entropy_with_logits(out[:, 4:5].float(), line_t, pos_weight=torch.tensor(CENTRELINE_POS_WEIGHT, device=line_t.device))
    if CENTRELINE_LOSS == 'bce':
        return bce
    w = np.asarray(DS_WEIGHTS) / sum(DS_WEIGHTS)
    levels = [out[:, 4:5]] + list(model.last_ds_logits)  # full, 1/2, 1/4, 1/8
    total = 0.
    for k, (z, wk) in enumerate(zip(levels, w)):
        y = line_t if k == 0 else F.max_pool3d(line_t, 2 ** k)
        assert z.shape[-3:] == y.shape[-3:], (z.shape, y.shape)
        b_k = F.binary_cross_entropy_with_logits(z.float(), y, pos_weight=torch.tensor(CENTRELINE_POS_WEIGHT, device=y.device))
        t_k = tversky(z, y)
        NODE_TERMS[f'centreline_bce_l{k}'], NODE_TERMS[f'centreline_tversky_l{k}'] = float(b_k), float(t_k)
        total = total + float(wk) * (b_k + t_k)
    NODE_TERMS['centreline_ref_bce'], NODE_TERMS['centreline_new'] = float(bce), float(total)
    return NORM['centreline'](model, total, bce)


@torch.no_grad()
def calibrate_node_classes(model, ds, device, workers, batch=8):
    """A: per-class operating point on the given (training-monitor) patches. Class-c peaks = NMS peaks (module NMS) of
    sigmoid(z_c) with the predicted offsets, matched one-to-one within 2 mm to the GT nodes of class c; t_c = the
    CLASS_GRID value with the highest class-c F1 (lowest on ties); class_scale_c = CLASS_T_REF / t_c."""
    model.eval()
    model.class_scale.fill_(1.0)
    counts = np.zeros((3, len(CLASS_GRID), 3))  # tp, predicted, gt
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate)
    for images, nodes, edges, geometry in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=str(device).startswith('cuda')):
            out = model.forward_image(images.to(device))
        h = model.last_class_logits.float().sigmoid()
        keep = (h == F.max_pool3d(h, NMS, 1, NMS // 2)) & (h >= CLASS_GRID[0])
        for b in range(len(images)):
            metric = geometry[b]['metric'].to(device).float() / SIZE
            cls = node_class_ids(nodes[b], edges[b])
            gt_mm = (nodes[b].to(device).float() * SIZE) @ metric.T
            off = out[b, 1:4].float()
            for c in range(3):
                idx = keep[b, c].nonzero()
                pos = (idx.float() + off[:, idx[:, 0], idx[:, 1], idx[:, 2]].T).clamp(-0.5, SIZE - 0.5)
                sc = h[b, c][keep[b, c]]
                g = gt_mm[torch.from_numpy(cls == c).to(device)]
                for i, t in enumerate(CLASS_GRID):
                    sel = sc >= t
                    counts[c, i] += (len(match(pos[sel] @ metric.T, g)) if sel.any() and len(g) else 0, int(sel.sum()), len(g))
    out = {}
    scale = []
    for c, name in enumerate(NODE_CLASS_NAMES):
        tp, pr, gt = counts[c].T
        f1 = 2 * tp / np.maximum(pr + gt, 1)
        i = int(np.argmax(f1)) if gt.max() > 0 else CLASS_GRID.index(CLASS_T_REF) if CLASS_T_REF in CLASS_GRID else 0
        t_c = float(CLASS_GRID[i])
        scale.append(CLASS_T_REF / t_c)
        out[name] = dict(threshold=t_c, f1=float(f1[i]), precision=float(tp[i] / max(pr[i], 1)), recall=float(tp[i] / max(gt[i], 1)),
                         gt_nodes=int(gt[i]), curve=[dict(t=float(t), f1=float(x)) for t, x in zip(CLASS_GRID, f1)])
    model.class_scale.copy_(torch.tensor(scale, dtype=model.class_scale.dtype, device=model.class_scale.device))
    model.train()
    return dict(t_ref=CLASS_T_REF, class_scale=scale, classes=out)


def unet_features(unet, x):
    """MONAI BasicUNet.forward without its final_conv: the last decoder features u1 (checked against unet(x) by
    scripts/checks/check_context_stream_20261210.py)."""
    x0 = unet.conv_0(x)
    x1 = unet.down_1(x0)
    x2 = unet.down_2(x1)
    x3 = unet.down_3(x2)
    x4 = unet.down_4(x3)
    u4 = unet.upcat_4(x4, x3)
    u3 = unet.upcat_3(u4, x2)
    u2 = unet.upcat_2(u3, x1)
    return unet.upcat_1(u2, x0)


def context_to_fine(c, factor=None):
    """(B, C, S, S, S) features on the context grid (spacing factor x fine, centred on the fine window) -> (B, C, S, S, S)
    on the fine grid by trilinear interpolation. Fine voxel i sits at context index (i + 0.5) / factor + S/2 - S/(2 factor)
    - 0.5 (voxel centres; factor 4, S 64: (i + 94.5) / 4); the central S/factor voxels plus one on each side are upsampled
    (align_corners=False) and the fine window is cut out, so every fine voxel, the faces included, is interpolated between
    its true context neighbours (no border clamping)."""
    f = int(factor or CONTEXT_FACTOR)
    S = c.shape[-1]
    n = S // f + 2
    m = S // 2 - S // (2 * f) - 1
    up = F.interpolate(c[:, :, m:m + n, m:m + n, m:m + n], scale_factor=f, mode='trilinear', align_corners=False)
    return up[:, :, f:f + S, f:f + S, f:f + S]


def context_aux_loss(model, geometry, device):
    """Auxiliary centreline BCE of the context stream at context resolution (pos_weight 5, as the fine centreline loss)."""
    target = torch.stack([g['context_line'] for g in geometry]).to(device).float().unsqueeze(1)
    return F.binary_cross_entropy_with_logits(model.last_context_logit.float(), target, pos_weight=torch.tensor(5.0, device=device))


class OffsetHead(nn.Module):
    def __init__(self, fc):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(fc + 2, 32, 3, padding=1), nn.GELU(),
                                 nn.Conv3d(32, 32, 3, padding=2, dilation=2), nn.GELU(),
                                 nn.Conv3d(32, 32, 3, padding=4, dilation=4), nn.GELU(),
                                 nn.Conv3d(32, 3, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)


def add_long_offsets(model, out, images=None):
    if isinstance(model.offset_head, OffsetHeadV2):  # tip_graph: features + image + centreline, no heat
        x = torch.cat([out[:, 5:5 + model.fc], images.to(out.dtype), out[:, 4:5].detach().sigmoid()], 1)
    else:
        x = torch.cat([out[:, 5:5 + model.fc], out[:, :1].detach().sigmoid(), out[:, 4:5].detach().sigmoid()], 1)
    delta = model.offset_head.net(x) * OFFSET_SCALE
    return torch.cat([out[:, :1], out[:, 1:4] + delta.to(out.dtype), out[:, 4:]], 1)


# OFFSET_MODE 'tip_graph' (4 Dec 2026; the goff / goffh pilots were confounded: heat input + a peak term where most peaks
# need no move, long-range targets toward window faces, midpoint sign flips; docs/research/parse_dvg_20261128.md).
#   targets   tip_offset_field: window exits (degree 1, < 1.5 voxels from a face) get only local targets (samples within
#             EXIT_LOCAL_VOX of the exit); a real node (any other GT node) attracts the samples within TIP_REACH_MM of
#             arc on its side of each edge (its half if the other end is real; all but the exit's local samples if the
#             other end is an exit, so the basin does not depend on the crop); every other sample is unsupervised. Voxels = the centreline
#             loss's mask (each sample's 3^3 neighbourhood), each taking its nearest sample.
#   head      OffsetHeadV2 (--offset-head): 32 features + the model input image + detached centreline probability (no
#             heat), 3x3x3 convolutions with dilation 1, 2, 4, 6 (13 voxels of context), 1x1 -> 3, x OFFSET_SCALE; last
#             layer N(0, 1e-3) so gradients reach the features from the first update.
#   loss      tip_offset_loss REPLACES the stage's offset term: smooth L1 (beta 1 voxel), mean over tip-basin voxels and
#             mean over the other voxels, 0.5 each.
#   decoding  decoding_output averages the offsets over the 8 flips too (vector components negated along flipped axes);
#             dedup_shifted drops a node whose shifted position is within DEDUP_MM of a higher-scoring kept node.
TIP_REACH_MM = 6.0
EXIT_LOCAL_VOX = 1.75
DEDUP_MM = 1.5


class OffsetHeadV2(nn.Module):
    def __init__(self, fc):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(fc + 2, 32, 3, padding=1), nn.GELU(),
                                 nn.Conv3d(32, 32, 3, padding=2, dilation=2), nn.GELU(),
                                 nn.Conv3d(32, 32, 3, padding=4, dilation=4), nn.GELU(),
                                 nn.Conv3d(32, 32, 3, padding=6, dilation=6), nn.GELU(),
                                 nn.Conv3d(32, 3, 1))
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)


def tip_offset_field(nodes, edges, geometry, device):
    """(B,3,S,S,S) targets (voxels), (B,S,S,S) region, (B,S,S,S) tip basin (owner is a real degree-1 node)."""
    from itertools import product
    B = len(nodes)
    target = torch.zeros(B, 3, SIZE, SIZE, SIZE, device=device)
    region = torch.zeros(B, SIZE ** 3, dtype=torch.bool, device=device)
    tipb = torch.zeros(B, SIZE ** 3, dtype=torch.bool, device=device)
    nb = torch.tensor(list(product((-1, 0, 1), repeat=3)), device=device)
    for b in range(B):
        e = edges[b].to(device).long().reshape(-1, 2)
        g = geometry[b]['guides'].to(device).float() * SIZE
        if not len(e) or not len(g):
            continue
        v = nodes[b].to(device).float() * SIZE
        mm = geometry[b]['metric'].to(device).float() / SIZE
        deg = torch.bincount(e.reshape(-1), minlength=len(v))
        exit_ = (deg == 1) & (torch.minimum(v + 0.5, SIZE - 0.5 - v).min(1).values < 1.5)
        dense = F.interpolate(g.transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)
        va, vb = v[e[:, 0]], v[e[:, 1]]
        fwd = ((dense[:, 0] - va).norm(dim=1) + (dense[:, -1] - vb).norm(dim=1)) <= ((dense[:, 0] - vb).norm(dim=1) + (dense[:, -1] - va).norm(dim=1))
        si = torch.where(fwd, e[:, 0], e[:, 1])  # node at the guide's first sample
        ei = torch.where(fwd, e[:, 1], e[:, 0])
        seg = ((dense[:, 1:] - dense[:, :-1]) @ mm.T).norm(dim=-1)
        arc = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)  # (E,256) mm from the first sample
        L = arc[:, -1:]
        # ownership: two real ends split at the midpoint; one real end + one exit: the real end owns everything but the
        # exit's local samples (an exit does not compete, so a tip's basin does not depend on where the window cut its
        # edge); two exits: each owns its half, local samples only
        se, ee = exit_[si][:, None], exit_[ei][:, None]
        d_s, d_e = (dense - v[si][:, None]).norm(dim=-1), (dense - v[ei][:, None]).norm(dim=-1)
        half = arc <= L / 2
        near_start = torch.where(~se & ee, d_e > EXIT_LOCAL_VOX, torch.where(se & ~ee, d_s <= EXIT_LOCAL_VOX, half))
        owner = torch.where(near_start, si[:, None], ei[:, None]).reshape(-1)  # (E*256,) node index
        dist_arc = torch.where(near_start, arc, L - arc).reshape(-1)
        pts = dense.reshape(-1, 3)
        is_exit = exit_[owner]
        sup = torch.where(is_exit, (pts - v[owner]).norm(dim=1) <= EXIT_LOCAL_VOX, dist_arc <= TIP_REACH_MM)
        vox = (pts.round().clamp(0, SIZE - 1)[:, None].long() + nb[None]).reshape(-1, 3)
        src = torch.arange(len(pts), device=device).repeat_interleave(len(nb))
        ok = ((vox >= 0) & (vox < SIZE)).all(1)
        vox, src = vox[ok], src[ok]
        d = (vox.float() - pts[src]).norm(dim=1)
        flat = (vox[:, 0] * SIZE + vox[:, 1]) * SIZE + vox[:, 2]
        best = torch.full((SIZE ** 3,), float('inf'), device=device).scatter_reduce(0, flat, d, 'amin')
        win = (d <= best[flat]) & sup[src]  # the voxel's nearest sample decides; unsupervised samples give no target
        vox, src, flat = vox[win], src[win], flat[win]
        target[b, :, vox[:, 0], vox[:, 1], vox[:, 2]] = (v[owner[src]] - vox.float()).T
        region[b, flat] = True
        tipb[b, flat] = (~is_exit[src]) & (deg[owner[src]] == 1)
    S3 = (B, SIZE, SIZE, SIZE)
    return target, region.view(S3), tipb.view(S3)


def tip_offset_loss(out, nodes, edges, geometry, device):
    target, region, tipb = tip_offset_field(nodes, edges, geometry, device)
    off = out[:, 1:4].float()
    terms = []
    for name, m in (('tip', region & tipb), ('other', region & ~tipb)):
        n = int(m.sum())
        NODE_TERMS[f'offset_{name}_voxels'] = n
        if n:
            mm = m.unsqueeze(1).expand_as(target)
            t = F.smooth_l1_loss(off[mm], target[mm], beta=1.0)
            NODE_TERMS[f'offset_{name}_l1'] = float((off[mm] - target[mm]).abs().mean())
            NODE_TERMS[f'offset_{name}_target_vox'] = float(target.permute(0, 2, 3, 4, 1)[m].norm(dim=1).mean())
            terms.append(t)
    return torch.stack(terms).mean() if terms else off.sum() * 0


# OFFSET_MODE 'tip_only' (4 Dec 2026, iteration 2 after the tip_graph gate failed; user's specification): long-range
# targets for real vessel ends only, in a thin tube; every other GT node gets local centring; everything else is told
# not to move. Voxel classes (precedence local > tip > ignore > zero):
#   tip     within TIP_TUBE_MM (lateral, mm) of the samples of a real tip's branch within TIP_REACH_MM of arc from the
#           tip, the basin stopping TIP_STOP_VOX voxels of arc before the branch's other end: target = tip - voxel;
#   ignore  within TIP_TUBE_MM + TIP_BUFFER_MM of those samples, not tip and not local: no loss;
#   local   within LOCAL_VOX voxels of any other GT node (junction, degree 2, window exit): target = node - voxel;
#   zero    every other voxel of the patch: target 0.
# tip_only_loss: smooth L1 (beta 1 voxel), mean per present class (tip, local, zero), equal weights.
TIP_TUBE_MM = 1.0
TIP_BUFFER_MM = 1.0
LOCAL_VOX = 2.0
TIP_STOP_VOX = 2.0
TIP_MODES = ('tip_graph', 'tip_only')


def tip_only_field(nodes, edges, geometry, device):
    """(B,3,S,S,S) targets (voxels) and (B,S,S,S) int8 class: -1 ignore, 0 zero, 1 local, 2 tip."""
    from itertools import product
    B = len(nodes)
    target = torch.zeros(B, 3, SIZE, SIZE, SIZE, device=device)
    cls = torch.zeros(B, SIZE ** 3, dtype=torch.int8, device=device)
    for b in range(B):
        e = edges[b].to(device).long().reshape(-1, 2)
        v = nodes[b].to(device).float() * SIZE
        if not len(v):
            continue
        mm = geometry[b]['metric'].to(device).float() / SIZE  # voxel vector -> mm vector
        spacing = mm.norm(dim=0)
        deg = torch.bincount(e.reshape(-1), minlength=len(v)) if len(e) else torch.zeros(len(v), dtype=torch.long, device=device)
        exit_ = (deg == 1) & (torch.minimum(v + 0.5, SIZE - 0.5 - v).min(1).values < 1.5)
        real_tip = (deg == 1) & ~exit_
        tgt_b = torch.zeros(SIZE ** 3, 3, device=device)
        # local centring around every node that is not a real tip
        oth = (~real_tip).nonzero()[:, 0]
        if len(oth):
            r = int(np.ceil(LOCAL_VOX))
            off = torch.tensor(list(product(range(-r, r + 1), repeat=3)), device=device)
            off = off[off.float().norm(dim=1) <= LOCAL_VOX]
            vox = (v[oth].round()[:, None].long() + off[None]).reshape(-1, 3)
            src = oth.repeat_interleave(len(off))
            ok = ((vox >= 0) & (vox < SIZE)).all(1)
            vox, src = vox[ok], src[ok]
            d = (vox.float() - v[src]).norm(dim=1)
            flat = (vox[:, 0] * SIZE + vox[:, 1]) * SIZE + vox[:, 2]
            best = torch.full((SIZE ** 3,), float('inf'), device=device).scatter_reduce(0, flat, d, 'amin')
            win = d <= best[flat]
            cls[b, flat[win]] = 1
            tgt_b[flat[win]] = v[src[win]] - vox[win].float()
        # tip basins
        g = geometry[b]['guides'].to(device).float() * SIZE if len(e) else None
        tips = real_tip.nonzero()[:, 0]
        pts_l, own_l = [], []
        for t in tips.tolist():
            k = int(((e[:, 0] == t) | (e[:, 1] == t)).nonzero()[0, 0])
            dense = F.interpolate(g[k:k + 1].transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)[0]
            if (dense[-1] - v[t]).norm() < (dense[0] - v[t]).norm():
                dense = dense.flip(0)  # from the tip
            arc = torch.cat([torch.zeros(1, device=device), ((dense[1:] - dense[:-1]) @ mm.T).norm(dim=1).cumsum(0)])
            reach = min(TIP_REACH_MM, float(arc[-1]) - TIP_STOP_VOX * float(spacing.mean()))
            sel = arc <= reach
            if sel.any():
                pts_l.append(dense[sel])
                own_l.append(torch.full((int(sel.sum()),), t, device=device))
        if pts_l:
            pts, own = torch.cat(pts_l), torch.cat(own_l)
            R_mm = TIP_TUBE_MM + TIP_BUFFER_MM
            rv = [int(np.ceil(R_mm / float(sp))) for sp in spacing]
            off = torch.tensor(list(product(*[range(-x, x + 1) for x in rv])), device=device)
            off = off[(off.float() @ mm.T).norm(dim=1) <= R_mm + float(spacing.max())]
            vox = (pts.round()[:, None].long() + off[None]).reshape(-1, 3)
            src = torch.arange(len(pts), device=device).repeat_interleave(len(off))
            ok = ((vox >= 0) & (vox < SIZE)).all(1)
            vox, src = vox[ok], src[ok]
            d = ((vox.float() - pts[src]) @ mm.T).norm(dim=1)
            flat = (vox[:, 0] * SIZE + vox[:, 1]) * SIZE + vox[:, 2]
            best = torch.full((SIZE ** 3,), float('inf'), device=device).scatter_reduce(0, flat, d, 'amin')
            win = (d <= best[flat]) & (d <= R_mm)
            vox, src, flat, d = vox[win], src[win], flat[win], d[win]
            loc = cls[b, flat] == 1  # local centring wins near other nodes (no tip pull at the parent junction)
            tube = (d <= TIP_TUBE_MM) & ~loc
            ign = ~tube & ~loc
            cls[b, flat[ign]] = -1
            tgt_b[flat[ign]] = 0.0
            cls[b, flat[tube]] = 2
            tgt_b[flat[tube]] = v[own[src[tube]]] - vox[tube].float()
        target[b] = tgt_b.T.reshape(3, SIZE, SIZE, SIZE)
    return target, cls.view(B, SIZE, SIZE, SIZE)


def tip_only_loss(out, nodes, edges, geometry, device):
    target, cls = tip_only_field(nodes, edges, geometry, device)
    off = out[:, 1:4].float()
    terms = []
    for name, c in (('tip', 2), ('local', 1), ('zero', 0)):
        m = cls == c
        n = int(m.sum())
        NODE_TERMS[f'offset_{name}_voxels'] = n
        if n:
            mm = m.unsqueeze(1).expand_as(target)
            terms.append(F.smooth_l1_loss(off[mm], target[mm], beta=1.0))
            NODE_TERMS[f'offset_{name}_l1'] = float((off[mm] - target[mm]).abs().mean())
    return torch.stack(terms).mean() if terms else off.sum() * 0


def tip_mode_loss(out, nodes, edges, geometry, device):
    return (tip_only_loss if OFFSET_MODE == 'tip_only' else tip_offset_loss)(out, nodes, edges, geometry, device)


def dedup_shifted(pos, score, anchors, vox_to_mm, radius_mm=None):
    """Greedy, highest score first: drop a node whose (shifted) position lies within radius_mm of a kept node.
    pos / anchors (N,3) voxels, vox_to_mm (3,3); returns the kept (pos, score, anchors), score order."""
    r = DEDUP_MM if radius_mm is None else radius_mm
    if len(pos) < 2:
        return pos, score, anchors
    order = score.argsort(descending=True)
    pos, score, anchors = pos[order], score[order], anchors[order]
    p = pos.float() @ vox_to_mm.to(pos.device).float().T
    keep = torch.zeros(len(p), dtype=torch.bool, device=p.device)
    kept = []
    for i in range(len(p)):
        if not kept or float((p[kept] - p[i]).norm(dim=1).min()) > r:
            keep[i] = True
            kept.append(i)
    return pos[keep], score[keep], anchors[keep]


def graph_offset_field(nodes, edges, geometry, device):
    """(B,3,S,S,S) offset targets in voxels and (B,S,S,S) bool region for OFFSET_MODE 'graph' (see above)."""
    from itertools import product
    B = len(nodes)
    target = torch.zeros(B, 3, SIZE, SIZE, SIZE, device=device)
    region = torch.zeros(B, SIZE ** 3, dtype=torch.bool, device=device)
    nb = torch.tensor(list(product((-1, 0, 1), repeat=3)), device=device)
    for b in range(B):
        e = edges[b].to(device).long().reshape(-1, 2)
        g = geometry[b]['guides'].to(device).float() * SIZE  # (E,64,3) voxels
        if not len(e) or not len(g):
            continue
        v = nodes[b].to(device).float() * SIZE
        mm = geometry[b]['metric'].to(device).float() / SIZE  # voxel -> mm
        dense = F.interpolate(g.transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)  # (E,256,3)
        va, vb = v[e[:, 0]], v[e[:, 1]]
        fwd = ((dense[:, 0] - va).norm(dim=1) + (dense[:, -1] - vb).norm(dim=1)) <= ((dense[:, 0] - vb).norm(dim=1) + (dense[:, -1] - va).norm(dim=1))
        start = torch.where(fwd[:, None], va, vb)  # the node at the guide's first sample
        end = torch.where(fwd[:, None], vb, va)
        seg = ((dense[:, 1:] - dense[:, :-1]) @ mm.T).norm(dim=-1)  # (E,255) mm
        arc = torch.cat([torch.zeros_like(seg[:, :1]), seg.cumsum(1)], 1)  # (E,256)
        near_start = arc <= arc[:, -1:] / 2
        owner = torch.where(near_start[..., None], start[:, None], end[:, None]).reshape(-1, 3)  # (E*256,3)
        pts = dense.reshape(-1, 3)
        vox = (pts.round().clamp(0, SIZE - 1)[:, None].long() + nb[None]).reshape(-1, 3)  # (E*256*27,3), clamped as targets()
        src = torch.arange(len(pts), device=device).repeat_interleave(len(nb))
        ok = ((vox >= 0) & (vox < SIZE)).all(1)
        vox, src = vox[ok], src[ok]
        d = (vox.float() - pts[src]).norm(dim=1)
        flat = (vox[:, 0] * SIZE + vox[:, 1]) * SIZE + vox[:, 2]
        best = torch.full((SIZE ** 3,), float('inf'), device=device).scatter_reduce(0, flat, d, 'amin')
        win = d <= best[flat]
        vox, src = vox[win], src[win]
        target[b, :, vox[:, 0], vox[:, 1], vox[:, 2]] = (owner[src] - vox.float()).T
        region[b, flat[win]] = True
    return target, region.view(B, SIZE, SIZE, SIZE)


def graph_offset_loss(out, nodes, edges, geometry, device, peak_threshold):
    """Peak + OFFSET_DENSE_WEIGHT x dense L1 of OFFSET_MODE 'graph' (added to the stage's own offset term)."""
    target, region = graph_offset_field(nodes, edges, geometry, device)
    off = out[:, 1:4].float()
    if not bool(region.any()):
        return off.sum() * 0
    m = region.unsqueeze(1).expand_as(target)
    dense = F.l1_loss(off[m], target[m])
    with torch.no_grad():
        heat = out[:, :1].detach().float().sigmoid()
        pk = ((heat == F.max_pool3d(heat, NMS, 1, NMS // 2)) & (heat >= peak_threshold))[:, 0] & region
    pm = pk.unsqueeze(1).expand_as(target)
    peak = F.l1_loss(off[pm], target[pm]) if bool(pk.any()) else off.sum() * 0
    NODE_TERMS.update(offset_peaks=int(pk.sum()), offset_peak_l1=float(peak), offset_dense_l1=float(dense),
                      offset_peak_target_vox=float(target.permute(0, 2, 3, 4, 1)[pk].norm(dim=1).mean()) if bool(pk.any()) else 0.0)
    return peak + OFFSET_DENSE_WEIGHT * dense


def exit_ignore_mask(nodes, edges, device):
    """(B,1,S,S,S) bool mask of voxels near a window-exit GT node and not near any other GT node; number of exits."""
    B = len(nodes)
    ax = torch.arange(SIZE, device=device, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(ax, ax, ax, indexing='ij'), -1).view(-1, 3)
    mask = torch.zeros(B, SIZE ** 3, dtype=torch.bool, device=device)
    n_exit = 0
    for b in range(B):
        v = nodes[b].to(device).float() * SIZE
        e = edges[b].to(device).long().reshape(-1, 2)
        if not len(v) or not len(e):
            continue
        deg = torch.bincount(e.reshape(-1), minlength=len(v))
        face = torch.minimum(v + 0.5, SIZE - 0.5 - v).min(1).values < 1.5
        ex = (deg == 1) & face
        if not bool(ex.any()):
            continue
        n_exit += int(ex.sum())
        near = torch.cdist(grid, v[ex]).min(1).values <= EXIT_RADIUS
        if bool((~ex).any()):
            near &= torch.cdist(grid, v[~ex]).min(1).values > EXIT_RADIUS
        c = v[ex].round().clamp(0, SIZE - 1).long()  # the exit's own voxel always loses its positive
        near[(c[:, 0] * SIZE + c[:, 1]) * SIZE + c[:, 2]] = True
        mask[b] = near
    return mask.view(B, 1, SIZE, SIZE, SIZE), n_exit


class VoteHead(nn.Module):
    def __init__(self, fc):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(fc, 32, 3, padding=1), nn.GELU(), nn.Conv3d(32, 6, 1))
        self.fuse = nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.GELU(), nn.Conv3d(8, 1, 1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)


def vote_density(votes, pline):
    """votes (B,6,S,S,S) in voxels, pline (B,1,S,S,S): trilinear splat of both votes of every voxel with pline >= VOTE_TAU."""
    from itertools import product
    B = votes.shape[0]
    dens = torch.zeros(B, SIZE ** 3, device=votes.device)
    corners = torch.tensor(list(product((0, 1), repeat=3)), device=votes.device, dtype=torch.float32)
    for b in range(B):
        idx = (pline[b, 0] >= VOTE_TAU).nonzero()
        if not len(idx):
            continue
        w = pline[b, 0][idx[:, 0], idx[:, 1], idx[:, 2]].repeat_interleave(2)
        o = votes[b][:, idx[:, 0], idx[:, 1], idx[:, 2]].T.reshape(-1, 2, 3)
        pts = (idx.float()[:, None] + o).reshape(-1, 3)
        base = pts.floor()
        frac = pts - base
        for c in corners:
            q = base + c
            wt = w * torch.where(c.bool(), frac, 1 - frac).prod(1)
            ok = ((q >= 0) & (q <= SIZE - 1)).all(1)
            qi = q[ok].long()
            dens[b].index_add_(0, (qi[:, 0] * SIZE + qi[:, 1]) * SIZE + qi[:, 2], wt[ok])
    return dens.view(B, 1, SIZE, SIZE, SIZE)


def fuse_votes(model, out):
    """Idea 2 forward: store the votes on the model and add the learned vote-density term to the heat logit."""
    votes = model.vote.net(out[:, 5:5 + model.fc]) * VOTE_SCALE
    model.last_votes = votes
    with torch.no_grad():
        dens = vote_density(votes.detach().float(), out[:, 4:5].detach().float().sigmoid())
    delta = model.vote.fuse(torch.log1p(dens).to(out.dtype))
    return torch.cat([out[:, :1] + delta.to(out.dtype), out[:, 1:]], 1)


def vote_loss(votes, nodes, edges, device):
    """Order-free L1 (voxels / VOTE_SCALE, mean over coordinates) at GT centreline voxels of exactly one edge."""
    terms = []
    for b in range(len(nodes)):
        e = edges[b].to(device).long().reshape(-1, 2)
        if not len(e):
            continue
        v = nodes[b].to(device) * SIZE
        ends = v[e]  # (E,2,3)
        g = GUIDES_OF[b]
        dense = F.interpolate(g.transpose(1, 2), size=256, mode='linear', align_corners=True).transpose(1, 2)  # (E,256,3)
        j = dense.round().clamp(0, SIZE - 1).long()
        flat = ((j[..., 0] * SIZE + j[..., 1]) * SIZE + j[..., 2]).reshape(-1)
        eid = torch.arange(len(e), device=device)[:, None].expand(-1, dense.shape[1]).reshape(-1)
        pair = torch.unique(flat * len(e) + eid)
        vox, ed = pair // len(e), pair % len(e)
        count = torch.bincount(vox, minlength=SIZE ** 3)
        single = count[vox] == 1
        vox, ed = vox[single], ed[single]
        if not len(vox):
            continue
        xyz = torch.stack([vox // (SIZE * SIZE), (vox // SIZE) % SIZE, vox % SIZE], 1).float()
        t = (ends[ed] - xyz[:, None]) / VOTE_SCALE  # (N,2,3)
        o = votes[b][:, xyz[:, 0].long(), xyz[:, 1].long(), xyz[:, 2].long()].T.reshape(-1, 2, 3).float() / VOTE_SCALE
        straight = (o - t).abs().mean((1, 2))
        swapped = (o - t.flip(1)).abs().mean((1, 2))
        terms.append(torch.minimum(straight, swapped))
    return torch.cat(terms).mean() if terms else votes.sum() * 0


GUIDES_OF = []  # per-patch guides in voxels, set by node_objective


def terminal_bags(nodes, edges, geometry, device):
    """Per patch: list of (terminal voxel flat index, LongTensor of bag voxel flat indices)."""
    out = []
    for b in range(len(nodes)):
        bags = []
        e = edges[b].to(device).long().reshape(-1, 2)
        v = nodes[b].to(device) * SIZE
        if len(e):
            deg = torch.bincount(e.reshape(-1), minlength=len(v))
            face = torch.minimum(v + 0.5, SIZE - 0.5 - v).min(1).values < 1.5
            M = geometry[b]['metric'].to(device).float() / SIZE  # voxel -> mm
            g = GUIDES_OF[b]
            for t in torch.nonzero((deg == 1) & ~face).flatten().tolist():
                k = int(torch.nonzero((e == t).any(1))[0])
                curve = F.interpolate(g[k].T[None], size=256, mode='linear', align_corners=True)[0].T  # (256,3)
                if (curve[0] - v[t]).norm() > (curve[-1] - v[t]).norm():
                    curve = curve.flip(0)
                curve = torch.cat([v[t][None], curve[1:]])
                arc = torch.cat([curve.new_zeros(1), ((curve[1:] - curve[:-1]) @ M.T).norm(dim=1).cumsum(0)])
                inward = curve[arc <= TERMINAL_BAG_MM]
                ref = curve[int(torch.searchsorted(arc, torch.tensor(min(1.0, float(arc[-1])), device=device)).clamp(max=255))]
                u = v[t] - ref
                if float(u.norm()) > 1e-6:
                    u = u / float((M @ u).norm())  # voxels per mm along the tangent
                    steps = torch.arange(1, int(TERMINAL_BAG_MM / 0.25) + 1, device=device).float() * 0.25
                    outward = v[t][None] + steps[:, None] * u[None]
                    pts = torch.cat([inward, outward])
                else:
                    pts = inward
                pts = pts[((pts >= -0.5) & (pts <= SIZE - 0.5)).all(1)]
                q = pts.round().clamp(0, SIZE - 1).long()
                c = v[t].round().clamp(0, SIZE - 1).long()
                bags.append(((c[0] * SIZE + c[1]) * SIZE + c[2], torch.unique((q[:, 0] * SIZE + q[:, 1]) * SIZE + q[:, 2])))
        out.append(bags)
    return out


def focal_bags(logits, heat, bags, neg_weight=None):
    """focal() with terminal bags: the terminal's own positive is replaced by a positive on the bag maximum; bag voxels
    carry no negative penalty (target 0.999; another node's exact positive inside a bag stays a positive)."""
    B = logits.shape[0]
    p = logits.sigmoid().clamp(1e-4, 1 - 1e-4).view(B, -1)
    h = heat.view(B, -1).clone()
    mil = []
    for b in range(B):
        for c, bag in bags[b]:
            h[b, bag] = torch.where(h[b, bag] == 1, h[b, bag], torch.full_like(h[b, bag], 0.999))
            h[b, c] = 0.999  # the terminal's own exact positive is removed
            pm = p[b, bag].max()
            mil.append((1 - pm) ** 2 * pm.log())
    n = len(mil)
    pos = h.eq(1).float()
    neg = (1 - pos) * (1 - h) ** 4 * p ** 2 * (1 - p).log()
    if neg_weight is not None:
        neg = neg * neg_weight.view(B, -1)
    total = (pos * (1 - p) ** 2 * p.log()).sum() + neg.sum() + (torch.stack(mil).sum() if mil else 0)
    return -total / (pos.sum() + n).clamp_min(1)


def node_objective(model, out, heat_t, images, line_t, nodes, edges, geometry, device):
    """Node loss of both stages: focal (with PU, idea 1) or focal_bags (idea 3), + vote L1 (idea 2).
    15 Dec 2026, A (NODE_CLASSES): multi-class focal on the class channels, norm-matched to focal() on the derived
    channel 0 with the single-channel targets (what the default run would optimise on the same batch)."""
    global GUIDES_OF
    if NODE_CLASSES:
        NODE_TERMS.clear()
        new = class_focal(model.last_class_logits, class_heat_targets(nodes, edges, geometry, device, TARGET_SIGMA))
        ref = focal(out[:, :1].float(), heat_t)
        NODE_TERMS['node_class_focal'], NODE_TERMS['node_ref_focal'] = float(new), float(ref)
        return NORM['node'](model, new, ref)
    w = pu_negative_weight(images.to(device), line_t, geometry)
    GUIDES_OF = [g['guides'].to(device).float() * SIZE for g in geometry]
    NODE_TERMS.clear()
    if EXIT_NODES == 'ignore':  # window exits: no positive, no loss around them (3 Dec 2026)
        ign, n_exit = exit_ignore_mask(nodes, edges, device)
        heat_t = torch.where(ign & heat_t.eq(1), torch.full_like(heat_t, 0.999), heat_t)
        w = (~ign).float() if w is None else w * (~ign).float()
        NODE_TERMS['exit_nodes_ignored'] = n_exit
        NODE_TERMS['exit_ignored_voxels'] = int(ign.sum())
    if TERMINAL_BAG_MM > 0:
        bags = terminal_bags(nodes, edges, geometry, device)
        loss = focal_bags(out[:, :1].float(), heat_t, bags, w)
        NODE_TERMS['terminal_bags'] = sum(len(x) for x in bags)
        NODE_TERMS['bag_voxels_mean'] = float(np.mean([len(q) for x in bags for _, q in x])) if NODE_TERMS['terminal_bags'] else 0.0
    else:
        loss = focal(out[:, :1].float(), heat_t, w)
    if VOTE:
        vl = vote_loss(model.last_votes, nodes, edges, device)
        NODE_TERMS['vote'] = float(vl)
        loss = loss + vl
    return loss


def add_node_idea_arguments(p):
    p.add_argument('--vote', action='store_true', help='Idea 2 (27 Nov 2026): vote head + learned vote-density term on the heat')
    p.add_argument('--terminal-bag-mm', type=float, default=0.0,
                   help='Idea 3 (27 Nov 2026): terminal multiple-instance bag along the vessel, this many mm; 0 = off')
    p.add_argument('--exit-nodes', choices=('keep', 'ignore'), default='keep',
                   help='3 Dec 2026: ignore = window-exit GT nodes (degree 1, < 1.5 voxels from a face) get no heat positive and no '
                        'node loss within EXIT_RADIUS voxels; keep = every earlier run')
    p.add_argument('--offset-mode', choices=('ball', 'graph', 'tip_graph', 'tip_only'), default='ball',
                   help='3 Dec 2026: graph = graph-partitioned long-range offsets (OFFSET_MODE); ball = every earlier run')
    p.add_argument('--offset-dense-weight', type=float, default=OFFSET_DENSE_WEIGHT,
                   help='weight of the dense term of --offset-mode graph (the peak term has weight 1)')
    p.add_argument('--offset-head', action='store_true',
                   help='3 Dec 2026: dedicated long-range offset head (OFFSET_HEAD); needs --offset-mode graph')
    p.add_argument('--context-stream', action='store_true',
                   help='10 Dec 2026 (T2), opt-in: context stream (CONTEXT_STREAM; needs a cache with <split>/context/<id>.npz, '
                        'scripts/context_stream_20261210.py). A stage 2 warm-started from a context checkpoint inherits it')
    p.add_argument('--context-weight', type=float, default=CONTEXT_WEIGHT,
                   help='weight of the context stream\'s auxiliary centreline BCE (with --context-stream)')
    p.add_argument('--node-classes', action='store_true',
                   help='15 Dec 2026 (A), opt-in: junction / end / other heat channels (NODE_CLASSES); a stage 2 warm-started from such a '
                        'checkpoint inherits it')
    p.add_argument('--centreline-loss', choices=('bce', 'tversky_ds'), default='bce',
                   help='15 Dec 2026 (B), opt-in: tversky_ds = BCE + Tversky (FN 0.75) with deep supervision (CENTRELINE_LOSS); '
                        'bce = every earlier run; inherited by a stage 2 warm-started from a tversky_ds checkpoint')
    p.add_argument('--norm-match-every', type=int, default=NORM_MATCH_EVERY,
                   help='with --node-classes / --centreline-loss tversky_ds: updates between gradient-norm measurements (NormMatch)')
    p.add_argument('--node-weight', type=float, default=NODE_WEIGHT,
                   help='16 Dec 2026 (tuning): weight of the node loss in the total loss (NODE_WEIGHT; 1 = every earlier run)')
    p.add_argument('--centreline-pos-weight', type=float, default=CENTRELINE_POS_WEIGHT,
                   help='16 Dec 2026 (tuning): BCE pos_weight of the centreline channel (CENTRELINE_POS_WEIGHT; 5 = every earlier run)')
    p.add_argument('--weight-decay', type=float, default=WEIGHT_DECAY,
                   help='16 Dec 2026 (tuning): AdamW weight decay (WEIGHT_DECAY; 1e-4 = every earlier run)')
    p.add_argument('--clamp-jitter', action='store_true',
                   help='18 Dec 2026 (audit #14), opt-in: clamp the jittered GT candidates to the patch (CLAMP_JITTER; off = every earlier run)')
    p.add_argument('--save-every', type=int, default=0,
                   help='16 Dec 2026 (tuning), opt-in: also save checkpoints/model-<step>.pt every N updates (0 = final only)')


def configure_node_ideas(a, out_dir):
    """Sets VOTE / TERMINAL_BAG_MM / EXIT_NODES / OFFSET_MODE before the model is built. --evaluate-only: VOTE and
    OFFSET_MODE from the run's saved args (OFFSET_MODE decides how stage 2 traces, MODE['bridge']).
    10 Dec 2026: also CONTEXT_STREAM (and the loader flag node_heatmap_probe_20261030.CONTEXT_STREAM): --evaluate-only
    from the run's saved args; training from --context-stream or the --init-from checkpoint's args."""
    global VOTE, TERMINAL_BAG_MM, EXIT_NODES, OFFSET_MODE, OFFSET_DENSE_WEIGHT, OFFSET_HEAD, CONTEXT_STREAM, CONTEXT_WEIGHT
    global NODE_CLASSES, CENTRELINE_LOSS, NORM_MATCH_EVERY, TARGET_SIGMA, NODE_WEIGHT, CENTRELINE_POS_WEIGHT, WEIGHT_DECAY
    global CLAMP_JITTER
    TARGET_SIGMA = getattr(a, 'sigma', None)
    if a.evaluate_only:
        args = torch.load(out_dir / 'model.pt', map_location='cpu').get('args', {})
        NODE_CLASSES, CENTRELINE_LOSS = args.get('node_classes') == 'True', args.get('centreline_loss', 'bce')
        VOTE, TERMINAL_BAG_MM, EXIT_NODES = args.get('vote') == 'True', 0.0, 'keep'
        OFFSET_MODE, OFFSET_HEAD = args.get('offset_mode', 'ball'), args.get('offset_head') == 'True'
        CONTEXT_STREAM = args.get('context_stream') == 'True'
    else:
        VOTE, TERMINAL_BAG_MM, EXIT_NODES = bool(a.vote), float(a.terminal_bag_mm), str(a.exit_nodes)
        OFFSET_MODE, OFFSET_DENSE_WEIGHT, OFFSET_HEAD = str(a.offset_mode), float(a.offset_dense_weight), bool(a.offset_head)
        inherited = bool(getattr(a, 'init_from', None)) and \
            torch.load(a.init_from, map_location='cpu').get('args', {}).get('context_stream') == 'True'
        CONTEXT_STREAM = bool(getattr(a, 'context_stream', False)) or inherited
        CONTEXT_WEIGHT = float(getattr(a, 'context_weight', CONTEXT_WEIGHT))
        parent = torch.load(a.init_from, map_location='cpu').get('args', {}) if getattr(a, 'init_from', None) else {}
        NODE_CLASSES = bool(getattr(a, 'node_classes', False)) or parent.get('node_classes') == 'True'
        own = getattr(a, 'centreline_loss', 'bce')
        CENTRELINE_LOSS = own if own != 'bce' else parent.get('centreline_loss', 'bce')
        NORM_MATCH_EVERY = int(getattr(a, 'norm_match_every', NORM_MATCH_EVERY))
        NODE_WEIGHT = float(getattr(a, 'node_weight', NODE_WEIGHT))
        CENTRELINE_POS_WEIGHT = float(getattr(a, 'centreline_pos_weight', CENTRELINE_POS_WEIGHT))
        WEIGHT_DECAY = float(getattr(a, 'weight_decay', WEIGHT_DECAY))
        CLAMP_JITTER = bool(getattr(a, 'clamp_jitter', False))
        if CLAMP_JITTER:
            print('audit fix (18 Dec 2026): jittered GT candidates clamped to the patch', flush=True)
        if (NODE_WEIGHT, CENTRELINE_POS_WEIGHT, WEIGHT_DECAY) != (1.0, 5.0, 1e-4):
            print(f'tuning (16 Dec 2026): node_weight={NODE_WEIGHT} centreline_pos_weight={CENTRELINE_POS_WEIGHT} '
                  f'weight_decay={WEIGHT_DECAY}', flush=True)
        if hasattr(a, 'node_classes'):
            a.node_classes, a.centreline_loss = NODE_CLASSES, CENTRELINE_LOSS  # recorded in model.pt args
        if hasattr(a, 'context_stream'):
            a.context_stream = CONTEXT_STREAM  # recorded in model.pt args (evaluation, decoder and stage 2 rebuild from it)
    import node_heatmap_probe_20261030 as _NHP
    _NHP.CONTEXT_STREAM = CONTEXT_STREAM  # loader: context crop as input channel 1 + geometry['context_line']
    assert not (EXIT_NODES == 'ignore' and TERMINAL_BAG_MM > 0), '--exit-nodes ignore and --terminal-bag-mm are not combined'
    assert not (OFFSET_HEAD and OFFSET_MODE == 'ball'), '--offset-head needs --offset-mode graph or tip_graph'
    assert not (CONTEXT_STREAM and (VOTE or OFFSET_HEAD or PU is not None)), '--context-stream is not combined with vote / offset head / PU'
    assert not ((NODE_CLASSES or CENTRELINE_LOSS != 'bce') and (CONTEXT_STREAM or VOTE or OFFSET_HEAD or PU is not None or TERMINAL_BAG_MM > 0
                                                                or EXIT_NODES != 'keep' or OFFSET_MODE in TIP_MODES)), \
        '--node-classes / --centreline-loss tversky_ds are not combined with the context stream, vote, offset heads, PU, bags or exit-ignore'
    print(f'node ideas: vote={VOTE} terminal_bag_mm={TERMINAL_BAG_MM} exit_nodes={EXIT_NODES} offset_mode={OFFSET_MODE} '
          f'offset_dense_weight={OFFSET_DENSE_WEIGHT} offset_head={OFFSET_HEAD}', flush=True)
    if CONTEXT_STREAM:
        print(f'context stream: on (factor {CONTEXT_FACTOR}, auxiliary centreline weight {CONTEXT_WEIGHT})', flush=True)
    if NODE_CLASSES or CENTRELINE_LOSS != 'bce':
        print(f'end fixes (15 Dec 2026): node_classes={NODE_CLASSES} centreline_loss={CENTRELINE_LOSS} norm_match_every={NORM_MATCH_EVERY}', flush=True)


@torch.no_grad()
def decoding_output(model, images, out, keep=None):
    """Network output from which nodes are decoded at evaluation (peaks). `out` = model.forward_image(images), returned
    unchanged unless FLIP_AVERAGE. With FLIP_AVERAGE: a float32 copy of `out` whose channel 0 is the logit of the sigmoid
    node heat averaged over the 8 axis-flip combinations of the input (each output flipped back before averaging; the
    unflipped pass is `out`); offsets and every other channel stay those of the unflipped pass. Heat sum order and
    averaging as flip_maps() in scripts/node_decode_study_20261113.py. Call inside the caller's autocast context.
    keep (optional list, 16 Nov 2026): with FLIP_AVERAGE, each flipped pass is appended as (dims, raw output in the
    flipped frame), for reuse by the stage-2 edge flip average; nothing else changes."""
    if not FLIP_AVERAGE:
        return out
    from itertools import combinations
    heat = out[:, :1].float().sigmoid()
    equiv = OFFSET_MODE in TIP_MODES  # 4 Dec 2026: offsets averaged over the flips too (vectors mirrored back)
    off = out[:, 1:4].float().clone() if equiv else None
    for n in (1, 2, 3):
        for dims in combinations((2, 3, 4), n):
            flipped = model.forward_image(images.flip(dims))
            if keep is not None:
                keep.append((dims, flipped))
            heat = heat + flipped[:, :1].float().sigmoid().flip(dims)
            if equiv:
                f = flipped[:, 1:4].float().flip(dims)
                for d in dims:
                    f[:, d - 2] = -f[:, d - 2]
                off = off + f
    out = out.float().clone()
    out[:, :1] = torch.logit((heat / 8).clamp(1e-7, 1 - 1e-7))
    if equiv:
        out[:, 1:4] = off / 8
    return out


class DenseGraph(nn.Module):
    def __init__(self, mode='spline', interior=6, radius=12.0, backbone='unet', feature_channels=32):
        super().__init__()
        from monai.networks.nets import BasicUNet
        self.mode, self.m, self.radius, self.fc = mode, interior, float(radius), int(feature_channels)
        features = WIDTHS.get(backbone, (32, 32, 64, 128, 256, 32))
        self.unet = BasicUNet(spatial_dims=3, in_channels=1, out_channels=5 + self.fc, features=features)
        if backbone.startswith('ukan'):  # tokenized KAN (or MLP control) in the two deepest encoder / first two decoder stages
            from models.ukan3d import kanify_basic_unet
            kanify_basic_unet(self.unet, features, kan=backbone != 'ukan_mlp', skip='add' if backbone.endswith('_add') else 'cat')
        elif backbone.startswith('dsc'):  # dynamic snake convolution blocks everywhere, dsc<K> = snake length K (models/dscnet3d.py)
            from models.dscnet3d import dscify_basic_unet
            dscify_basic_unet(self.unet, kernel_size=int(backbone[3:].split('_')[0]))
        self.context_stream = bool(CONTEXT_STREAM)  # 10 Dec 2026 (T2), module flag; False = every earlier model
        if self.context_stream:
            assert backbone in ('unet', 'unet_wide'), f'--context-stream supports the plain BasicUNet backbones, not {backbone}'
            widths = tuple(max(1, w // 2) for w in features)  # half the fine widths (unet_wide: 28, 28, 52, 104, 212, 28)
            self.context_unet = BasicUNet(spatial_dims=3, in_channels=1, out_channels=1, features=widths)
            self.unet.final_conv = nn.Conv3d(features[5] + widths[5], 5 + self.fc, kernel_size=1)  # fine u1 + context
        with torch.no_grad():
            self.unet.final_conv.bias[0] = -4.6
        self.node_classes, self.centreline_ds = bool(NODE_CLASSES), CENTRELINE_LOSS == 'tversky_ds'  # 15 Dec 2026, module flags
        if self.node_classes or self.centreline_ds:
            assert backbone in ('unet', 'unet_wide') and not self.context_stream, 'A / B need the plain BasicUNet backbones'
        if self.node_classes:  # A: junction / end / other heat logits from the last decoder features
            self.class_head = nn.Conv3d(features[5], len(NODE_CLASS_NAMES), kernel_size=1)
            with torch.no_grad():
                self.class_head.bias.fill_(-4.6)
            self.register_buffer('class_scale', torch.ones(len(NODE_CLASS_NAMES)))
        if self.centreline_ds:  # B: centreline side heads at 1/2, 1/4, 1/8 resolution (decoder u2, u3, u4)
            self.ds_heads = nn.ModuleList([nn.Conv3d(features[1], 1, 1), nn.Conv3d(features[2], 1, 1), nn.Conv3d(features[3], 1, 1)])
        if VOTE:  # idea 2 (27 Nov 2026); module flag set by configure_node_ideas before the model is built
            self.vote = VoteHead(self.fc)
        if OFFSET_HEAD:  # 3 Dec 2026; module flag set by configure_node_ideas before the model is built
            self.offset_head = OffsetHeadV2(self.fc) if OFFSET_MODE in TIP_MODES else OffsetHead(self.fc)
        self.corridor = nn.Sequential(
            nn.Conv3d(self.fc, 64, 3, padding=1), nn.GELU(),
            nn.Conv3d(64, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(64, 64, 3, stride=(1, 2, 2), padding=1), nn.GELU())
        width = 64 * 12 * 3 * 3 + 4 + 2 * self.fc + 2
        self.edge_head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 1))
        self.geometry_head = nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Linear(256, 3 * interior))
        nn.init.zeros_(self.geometry_head[-1].weight)
        nn.init.zeros_(self.geometry_head[-1].bias)
        if mode == 'spline':
            basis, greville = cubic_basis(interior + 2, 64)
            self.register_buffer('basis', basis)
            self.register_buffer('anchor', greville[1:-1])
        else:
            self.register_buffer('anchor', torch.arange(1, interior + 1) / (interior + 1))

    def forward_image(self, images):
        if getattr(self, 'node_classes', False) or getattr(self, 'centreline_ds', False):
            return self.forward_heads(images)
        out = self.forward_context(images) if self.context_stream else self.unet(images)
        out = fuse_votes(self, out) if hasattr(self, 'vote') else out
        return add_long_offsets(self, out, images) if hasattr(self, 'offset_head') else out

    def forward_heads(self, images):
        """15 Dec 2026 (A / B): the U-Net output plus the class logits (self.last_class_logits; channel 0 becomes
        logit(max_c sigmoid(z_c) * class_scale_c)) and / or the centreline side logits (self.last_ds_logits, 1/2, 1/4, 1/8)."""
        u4, u3, u2, u1 = unet_decoder(self.unet, images)
        out = self.unet.final_conv(u1)
        if self.centreline_ds:
            self.last_ds_logits = [h(u) for h, u in zip(self.ds_heads, (u2, u3, u4))]
        if self.node_classes:
            z = self.class_head(u1)
            self.last_class_logits = z
            s = (z.float().sigmoid() * self.class_scale.view(1, -1, 1, 1, 1)).amax(1, keepdim=True).clamp(1e-6, 1 - 1e-6)
            out = torch.cat([torch.logit(s).to(out.dtype), out[:, 1:]], 1)
        return out

    def forward_context(self, images):
        """10 Dec 2026 (T2): images (B, 2, S, S, S) = fine patch + context crop (same centre, same augmentation). Returns
        the usual output; the context stream's auxiliary centreline logit (B, 1, S, S, S, context grid) is kept in
        self.last_context_logit for the training loss."""
        if images.shape[1] != 2:
            raise ValueError(f'a context-stream model needs 2 input channels (fine patch, context crop), got {tuple(images.shape)}')
        u = unet_features(self.unet, images[:, :1])
        c = unet_features(self.context_unet, images[:, 1:2])
        self.last_context_logit = self.context_unet.final_conv(c)
        return self.unet.final_conv(torch.cat([u, context_to_fine(c)], 1))

    def pair_features(self, volume, heat, a, b):
        """Corridor + endpoint features for pairs a->b (voxels) of one patch."""
        d, t, u, w = frame(a, b)
        s = torch.linspace(-0.1, 1.1, L, device=a.device)
        o = torch.linspace(-self.radius, self.radius, S, device=a.device)
        p = (a[:, None, None, None] + s[None, :, None, None, None] * d[:, None, None, None]
             + o[None, None, :, None, None] * u[:, None, None, None] + o[None, None, None, :, None] * w[:, None, None, None])
        grid = (p / (SIZE - 1) * 2 - 1).flip(-1)
        corridor = F.grid_sample(volume[None], grid[None].reshape(1, -1, S, S, 3), align_corners=True)
        corridor = corridor.view(volume.shape[0], len(a), L, S, S).transpose(0, 1)
        ends = torch.stack([a, b], 1)
        g = (ends / (SIZE - 1) * 2 - 1).flip(-1).view(1, -1, 1, 1, 3)
        point = F.grid_sample(torch.cat([volume, heat], 0)[None], g, align_corners=True).view(volume.shape[0] + 1, len(a), 2)
        endpoint = point[:-1].permute(1, 2, 0).reshape(len(a), -1)
        return torch.cat([self.corridor(corridor).flatten(1), d.norm(dim=-1, keepdim=True) / SIZE, d / SIZE,
                          endpoint, point[-1]], -1)

    def curves(self, x, a, b):
        d, t, u, w = frame(a, b)
        local = self.geometry_head(x).view(len(a), self.m, 3) * self.radius
        interior = (a[:, None] + self.anchor[None, :, None] * d[:, None]
                    + local[..., :1] * t[:, None] + local[..., 1:2] * u[:, None] + local[..., 2:] * w[:, None])
        points = torch.cat([a[:, None], interior, b[:, None]], 1)
        if self.mode == 'chord':
            return torch.stack([a, b], 1)
        return self.basis @ points if self.mode == 'spline' else polyline(points)


@torch.no_grad()
def peaks(out, threshold, nms=None, anchors=False):
    """Heatmap local maxima in an nms^3 window (None = module NMS) with score >= threshold, highest first.
    anchors=True (3 Dec 2026, OFFSET_MODE 'graph'): (positions, scores, peak voxels) per patch, same order."""
    k = NMS if nms is None else int(nms)
    heat = out[:, :1].float().sigmoid()
    keep = (heat == F.max_pool3d(heat, k, 1, k // 2)) & (heat >= threshold)
    result = []
    for b in range(len(out)):
        idx = keep[b, 0].nonzero()
        off = out[b, 1:4].float()[:, idx[:, 0], idx[:, 1], idx[:, 2]].T
        score = heat[b, 0][keep[b, 0]]
        order = score.argsort(descending=True)
        pos = (idx.float() + off).clamp(-0.5, SIZE - 0.5)[order]
        result.append((pos, score[order], idx.float()[order]) if anchors else (pos, score[order]))
    return result


def candidate_pairs(points_mm):
    """Undirected pairs (i<j) where j is among i's 16 nearest nodes or vice versa."""
    n = len(points_mm)
    if n < 2:
        return torch.zeros(0, 2, dtype=torch.long, device=points_mm.device)
    d = torch.cdist(points_mm, points_mm)
    d.fill_diagonal_(float('inf'))
    k = min(NEIGHBOURS, n - 1)
    nn_idx = d.topk(k, largest=False).indices
    i = torch.arange(n, device=d.device)[:, None].expand(-1, k)
    pairs = torch.stack([torch.minimum(i, nn_idx), torch.maximum(i, nn_idx)], -1).reshape(-1, 2)
    return torch.unique(pairs, dim=0)


def match(pred_mm, gt_mm, tol=2.0):
    from scipy.optimize import linear_sum_assignment
    if len(pred_mm) == 0 or len(gt_mm) == 0:
        return {}
    dist = torch.cdist(pred_mm, gt_mm).cpu().numpy()
    r, c = linear_sum_assignment(np.where(dist <= tol, dist, 1e6))
    return {int(i): int(j) for i, j in zip(r, c) if dist[i, j] <= tol}


def pair_labels(pairs, mapping, gt_edges):
    links = {tuple(sorted(map(int, e))) for e in gt_edges.tolist()}
    label = [int(a) in mapping and int(b) in mapping and tuple(sorted((mapping[int(a)], mapping[int(b)]))) in links
             for a, b in pairs.tolist()]
    return torch.tensor(label, dtype=torch.float32, device=pairs.device)


def guide_for(pairs, mapping, gt_edges, guides, gt_vox):
    """Dense reference (voxels) for positive pairs, oriented from the GT node matched to a."""
    index = {tuple(sorted(map(int, e))): k for k, e in enumerate(gt_edges.tolist())}
    refs = []
    for a, b in pairs.tolist():
        g = guides[index[tuple(sorted((mapping[a], mapping[b])))]]
        start = gt_vox[mapping[a]]
        refs.append(g if (g[0] - start).norm() <= (g[-1] - start).norm() else g.flip(0))
    return torch.stack(refs) if refs else guides[:0]


def patch_terms(model, feats, heat_map, nodes_vox, gt_vox, gt_edges, guides, metric, use_pred, jitter_mm, voxel_mm):
    """Edge BCE + geometry chamfer for one patch's candidate set."""
    if use_pred:
        cand = nodes_vox
    else:
        cand = gt_vox + torch.randn_like(gt_vox) * (jitter_mm / voxel_mm)
        if CLAMP_JITTER:  # 18 Dec 2026 (audit #14), opt-in
            cand = cand.clamp(-0.5, SIZE - 0.5)
    if len(cand) < 2:
        return None
    cand_mm = cand @ metric.T
    pairs = candidate_pairs(cand_mm)
    mapping = match(cand_mm, gt_vox @ metric.T) if use_pred else {i: i for i in range(len(gt_vox))}
    labels = pair_labels(pairs, mapping, gt_edges)
    negatives = torch.nonzero(labels == 0).squeeze(-1)
    if len(negatives) > MAX_NEGATIVES:  # bound corridor memory; keep every positive
        keep = torch.cat([torch.nonzero(labels > 0).squeeze(-1), negatives[torch.randperm(len(negatives), device=negatives.device)[:MAX_NEGATIVES]]])
        pairs, labels = pairs[keep], labels[keep]
    x = model.pair_features(feats, heat_map, cand[pairs[:, 0]], cand[pairs[:, 1]])
    logits = model.edge_head(x).squeeze(-1)
    pos = labels.sum()
    edge = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=((len(labels) - pos) / pos.clamp_min(1)).clamp(max=20.0))
    geo = None
    positive = labels.bool()
    if positive.any() and model.mode != 'chord':
        pp = pairs[positive]
        curve = model.curves(x[positive], cand[pp[:, 0]], cand[pp[:, 1]])
        ref = guide_for(pp, mapping, gt_edges, guides, gt_vox)
        m = metric[None].expand(len(pp), 3, 3)
        geo = chamfer(to_mm(curve, m), to_mm(ref, m))
    return edge, geo


@torch.no_grad()
def predict(model, ds, device, node_threshold, workers, batch=8):
    """Raw per-patch predictions with all candidate edge probabilities (for threshold sweeps)."""
    model.eval()
    rows = []
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=collate)
    offset = 0
    for images, nodes, edges, geometry in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model.forward_image(images.to(device))
            decoded = decoding_output(model, images.to(device), out)  # = out unless FLIP_AVERAGE
        feats = out[:, 5:].float()
        heat = out[:, :1].float().sigmoid()
        for b, (p, score) in enumerate(peaks(decoded, node_threshold)):
            metric = geometry[b]['metric'].to(device) / SIZE
            pairs = candidate_pairs(p @ metric.T)
            probs = curves = None
            if len(pairs):
                x = model.pair_features(feats[b], heat[b], p[pairs[:, 0]], p[pairs[:, 1]])
                probs = model.edge_head(x).squeeze(-1).sigmoid().cpu().numpy()
                curves = (model.curves(x, p[pairs[:, 0]], p[pairs[:, 1]]) / SIZE).cpu().numpy()
            record = ds.records[offset + b]
            rows.append(dict(sample_id=record.sample_id, cache=str(record.graph.parent.parent / 'spline' / f'{record.sample_id}.npz'),
                             nodes=(p / SIZE).cpu().numpy(), node_scores=score.cpu().numpy(),
                             pairs=pairs.cpu().numpy(), edge_scores=probs, curves=curves))
        offset += len(images)
    model.train()
    return rows


def evaluate(rows, node_threshold, edge_threshold, geometry=True):
    from diagnose_branch_relations import match_nodes
    from ixi_query_diagnostics import edge_accounting
    from metrics.common_vessel_metrics import evaluate_common_vessels, aggregate_common_vessels
    totals = dict(node_tp=0, node_fp=0, node_fn=0, tp=0, fp=0, fn=0, missing_endpoint_edges=0, MM_fp=0, MU_fp=0, UU_fp=0,
                  beta0_error=0, beta1_error=0)
    common = []
    for r in rows:
        with np.load(r['cache']) as z:
            gt_nodes, gt_edges, metric = z['nodes'], z['edges'].reshape(-1, 2), z['metric']
            inserted = z['inserted'] if 'inserted' in z.files else None  # breaking-point anchors (loop caches)
        keep = np.nonzero(r['node_scores'] >= node_threshold)[0]
        remap = {int(k): i for i, k in enumerate(keep)}
        nodes = r['nodes'][keep]
        pairs = r['pairs'] if r['edge_scores'] is not None else np.zeros((0, 2), int)
        valid = np.isin(pairs, keep).all(1) if len(pairs) else np.zeros(0, bool)
        sub = pairs[valid]
        scores = r['edge_scores'][valid] if len(sub) else np.zeros(0)
        local = np.array([[remap[a], remap[b]] for a, b in sub], int).reshape(-1, 2)
        mapping = match_nodes(nodes @ metric.T, gt_nodes @ metric.T, 2.0)
        row, chosen, *_ = edge_accounting(np.arange(len(nodes)), local, scores, scores >= edge_threshold, mapping, gt_edges, len(gt_nodes), inserted)
        for k in totals:
            totals[k] += row[k]
        if geometry:
            sel = np.nonzero(valid)[0][chosen]
            edges = local[chosen]
            prediction = dict(nodes=nodes, edges=edges)
            if r['curves'] is not None and len(edges):
                prediction['edge_polylines'] = [np.concatenate([nodes[e[0]][None], r['curves'][s][1:-1], nodes[e[1]][None]])
                                                for s, e in zip(sel, edges)]
            common.append(evaluate_common_vessels(prediction, r['cache']))
    f1 = lambda tp, fp, fn: 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    result = dict(node_threshold=node_threshold, edge_threshold=edge_threshold,
                  node_f1=f1(totals['node_tp'], totals['node_fp'], totals['node_fn']),
                  node_precision=totals['node_tp'] / max(1, totals['node_tp'] + totals['node_fp']),
                  node_recall=totals['node_tp'] / max(1, totals['node_tp'] + totals['node_fn']),
                  edge_f1=f1(totals['tp'], totals['fp'], totals['fn']),
                  edge_precision=totals['tp'] / max(1, totals['tp'] + totals['fp']),
                  edge_recall=totals['tp'] / max(1, totals['tp'] + totals['fn']),
                  missed_edges_without_endpoint_pair=totals['missing_endpoint_edges'] / max(1, totals['fn']),
                  false_edges_MM_MU_UU=[totals['MM_fp'], totals['MU_fp'], totals['UU_fp']],
                  beta0_mae=totals['beta0_error'] / len(rows), beta1_mae=totals['beta1_error'] / len(rows), patches=len(rows))
    if geometry:
        agg = aggregate_common_vessels(common)
        result.update({k: agg[k] for k in ('common_branch_f1', 'common_curve_f1', 'common_curve_precision',
                                           'common_curve_recall', 'common_guide_distance_mm', 'common_anchor_f1')})
    return result


def select_node_threshold(rows):
    """Node F1 does not depend on edges; rows built at the lowest threshold suffice."""
    return max(NODE_THRESHOLDS, key=lambda t: evaluate(rows, t, 0.5, geometry=False)['node_f1'])


def select_edge_threshold(rows, node):
    """Rows must be built at `node` so candidates are kNN over the retained nodes."""
    return max(EDGE_THRESHOLDS, key=lambda t: evaluate(rows, node, t, geometry=False)['edge_f1'])


def warm_start(model, path, device):
    """Load every tensor whose name and shape match (U-Net, corridor CNN, ...); report the rest."""
    source = torch.load(path, map_location=device)['model']
    own = model.state_dict()
    loaded = {k: v for k, v in source.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(loaded, strict=False)
    return dict(source=str(path), loaded=len(loaded), fresh=sorted(set(own) - set(loaded)))


CURVE_KEYS = ('node_f1', 'node_precision', 'node_recall', 'edge_f1', 'edge_precision', 'edge_recall')


def curve_point(predict_fn, model, a, monitor_ds, val_ds, device, plain=lambda rows: rows):
    """One learning-curve point (--eval-every, 10 Nov 2026): thresholds chosen on the training monitor exactly as in
    final_evaluation, then node / edge scores (no geometry) on the training monitor and on the plan's validation
    monitor subset. Validation is only reported here, never used for a choice."""
    node_t = select_node_threshold(plain(predict_fn(model, monitor_ds, device, min(NODE_THRESHOLDS), a.workers, a.eval_batch)))
    train_rows = plain(predict_fn(model, monitor_ds, device, node_t, a.workers, a.eval_batch))
    edge_t = select_edge_threshold(train_rows, node_t)
    val_rows = plain(predict_fn(model, val_ds, device, node_t, a.workers, a.eval_batch))
    pick = lambda rows: {k: v for k, v in evaluate(rows, node_t, edge_t, geometry=False).items() if k in CURVE_KEYS}
    return dict(node_threshold=node_t, edge_threshold=edge_t, train_monitor=pick(train_rows), validation_monitor=pick(val_rows))


def curve_sets(a, plan):
    """Datasets for --eval-every: the training monitor and the validation monitor subset of the plan."""
    monitor, val = plan['monitor_train'], plan.get('monitor_val') or plan['val_ids'][:256]
    if a.smoke:
        monitor, val = plan['train_ids'][:4], plan['val_ids'][:4]
    return make_dataset(a.dataset, monitor, augment=False), make_dataset(a.dataset, val, augment=False)


def save_checkpoint(model, a, out_dir, step):
    """--save-every (16 Dec 2026, opt-in): intermediate checkpoint checkpoints/model-<step>.pt, same format as model.pt
    plus the step. The final model.pt is written as before."""
    every = int(getattr(a, 'save_every', 0) or 0)
    if every and step % every == 0 and step < a.updates:
        (out_dir / 'checkpoints').mkdir(exist_ok=True)
        torch.save(dict(model=model.state_dict(), args={k: str(v) for k, v in vars(a).items()}, step=step),
                   out_dir / 'checkpoints' / f'model-{step:06d}.pt')


def log_curve(out_dir, step, start, point):
    row = dict(step=step, seconds=time.time() - start, **point)
    with (out_dir / 'learning-curve.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    print('CURVE ' + json.dumps(row), flush=True)


SDF_BALANCE = False  # 9 Dec 2026 (radius v1b): set by --sdf-balance


def sdf_loss(model, out, geometry, device):
    """8 Dec 2026 (radius v1): Huber loss of the last feature channel against geometry['sdf'] (see --sdf-weight)."""
    assert out.shape[1] == 5 + model.fc, (out.shape, model.fc)
    target = torch.stack([g['sdf'] for g in geometry]).to(device)
    if not SDF_BALANCE:
        return F.smooth_l1_loss(out[:, 4 + model.fc].float(), target, beta=0.125)
    # 9 Dec 2026 (radius v1b, --sdf-balance): mean per region (inside the vessel, shell 0..+8 voxels, background at the
    # +8 clip) over the batch, then the mean of the regions present: the v1 voxel mean let 90-97% background voxels
    # dominate and the channel never learned vessel interiors (docs/research/radius_20261208.md "Is the label the limit?").
    per = F.smooth_l1_loss(out[:, 4 + model.fc].float(), target, beta=0.125, reduction='none')
    regions = [target <= 0, (target > 0) & (target < 0.999), target >= 0.999]
    return torch.stack([per[m].mean() for m in regions if m.any()]).mean()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=sorted(json.loads(PLAN.read_text())['datasets']), required=True)  # any plan entry
    p.add_argument('--mode', choices=['spline', 'polyline', 'chord'], default='spline')
    p.add_argument('--sdf-weight', type=float, default=0.0,
                   help='8 Dec 2026 (radius v1), opt-in: weight of a Huber loss (beta 1 voxel) training the LAST feature channel '
                        '(output 4 + feature channels) to the truncated signed distance to the vessel wall (clip -32..+8 voxels, '
                        '/8; data/loaders/synthetic_mri.sdf_target); use with --feature-channels 33. 0 = every earlier run')
    p.add_argument('--sdf-balance', action='store_true',
                   help='9 Dec 2026 (radius v1b), opt-in: SDF loss averaged per region (inside / shell / background) then '
                        'over regions; default = the v1 voxel mean')
    p.add_argument('--interior', type=int, default=6)
    p.add_argument('--updates', type=int, default=15000)
    p.add_argument('--warmup-gt', type=int, default=2000, help='Updates with GT-node candidates only')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--train-peak-threshold', type=float, default=0.2)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--eval-batch', type=int, default=8)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--init-from', type=Path, help='Warm start from a dense-model checkpoint (matching tensors)')
    p.add_argument('--run-name', default=None, help='Output subfolder name')
    p.add_argument('--evaluate-only', action='store_true', help='Re-evaluate the saved model.pt')
    p.add_argument('--backbone', choices=BACKBONES, default=None,
                   help='Default: unet_wide for a new run (since 12 Nov 2026), else the backbone of the run / checkpoint used. ukan: U-KAN-style deepest stages (models/ukan3d.py); ukan_mlp: same blocks with MLPs; ukan_add: additive '
                        'skips; dsc<K>: DSCNet snake-conv blocks in every stage, snake length K (models/dscnet3d.py)')
    p.add_argument('--feature-channels', type=int, default=32,
                   help='Shared feature channels F read by stage 2 (U-Net outputs 5..). 32 = all runs before 9 Nov 2026')
    p.add_argument('--seed', type=int, default=364505, help='Torch / NumPy seed; 364505 = every run before 10 Nov 2026')
    p.add_argument('--eval-every', type=int, default=0,
                   help='Write a learning-curve point (training monitor and validation monitor subset, thresholds chosen '
                        'on the training monitor) to learning-curve.jsonl every this many updates and at the end; 0 = off')
    p.add_argument('--no-augment', action='store_true',
                   help='Train without augmentation (quarter turns + image noise). Default off = augmented, as every run '
                        'before 12 Nov 2026; used for the overfit ceiling (scripts/overfit_ceiling_20261112.py)')
    p.add_argument('--flip', action='store_true',
                   help='Add random axis flips (each axis with probability 1/2) to the training augmentation; default off '
                        '= quarter turns + image noise only, as every run before 13 Nov 2026')
    p.add_argument('--intensity-aug', action='store_true',
                   help='12 Dec 2026, opt-in: mild gamma [0.85, 1.15] (p=0.5) + contrast [0.90, 1.10] (p=0.5) '
                        'on [0, 1]-clamped normalized image before subtracting foreground_mean (training only); default off')
    p.add_argument('--jitter-per-axis', action='store_true',
                   help='9 Dec 2026, opt-in: 0.5 mm GT-node jitter per voxel axis (default: first-row scalar, every earlier run)')
    p.add_argument('--sigma-radius-scale', type=float, default=0.0,
                   help='7 Dec 2026, opt-in: node-heatmap sigma = max(sigma, scale * GT radius / voxel) per node, read from '
                        'geometry["node_radius_mm"] (thick-vessel pilot caches only); 0 = off (every run before)')
    p.add_argument('--sigma', type=float, default=None,
                   help='Width (voxels) of the Gaussian node-heatmap target. Default: the value recorded for the run '
                        '(--evaluate-only) or the --init-from checkpoint, else 1.5 (every run before 13 Nov 2026)')
    p.add_argument('--nms', type=int, default=None,
                   help='Odd local-maximum window of node decoding (peaks), used in training (predicted candidates) and '
                        'evaluation. Default: recorded for the run / --init-from checkpoint, else 3 (every run before 13 Nov 2026)')
    p.add_argument('--extra-nms', type=int, nargs='*', default=[],
                   help='After the final evaluation, evaluate again at each of these windows (thresholds re-selected on '
                        'the training monitor); written to final[-v2]-nms<K>.json')
    p.add_argument('--eval-at-start', action='store_true',
                   help='With --eval-every: also write a curve point at step 0 (before the first update; checks a warm start)')
    p.add_argument('--flip-average', action='store_true',
                   help='Evaluation decoding (threshold selection, final evaluations, curve points): node heat averaged '
                        'over the 8 axis flips of the input (decoding_output). Training stays single-pass. Default off = '
                        'every run before 13 Nov 2026. Outputs are named ...-flipavg.json (eval_name)')
    add_pu_arguments(p)
    add_node_idea_arguments(p)
    a = p.parse_args()
    import node_heatmap_probe_20261030 as _NHP  # 7 Dec 2026: opt-in radius-scaled node target (default 0 = unchanged)
    _NHP.RADIUS_SIGMA = float(a.sigma_radius_scale)
    _NHP.SDF_TARGET = a.sdf_weight > 0 and not a.evaluate_only  # 8 Dec 2026 (radius v1): loader returns geometry['sdf']
    global SDF_BALANCE
    SDF_BALANCE = bool(a.sdf_balance)
    global FLIP_AVERAGE
    FLIP_AVERAGE = bool(a.flip_average)
    if a.pu_teacher and not a.evaluate_only:
        load_pu_teacher(a.pu_teacher, a.pu_c, a.pu_radius_mm, 'cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out_dir = a.output / a.dataset / (a.run_name or (a.mode + (str(a.interior) if a.mode != 'chord' else '')))
    out_dir.mkdir(parents=True, exist_ok=True)
    a.backbone = resolve_backbone(a, out_dir)
    record = resolve_heat(a, out_dir)
    configure_node_ideas(a, out_dir)
    trained_nms = record['nms'] if a.evaluate_only else a.nms  # window the model was trained with (output naming)
    plan = json.loads(PLAN.read_text())['datasets'][a.dataset]
    train_ids, val_ids, monitor = plan['train_ids'], plan['val_ids'], plan['monitor_train']
    if a.smoke:
        train_ids, val_ids, monitor = train_ids[:8], val_ids[:4], train_ids[:4]
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_ds = make_dataset(a.dataset, train_ids, augment=not a.no_augment, flip=a.flip, intensity_aug=a.intensity_aug)
    model = DenseGraph(a.mode, a.interior, backbone=a.backbone, feature_channels=a.feature_channels).to(device)
    if a.init_from and not a.evaluate_only:
        (out_dir / 'warm-start.json').write_text(json.dumps(warm_start(model, a.init_from, device), indent=1))
    if a.evaluate_only:
        state = torch.load(out_dir / 'model.pt', map_location=device)
        model.load_state_dict(state['model'])
        a.flip = a.flip or state.get('args', {}).get('flip') == 'True'  # record the run's training augmentation
        a.intensity_aug = a.intensity_aug or state.get('args', {}).get('intensity_aug') == 'True'
        final_evaluations(model, a, monitor, val_ids, device, out_dir, 'final-v2.json', trained_nms)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.updates, pct_start=0.05)
    sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=a.updates * a.batch)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=a.workers > 0)
    log = (out_dir / 'training.jsonl').open('a')
    curve_ds = curve_sets(a, plan) if a.eval_every else None
    start, step = time.time(), 0
    if a.eval_every and a.eval_at_start:
        log_curve(out_dir, 0, start, curve_point(predict, model, a, *curve_ds, device))
    for images, nodes, edges, geometry in loader:
        step += 1
        heat_t, offset_t, peak_t, line_t = targets(nodes, geometry, device, sigma=a.sigma)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            out = model.forward_image(images.to(device))
        node_loss = node_objective(model, out, heat_t, images, line_t, nodes, edges, geometry, device)
        m = peak_t.unsqueeze(1).expand_as(offset_t)
        off_loss = F.l1_loss(out[:, 1:4].float()[m], offset_t[m]) if m.any() else out.sum() * 0
        if OFFSET_MODE == 'graph':
            off_loss = off_loss + graph_offset_loss(out, nodes, edges, geometry, device, a.train_peak_threshold)
        elif OFFSET_MODE in TIP_MODES:  # 4 Dec 2026: replaces the offset term
            off_loss = tip_mode_loss(out, nodes, edges, geometry, device)
        line_loss = centreline_objective(model, out, line_t)  # default: the BCE of every earlier run (15 Dec 2026)
        feats, heat = out[:, 5:].float(), out[:, :1].float().sigmoid().detach()
        use_pred = step > a.warmup_gt
        predicted = peaks(out.detach(), a.train_peak_threshold) if use_pred else [(None, None)] * len(images)
        edge_terms, geo_terms = [], []
        for b in range(len(images)):
            metric = geometry[b]['metric'].to(device) / SIZE
            gt_vox = nodes[b].to(device) * SIZE
            for pred_mode in ([False, True] if use_pred else [False]):
                cand = predicted[b][0][:MAX_PEAKS] if pred_mode else None
                res = patch_terms(model, feats[b], heat[b], cand, gt_vox, edges[b].to(device),
                                  geometry[b]['guides'].to(device) * SIZE, metric, pred_mode, 0.5,
                                  metric.norm(dim=0) if a.jitter_per_axis else float(metric[0].norm()))  # 9 Dec: opt-in per axis
                if res is None:
                    continue
                edge_terms.append(res[0])
                if res[1] is not None:
                    geo_terms.append(res[1])
        edge_loss = torch.stack(edge_terms).mean() if edge_terms else out.sum() * 0
        geo_loss = torch.cat(geo_terms).mean() if geo_terms else out.sum() * 0
        sdf_l = sdf_loss(model, out, geometry, device) if a.sdf_weight > 0 else out.sum() * 0
        loss = NODE_WEIGHT * node_loss + off_loss + line_loss + edge_loss + geo_loss + a.sdf_weight * sdf_l
        if model.context_stream:  # 10 Dec 2026 (T2): auxiliary centreline BCE of the context stream (default path unchanged)
            ctx_l = context_aux_loss(model, geometry, device)
            loss = loss + CONTEXT_WEIGHT * ctx_l
            NODE_TERMS['context_centreline'] = float(ctx_l)
        assert torch.isfinite(loss), 'nonfinite loss'
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or a.smoke:
            row = dict(step=step, seconds=time.time() - start, node=float(node_loss), offset=float(off_loss), centerline=float(line_loss),
                       max_memory_gb=torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0.0,
                       edge=float(edge_loss), geometry_mm=float(geo_loss), sdf=float(sdf_l), predicted_candidates=use_pred, **NODE_TERMS)
            log.write(json.dumps(row) + '\n')
            log.flush()
            print('STEP ' + json.dumps(row), flush=True)
        if a.eval_every and (step % a.eval_every == 0 or step == a.updates):
            log_curve(out_dir, step, start, curve_point(predict, model, a, *curve_ds, device))
        save_checkpoint(model, a, out_dir, step)
    record_end_fixes(model, a, monitor, device, out_dir)
    torch.save(dict(model=model.state_dict(), args={k: str(v) for k, v in vars(a).items()}), out_dir / 'model.pt')
    final_evaluations(model, a, monitor, val_ids, device, out_dir, 'final.json', trained_nms)


def record_end_fixes(model, a, monitor, device, out_dir):
    """15 Dec 2026 (A / B), end of training of either stage: A calibrates the class operating points on the training
    monitor; both record the last NormMatch state. Writes end-fixes.json; no-op for default runs."""
    if not (getattr(model, 'node_classes', False) or getattr(model, 'centreline_ds', False)):
        return
    rec = dict(node_classes=bool(getattr(model, 'node_classes', False)), centreline_loss=CENTRELINE_LOSS,
               norm_match={k: dict(lam=v.lam, calls=v.calls, last=v.last) for k, v in NORM.items() if v.lam is not None})
    if getattr(model, 'node_classes', False):
        rec['calibration'] = calibrate_node_classes(model, make_dataset(a.dataset, monitor, augment=False), device, a.workers, a.eval_batch)
    (out_dir / 'end-fixes.json').write_text(json.dumps(rec, indent=1))
    print('END-FIXES ' + json.dumps({k: v for k, v in rec.items() if k != 'calibration'}), flush=True)
    if 'calibration' in rec:
        print('CLASS-CALIBRATION ' + json.dumps({k: v['threshold'] for k, v in rec['calibration']['classes'].items()}), flush=True)


def final_evaluations(model, a, monitor, val_ids, device, out_dir, base, trained_nms):
    """final_evaluation at the run's window a.nms, then at each --extra-nms window (module NMS restored after)."""
    global NMS
    for k in [a.nms] + [k for k in getattr(a, 'extra_nms', []) if k != a.nms]:
        assert k >= 1 and k % 2 == 1, 'decoding windows must be odd positive integers'
        NMS = k
        final_evaluation(model, a, monitor, val_ids, device, out_dir, name=eval_name(base, k, trained_nms, FLIP_AVERAGE))
    NMS = a.nms


def final_evaluation(model, a, monitor, val_ids, device, out_dir, name='final.json'):
    monitor_ds = make_dataset(a.dataset, monitor, augment=False)
    val_ds = make_dataset(a.dataset, val_ids, augment=False)
    node_t = select_node_threshold(predict(model, monitor_ds, device, min(NODE_THRESHOLDS), a.workers, a.eval_batch))
    train_rows = predict(model, monitor_ds, device, node_t, a.workers, a.eval_batch)
    edge_t = select_edge_threshold(train_rows, node_t)
    val_rows = predict(model, val_ds, device, node_t, a.workers, a.eval_batch)
    import pickle  # per-patch rows for paired subject-level comparisons
    (out_dir / name.replace('.json', '-validation-rows.pkl')).write_bytes(pickle.dumps(val_rows))
    fixed = predict(model, val_ds, device, 0.5, a.workers, a.eval_batch)
    result = dict(dataset=a.dataset, mode=a.mode, seed=getattr(a, 'seed', 364505), backbone=getattr(a, 'backbone', 'unet'), feature_channels=getattr(a, 'feature_channels', 32), interior=a.interior, updates=a.updates, batch=a.batch, lr=a.lr,
                  augment=not getattr(a, 'no_augment', False), flip=bool(getattr(a, 'flip', False)), sigma=float(getattr(a, 'sigma', None) or SIGMA), nms=NMS,
                  flip_average=FLIP_AVERAGE, thresholds=dict(node=node_t, edge=edge_t, policy='train monitor only; candidates = 16-NN over retained nodes'),
                  train_monitor=evaluate(train_rows, node_t, edge_t), validation=evaluate(val_rows, node_t, edge_t),
                  validation_fixed_0p5=evaluate(fixed, 0.5, 0.5))
    if getattr(model, 'context_stream', False):  # 10 Dec 2026 (T2): recorded only when on (default output unchanged)
        result.update(context_stream=True, context_factor=CONTEXT_FACTOR, context_weight=CONTEXT_WEIGHT)
    if getattr(a, 'intensity_aug', False):
        result['intensity_aug'] = True
    (out_dir / name).write_text(json.dumps(result, indent=1))
    print('FINAL ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
