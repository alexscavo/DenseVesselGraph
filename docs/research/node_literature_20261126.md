# Node detection: ideas from the literature (26 Nov 2026)

Status: notes from a literature search, all PROPOSED. Working order (user, 26 Nov): progressively, starting with
the training-patch check of idea 1. Results of each step are appended at the end.

Context: the node problem of `dense_traced_model_20261102.md` §4.14–4.18 (single seed, validation unless stated):
- junction recall low on real data (BRAVA 0.42, TopBrain CTA 0.54, IXI 0.76);
- terminal recall low everywhere (0.11–0.31); the annotation stops where the vessel goes on;
- misses are the same on training patches (not a generalisation gap);
- on BRAVA / TopBrain CTA most false peaks lie on structures the GT does not label;
- already ruled out: wider heat target, decoding variants, learned-query decoder (colleague), node-role head,
  arm-count rule.

The constraint set by the user: no threshold choice or deterministic post-hoc trick, no extra stage on top; ideas
must change what the network learns.

## 1. Unannotated vessel is "unknown", not background (best fit)

- Literature: Yang, Liang, Carin, *Object Detection as a Positive-Unlabeled Problem*, BMVC 2020
  ([arXiv 2002.04672](https://arxiv.org/abs/2002.04672)): the usual loss treats every unlabelled region as
  background, so a missing box is "a confusing learning signal"; a PU loss beats it on PASCAL VOC / COCO across
  levels of label missingness. Cell detection with Gaussian heatmap targets and partial labels
  ([arXiv 2107.09289](https://arxiv.org/pdf/2107.09289v2.pdf)): PU learning against over-detection.
- Why it fits: the focal loss pushes heat down at every unannotated junction. If many real-looking junctions in
  BRAVA / TopBrain CTA are unannotated, the network learns to hedge on junctions in general, which would explain
  weak junction heat and misses that persist on training patches.
- Change: node loss only. Voxels on vessel that the GT does not cover are down-weighted / treated as unlabelled.
  Needs a "vessel present" mask that does not come from the GT (vesselness filter, or vesselFM zero-shot, idea 4).
- Cheap check first (training patches): how many high-scoring false peaks lie on vessel by that independent mask.
  If few, drop idea 1.

## 2. Dense voting: every centreline voxel votes for its nodes

- Literature: L-CNN ([arXiv 1905.03246](https://arxiv.org/pdf/1905.03246v3.pdf)) is our design in 2D wireframe
  parsing (junction heatmap, then line verification). HAWP, CVPR 2020 ([arXiv 2003.01663](https://arxiv.org/pdf/2003.01663))
  adds a dense attraction field (every pixel near a line regresses its segment's endpoints; junctions become
  "basins"), +2.8 structural AP over L-CNN. PVNet ([arXiv 1812.11788](https://arxiv.org/pdf/1812.11788)) and
  PVN3D ([arXiv 1911.04231](https://ar5iv.labs.arxiv.org/html/1911.04231)): every pixel / point votes for a
  keypoint, robust where local evidence is weak.
- Why it fits: a junction's evidence is now one 1.5-voxel blob; with votes all its arms contribute, which targets
  the weak-heat interior nodes. Unlike the arm-count rule of §4.18 (a fixed rule), the vote vectors are learned.
- Change: extra output channels of the same U-Net (per centreline voxel, the offset to each end of its edge), target
  from the GT edges already rasterised for the centreline channel, L1 on centreline voxels; vote density joins the
  heat in node extraction.
- Variant: Sat2Graph, ECCV 2020 ([arXiv 2007.09547](https://arxiv.org/abs/2007.09547)) graph-tensor encoding,
  vertex-centred: each node voxel predicts its incident edge directions (to be checked in the paper: up to 6 slots),
  an explicit degree target for junctions. Vesselpose (a competitor) already uses per-voxel direction vectors.

## 3. Terminals: heat target that follows the annotation uncertainty (lower priority)

- Literature: Thaler et al., *Modeling Annotation Uncertainty with Gaussian Heatmaps in Landmark Localization*
  ([arXiv 2109.09533](https://arxiv.org/abs/2109.09533)): learned anisotropic Gaussian targets per landmark.
  Kokkinos, *Pushing the Boundaries of Boundary Detection using Deep Learning*
  ([arXiv 1511.07386](https://arxiv.org/pdf/1511.07386)): multiple-instance learning for positional ambiguity
  (the loss takes the best of a bag of candidate positions; for a terminal, the last millimetres along the vessel).
- Why it fits: terminal position is ambiguous along the vessel, not across it. The isotropic wider σ did not help;
  an along-vessel target is untested.
- Caveat: the GT terminal is where the annotator stopped, which the image does not fix to 2 mm; part of the
  terminal miss is an evaluation ceiling.

## 4. Better real-data features: vesselFM as stage-1 initialisation

- vesselFM, Wittmann et al., CVPR 2025 ([arXiv 2411.17386](https://arxiv.org/abs/2411.17386)): 3D vessel
  segmentation foundation model (curated real data, domain-randomised synthetic data, flow-matching samples);
  checkpoints released, Open RAIL++-M (research, non-commercial).
- Change: initialise stage 1 from its encoder. Complements the plants-pretraining pilot (E4). Not checked yet
  whether its architecture maps onto our U-Net.

## Related, no new node mechanism

- SAM-Road ([arXiv 2403.16051](https://arxiv.org/html/2403.16051v3)): our structure for roads (dense vertex
  masks + NMS, transformer edge scoring).
- TopoVST, March 2026 ([arXiv 2603.14909](https://arxiv.org/abs/2603.14909)): direction + radius prediction and
  tracking; code released.
- Mathys et al., ICLR 2025 workshop ([arXiv 2504.11858](https://arxiv.org/abs/2504.11858v1)): already in
  `journal_literature_20261104.md`.
- Circle of Willis centreline graphs ([arXiv 2510.13720](https://arxiv.org/html/2510.13720v1)): dataset + nnU-Net
  skeleton + A* baseline.

Not pursued: NeuroVascU-Net's CDA2F / MSC2F blocks ([arXiv 2511.18422](https://arxiv.org/abs/2511.18422)), discussed
26 Nov: no quantified ablation, single run, deep-layer context does not target our failure modes. ECA
([arXiv 1910.03151](https://arxiv.org/abs/1910.03151)) and full-resolution LoG features were possible cheap arms;
the user chose to skip them.

## Results

### Idea 1, check: false detections on unlabelled vessel? (DONE, 26 Nov 2026)

`scripts/pu_vessel_check_20261126.py`, launcher `cluster/jean_zay/pu_vessel_check_20261126.slurm` (smoke 813533 on
16 IXI patches, then 813534 on IXI-simp2, BRAVA-simp2, TopBrainCTA-simp2 with `afterok`). Training monitor only
(256 patches per dataset), deployed model `traced_unet_wide_long_r1111` with the adopted decoding (flip-averaged heat,
5×5×5 window, train-selected node threshold). Vessel evidence independent of the GT: Frangi vesselness of the input
image, as a within-patch percentile; "on vessel" = at least as vessel-like as 90% of the correct detections.
Decision rule fixed before running: idea 1 gets a fine-tune on a dataset if off-GT detections are ≥ 30% of the
false ones, ≥ 50% of them are on vessel, and that share is ≥ 2× the random-voxel share. Results:
`experiments/node_literature_20261126/pu_vessel_check_<entry>.json`.

Results (jobs 813533 smoke, 813534; 8 min for the three datasets). Training monitor, deployed decoding; "on vessel"
share against the vessel-likeness of 90% of the correct detections:

| Dataset (node thr.) | False detections | Off the GT graph | of which on vessel | of which at the patch face | Random voxels on vessel | Model centreline prob. at off-GT false (median) |
|---|---|---|---|---|---|---|
| IXI (0.35) | 448 | 59% (266) | 85% | 86% | 5% | 0.90–0.91 |
| BRAVA (0.25) | 1,047 | 79% (825) | 79% | 97% | 10% | 0.84–0.98 |
| TopBrain CTA (0.30) | 477 | 77% (368) | 88% | 89% | 10% | 0.75–0.90 |

- The decision rule passes on all three datasets: most false detections are off the GT graph, they are about as
  vessel-like as the correct detections, and the network's own centreline channel also calls them vessel.
- They are mostly at the patch face: a vessel the GT does not contain crosses the face, and the model places a
  boundary node there. Few are interior (36 / 26 / 39). This matches §4.14 (validation, dataset masks); here the vessel
  evidence does not come from the annotation.
- The run cannot tell whether interior unannotated junctions are rare or are suppressed by the loss (the hypothesis
  of idea 1 predicts the second).
- Coverage measure (share of the most vessel-like voxels, top ~1% of each patch, farther than 2 mm from the GT): 64%
  / 82% / 90%. Not reliable as a number: the cut is a fixed within-patch quantile, so a patch with little vessel fills
  it with non-vessel voxels. Read it only as "the GT leaves out a large part of what Frangi sees".
- Caveats: Frangi responds to any bright tube (also veins, sinuses, and in CTA bone edges); single model, single seed.
- Next step (PROPOSED, needs the user): the PU node-loss fine-tune of idea 1.

### Idea 1, design and fine-tune (DONE, 26-27 Nov 2026)

Concern (user, 26 Nov): an external vessel mask (Frangi, vesselFM) is information the competitors do not get, so a
gain would be hard to attribute. Adopted design, "mask from the model itself": the negative term of the node focal loss
is multiplied by 1 − c·p, with p the centreline probability (3×3×3 max) of a FROZEN copy of
`spline6_unet_wide_long_r1111`, computed on the same augmented batch, and only farther than 2 mm from every GT
centreline voxel. Properties:
- uses only image + GT, as every competitor; inference input unchanged;
- never adds node labels: a wrong mask only weakens negatives, a gap in p leaves the current loss;
- annotated vessels (incl. mid-vessel false peaks) stay fully supervised; teacher fixed, so no feedback loop;
- c = 1.0, radius 2 mm, set a priori (not tuned).

Code (off by default, earlier runs unchanged): `focal(..., neg_weight)` in `node_heatmap_probe_20261030.py`;
`load_pu_teacher`, `pu_negative_weight`, `--pu-teacher / --pu-c / --pu-radius-mm` in `dense_graph_20261030.py`, also
used by `dense_graph_traced_20261030.py`. Launchers `cluster/jean_zay/submit_pu_finetune_20261126.sh` and
`pu_stage2_20261126.slurm`.

Protocol: per entry (IXI-simp2, BRAVA-simp2, TopBrainCTA-simp2) two arms that differ only by `--pu-teacher`, in both
stages: stage 1 fine-tuned 6k updates from `spline6_unet_wide_long_r1111` (σ 1.5, window 3, lr 3e-4, as the 13 Nov
fine-tunes), stage 2 7.5k updates from it, evaluated with the adopted decoding (flip-averaged heat and edges, 5×5×5),
thresholds on the training monitor. Control = same fine-tune without PU (the 13 Nov control runs were deleted).
Comparison: subject-paired validation differences PU − control; expected signature of a real effect = node recall
(junctions) and edge F1 up at similar precision. Single seed first. Smoke (IXI, 200 updates): jobs 826710 / 826713
(control), 826715 / 826716 (PU).

Smoke DONE (26 Nov 22:05): all four jobs completed, outputs written. PU first batch: 1.0–1.5% of voxels get a
negative weight below 0.5 (mean weight 0.984–0.989), 83% of voxels are farther than 2 mm from the GT centreline.
Stage-2 warm start loads 93 tensors, 7 fresh (single K24 head of new runs; the deployed run had 19 fresh with its
older multi-head layout; same in both arms).

Full run DONE (submitted 26 Nov 22:10, all 12 jobs COMPLETED), job ids in `experiments/pu_finetune_20261126/jobs_full.txt`
(stage 1: 827102, 827140, 827142, 827144, 827148, 827150; stage 2 afterok: 827103, 827141, 827143, 827147, 827149,
827151). Runs `spline6_unet_wide_ft_{ctl,pu}_r1126` and `traced_unet_wide_ft_{ctl,pu}_r1126` under each entry.

### Idea 1, result: PU − control on validation (DONE, 27 Nov 2026)

`scripts/pu_finetune_compare_20261126.py`, CPU job `cluster/jean_zay/pu_finetune_compare_cpu.slurm` (835139; 835605 after
fixing the face test, which had read normalised positions as voxels: only the face / interior split changed). Saved
validation rows of the adopted decoding; subject-paired bootstrap over subjects (2000, seed 261030); single seed per arm;
26 / 8 / 5 validation subjects (IXI / BRAVA / TopBrain CTA), so BRAVA and CTA intervals understate seed and subject
variance. Outputs `experiments/pu_finetune_20261126/compare_<entry>.json`.

Train-monitor thresholds (node, edge): IXI ctl 0.30/0.80, PU 0.35/0.85; BRAVA 0.25/0.80, 0.30/0.80; CTA 0.30/0.60,
0.35/0.65. PU picks a higher node threshold on every dataset.

Shared thresholds (higher node threshold, PU's edge threshold; node numbers exact, control's edge / Branch / Curve
approximate because its rows are only filtered, not re-traced), PU − control [95% CI]:

| | IXI | BRAVA | TopBrain CTA |
|---|---|---|---|
| node F1 | −0.005 [−0.009, −0.002] | +0.000 [−0.004, +0.006] | −0.005 [−0.010, −0.001] |
| node recall / precision | +0.024 / −0.042 | +0.046 / −0.060 | +0.045 / −0.064 |
| junction recall | +0.001 [−0.001, +0.004] | +0.017 [+0.009, +0.024] | +0.009 [+0.005, +0.014] |
| terminal recall | +0.054 | +0.047 | +0.031 |
| boundary-node recall | +0.022 | +0.051 | +0.063 |
| off-GT false / patch, face | +0.56 | +1.27 | +0.91 |
| off-GT false / patch, interior | +0.18 | +0.05 | +0.11 |
| edge F1 | +0.004 | +0.012 | −0.001 |
| Curve F1 (approx.) | +0.028 | +0.057 | +0.062 |

Own thresholds (each recipe as delivered), PU − control:

| | IXI | BRAVA | TopBrain CTA |
|---|---|---|---|
| node F1 | −0.004 [−0.005, −0.002] | −0.006 [−0.009, −0.003] | −0.001 [−0.004, +0.004] |
| junction recall | −0.039 | −0.096 | −0.058 |
| edge F1 | −0.001 [−0.005, +0.004] | −0.013 [−0.020, −0.008] | −0.002 [−0.012, +0.007] |
| edge precision / recall | +0.044 / −0.034 | +0.013 / −0.026 | +0.035 / −0.027 |
| Curve F1 | −0.024 | −0.025 | −0.026 |

Node threshold sweep (exact, thresholds ≥ the higher one): PU's P/R curve is shifted to higher scores, its best node F1 is
not higher (IXI 0.778 vs 0.784, BRAVA 0.659 vs 0.658, CTA 0.588 vs 0.593).

Reading:
- PU raises node heat globally (a calibration shift along roughly the same precision-recall curve), it does not rank real
  nodes better. The extra detections are mainly where the loss was relaxed: unannotated vessel, mostly at the patch face.
- Junction recall, the target of the hypothesis, barely moves at equal thresholds (+0.001 to +0.017). The prediction of
  idea 1 (focal negatives on unannotated junctions suppress junction heat in general) is not supported; the persistent
  junction misses have another cause.
- With its own train-selected threshold the PU arm compensates the extra face detections and loses junction recall;
  node and edge F1 equal or slightly lower.
- Verdict: idea 1 in this form not adopted. Caveats: single seed, c = 1.0 and radius 2 mm a priori (not tuned), mask from
  one teacher. A larger c or a mask that also removes face negatives would only push the same calibration shift further.

### Ideas 2 and 3, design and fine-tune (DONE, 27 Nov 2026)

User, 27 Nov: test ideas 2 and 3 in parallel. Code in `scripts/dense_graph_20261030.py` (block after `add_pu_arguments`;
off by default, earlier runs unchanged), used by both stages through `node_objective` and `DenseGraph.forward_image`.
All settings fixed a priori, not tuned.
- Idea 2, `--vote`: `VoteHead` on the shared U-Net features (channels 5..37): 3×3×3 conv 32→32, GELU, 1×1 → 6 (× 8 =
  offsets in voxels to the two end nodes of the voxel's edge). Loss: order-free L1 (min over the two assignments, mean over
  coordinates, / 8) at rasterised GT centreline voxels belonging to exactly one edge, weight 1. Fusion: voxels with
  centreline probability ≥ 0.5 cast both votes (weight = that probability), trilinear splat → density; a 2-layer conv of
  log(1 + density) (last layer zero-initialised) is added to the heat logit. Votes and centreline probability are detached
  in the density. Decoding unchanged (the fused heat is the heat). `--evaluate-only` rebuilds the head from the run's
  saved args.
- Idea 3, `--terminal-bag-mm 2.0`: GT terminal = degree 1 and ≥ 1.5 voxels from every patch face (no boundary flag in the
  batch; this rule agrees with the cache flag on 97 / 89 / 98% of degree-1 nodes for IXI / BRAVA / TopBrain CTA, so on
  BRAVA ~1 in 10 boundary nodes gets a bag). Bag = guide points within 2 mm of arc length inward + end-tangent
  extrapolation up to 2 mm outward (0.25 mm steps), rounded to voxels (5–13 voxels). Loss: the terminal's exact positive
  is replaced by -(1 - p_max)^2 log p_max over the bag; bag voxels have target 0.999 (no negative penalty). Training only.
- CPU check (`scripts/checks/check_node_ideas23_20261127.py`, job 863508): guide ends = nodes exactly; perfect votes →
  loss 0, top vote-density voxels all within 1.5 voxels of a GT node; focal_bags without bags = focal; fusion output =
  raw output at initialisation.
- Smoke (IXI, 200 updates; 863924–863927) DONE: all completed; stage 2 loads the vote head (101 tensors vs 93);
  vote arm ~20% slower per update.
- Full run DONE (submitted 27 Nov ~10:00, all 12 jobs COMPLETED; comparisons 879189 / 879190), protocol as idea 1, control = `*_ft_ctl_r1126` (same recipe, seed and code path
  with both flags off): runs `{spline6,traced}_unet_wide_ft_{vote,bag}_r1127`, job ids in
  `experiments/node_ideas_20261127/jobs_full.txt`. Comparison: `pu_finetune_compare_20261126.py --arm-run ... --arm-tag
  {vote,bag}` → `experiments/node_ideas_20261127/compare_<tag>_<entry>.json`.
- Expected signatures: vote → junction recall up at equal precision (shared-threshold table, best F1 of the sweep);
  bag → terminal recall up without the face false detections rising.

### Ideas 2 and 3, result: arm − control on validation (DONE, 27 Nov 2026)

Same analysis as idea 1 (`compare_{vote,bag}_<entry>.json`); single seed per arm, 26 / 8 / 5 validation subjects. "Shared"
= higher node threshold and the arm's edge threshold; for BRAVA (both ideas) and TopBrain CTA (bag) the arms selected the
control's node threshold, so shared = own there. Values: arm − control at shared thresholds [95% CI]; node numbers exact.

| | IXI vote | BRAVA vote | CTA vote | IXI bag | BRAVA bag | CTA bag |
|---|---|---|---|---|---|---|
| node F1 | −0.001 [−0.002, +0.001] | −0.000 [−0.002, +0.001] | +0.002 [−0.003, +0.006] | −0.005 [−0.008, −0.002] | −0.002 [−0.003, −0.000] | −0.010 [−0.014, −0.006] |
| node precision | +0.000 | +0.003 | +0.004 | −0.039 | −0.012 | −0.035 |
| junction recall | −0.003 | −0.013 | −0.006 | +0.009 | +0.012 | +0.031 |
| terminal recall | −0.004 | −0.004 | +0.003 | +0.088 [+0.074, +0.102] | +0.013 [+0.006, +0.020] | +0.046 [+0.030, +0.066] |
| false / patch on GT centreline | −0.01 | −0.04 | −0.04 | +0.31 | +0.10 | +0.20 |
| false / patch off-GT interior | −0.00 | −0.03 | −0.05 | +0.32 | +0.06 | +0.34 |
| edge F1 | −0.003 | −0.002 | +0.001 | −0.002 | −0.001 | −0.007 |
| best node F1 of the sweep (arm vs ctl) | 0.775 / 0.776 | 0.664 / 0.665 | 0.586 / 0.588 | 0.772 / 0.776 | 0.663 / 0.665 | 0.585 / 0.588 |

Own thresholds: vote IXI picked 0.35 / 0.85 (control 0.30 / 0.80) with node outputs identical at equal thresholds, so its
own-threshold differences (node precision +0.056, recall −0.045, terminal recall −0.110, Curve F1 −0.035) are the
train-monitor threshold rule jumping one 0.05 grid step, not a model effect. This sizes the selection noise of the
own-threshold comparisons in general (also for idea 1).

Reading:
- Idea 2 (vote): node detection is unchanged at equal thresholds on all three datasets (all node differences ≤ 0.013).
  The learned fusion is not off: estimated from a uniform-density input, its last layer adds up to +0.4–0.7 logit at high
  vote density on IXI and +1.0–1.4 on TopBrain CTA (≈ 0 on BRAVA). So the network uses the votes, but the votes carry
  no node evidence the heat did not already have; the junctions it misses are not ones the arms' votes recover.
- Idea 3 (bag): terminal recall rises (IXI +0.088, CTA +0.046, BRAVA +0.013), junction recall slightly too, but the
  extra peaks come with as many false ones along vessels (on the GT centreline and off-GT interior), so node F1 is
  slightly lower and the best F1 of the sweep is not higher. The bag lets the heat spread along the vessel near the end;
  some of the spread becomes separate peaks beyond the 2 mm matching radius.
- Verdict: neither adopted in this form. With idea 1, three node-loss / evidence changes on the same recipe all move
  the operating point along the same precision-recall curve without raising it.
- Caveats: single seed; settings a priori; BRAVA bag includes ~1 in 10 boundary nodes (face rule).
