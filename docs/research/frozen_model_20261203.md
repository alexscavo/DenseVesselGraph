# Frozen model and decoder for whole-volume results (3 Dec 2026)

Status: FROZEN (user, 3 Dec 2026 evening: "Do both points 1 and 2", point 1 = "freeze the model: the adopted models plus
fuse-and-decode"). From here on, nothing in this file is tuned on validation volumes. The locked test evaluation runs
this configuration unchanged, and only with the user's go-ahead.

**Superseded for training (16 Dec 2026).** The recipe was re-locked on 12 Dec (isotropic resampling, radius-scaled
sigma, radius head, bidirectional edge scoring; `scale_normalisation_20261209.md`, "Locked Unified Within-Dataset
Recipe"), and the reference models are now `IXI-t1-iso0469/traced_unet_wide_t1_iso_sig_r1211` and
`PARSE-t2pilot/traced_unet_wide_t2_sig_r1210`. The current recipe, its changes since this file, and the planned tuning
are in `hyperparameters_inventory_20261210.md`, section 0 and sections 6-7. This file keeps the 3 Dec models and the
decoder description, which is unchanged except for `--bidirectional-edges`. **The STORE copies listed below
(`frozen_models_20261203/`) were removed on 16 Dec (user: replace them with the new ones)**; the current reference
models are in `/lustre/fsstor/projects/rech/vnc/upz25mj/reference_models_20261216/` (README, SHA256SUMS). The 3 Dec runs
remain only on SCRATCH, which purges.

Shorthand:
- **fuse-and-decode** = Direction 1, traced-only. The window outputs are Gaussian-averaged into whole-volume maps, then
  decoded once (`parse_dvg_20261128.md`, "Fuse-and-decode … ADOPTED").
- **2 mm cleaning** = `simplify` at the scorer's 2 mm scale.

## Frozen per dataset

| | PARSE (CT pulmonary arteries) | IXI (brain TOF-MRA) |
|---|---|---|
| plan entry | PARSE-simp2 | IXI-simp2 |
| run (stage 2; contains the whole network) | `traced_unet_wide_long_r1128` | `traced_unet_wide_long_r1111` |
| checkpoint sha256 | 9e3c7b4b89bb3487ca580880445052c2f8ae28bd8232db983df68af5ab246c17 | 60eb2b97686dbfb8a06785b0f4280894e19b502bd3edb6b502e402eee4df8bc3 |
| node / edge threshold (chosen on 24 training volumes) | 0.20 / 0.70 | 0.30 / 0.80 |
| selection file | `experiments/parse_dvg_20261123/select_d1_traced_20261202.json` | `experiments/ixi_fuse_decode_20261203/select_fd_ixi_20261203.json` |
| validation edge F1 (8 / 26 volumes; for reference, not for tuning) | 0.316 | 0.469 |

- Working copies: `$SCRATCH/experiments/gnbm/dense_graph_20261030/<entry>/<run>/`. SCRATCH purges untouched files.
- Safe copies on STORE, `/lustre/fsstor/projects/rech/vnc/upz25mj/frozen_models_20261203/`:
  - `<entry>/<run>/{model.pt, final.json, warm-start.json}`;
  - `selection/` (the two selection files);
  - `DenseVesselGraph-code-20261203.tar.gz`, a code snapshot;
  - `uncommitted-vs-104f778.diff.gz`;
  - `SHA256SUMS`. The copies' hashes equal the originals.

## Frozen decoder (fuse-and-decode)

1. `scripts/direction1_volume_decode_20261202.py <entry> <run> --split … --node-thresholds …`; GPU launcher
   `cluster/jean_zay/direction1_gpu.slurm`.
   - Overlap grid of 64³ windows (`predict_volume_grid_20261112.grid_starts`, 'overlap').
   - Window outputs Gaussian-averaged (sigma 8 voxels).
   - Node heat averaged over the 8 axis flips.
   - Nodes = NMS-5 peaks of the averaged heat ≥ node threshold, plus the averaged offset.
   - Candidate pairs from geodesic regions on the averaged centreline map (≥ 0.5, `SEED_RADIUS` 2), scored by the frozen
     edge and geometry heads. Candidates with P(edge) ≥ 0.05 are saved.
2. `stitch_select_20261202.graph_d1(…, traced_only=True)`: keep traced pairs with P(edge) ≥ edge threshold, then the
   2 mm cleaning.
3. Scorer: `stitch_volume_20261112.score`. Node one-to-one matching within 2 mm; an edge is correct when both ends
   are matched and the matched GT nodes are joined.
4. Thresholds were chosen by `stitch_select_20261202.py` (`cluster/jean_zay/stitch_select_cpu.slurm`, `--arm d1_traced`)
   on the 24 training volumes listed in each selection file.

The 3 Dec experimental options all stay at their defaults, i.e. off, which is the frozen behaviour:
- `--offset-mode ball`, no `--offset-head`, `MODE['bridge'] = False`;
- `--exit-nodes keep`, no `--vote`, no `--terminal-bag-mm`.

They were checked to leave the default path unchanged (`scripts/checks/check_graph_offsets_20261203.py`).

## Operating-point rule (user decision, 4 Dec 2026)

"keep maximize edge F1 and report the edge_t ∈ [0.50, 0.90] sensitivity curve already planned in
journal_plan_20261104.md:228-231, rather than changing the headline operating point".

- The headline operating point stays the edge-F1 maximum on the 24 training volumes: PARSE 0.20 / 0.70, IXI 0.30 / 0.80.
- On IXI training volumes, edge F1 is nearly flat across edge thresholds 0.50-0.85 (0.508-0.520 at node 0.30), while the
  drawn-length recall moves from 0.754 to 0.631. The paper reports this trade-off as a descriptive sensitivity curve
  (edge threshold 0.50-0.90 at the frozen node threshold), not as a second operating point.
- **Computed 4 Dec (descriptive):**
  - script `scripts/edge_threshold_sensitivity_20261204.py` (CPU job 1261304);
  - data `experiments/parse_dvg_20261123/edge_threshold_sensitivity_20261204.json`;
  - figure `experiments/parse_dvg_20261123/edge_threshold_sensitivity_20261204.png`
    (`scripts/plot_edge_threshold_sensitivity_20261204.py`).
  - Validation values at the frozen points reproduce the headline numbers (PARSE 0.316, IXI 0.469).

## Training curves of the frozen runs (4 Dec 2026; user asked for training and validation loss curves)

- Figures: `experiments/parse_dvg_20261123/training_loss_curves_20261204.png` and
  `experiments/parse_dvg_20261123/learning_curves_20261204.png` (`scripts/plot_training_curves_20261204.py`).
- **What was logged:**
  - `training.jsonl`: the training loss terms of one batch every 100 updates. Stage 2 has no offset term logged.
  - `learning-curve.jsonl`: patch-level node / edge F1 on the training monitor and the validation monitor, at
    stage 1 every 10k updates and stage 2 every 1.5k, with thresholds re-chosen on the training monitor at each point.
  - **Validation loss was never logged, and only the final checkpoint was kept.** A validation-loss curve cannot be
    reconstructed for these runs.
- Training loss: every logged term falls over stage 1. The stage-2 edge and geometry losses start higher because stage 2
  scores a different candidate set (traced pairs instead of 16-NN pairs).
- Patch-level edge F1, training monitor / validation monitor:

  | | 10k | 20k | 30k | 40k | 50k | 60k (end of stage 1) | stage 2 final |
  |---|---|---|---|---|---|---|---|
  | PARSE | 0.231 / 0.167 | 0.331 / 0.249 | 0.351 / 0.295 | 0.427 / 0.310 | 0.524 / 0.310 | 0.501 / 0.287 | 0.378 / 0.289 |
  | IXI | 0.472 / 0.411 | 0.527 / 0.471 | 0.562 / 0.471 | 0.589 / 0.476 | 0.613 / 0.476 | 0.623 / 0.482 | 0.566 / 0.509 |

- The thresholds differ between points, e.g. PARSE stage 2 at 6k is 0.25 / 0.80 and at 7.5k is 0.30 / 0.80. Single seed.

## Code

- Git HEAD 104f77814e0406c7b1f0c4895accf49da7904b80, plus 139 uncommitted or untracked files. Nothing has been
  committed: the user commits only on request.
- The snapshot tar and the diff above are the record.

## Before the locked test evaluation

- `direction1_volume_decode_20261202.py` accepts only `--split val|train`. A `test` split must be added. That is a
  data-selection change only, with no decoding change, and is done only with the user's go-ahead.
- The test set is PARSE's 20 locked volumes, compared with Trexplorer Super's saved test predictions (r2) under the same
  scorer. IXI's test split is also unused so far.
- Other datasets of the paper (BRAVA, TopBrain CTA, …) are not frozen here yet. They get the same recipe:
  fuse-and-decode with the dataset's adopted model, thresholds on training volumes. That is step 3 of the plan.

## Evaluation design (user decision, 4 Dec 2026, from a parallel session)

User: "I want to keep what my model predicts without merging or doing anything, independently to who I compare to.
The point is that I want to have the GT centrelines as GT for trexplorer-like models, the sparse graph for the other
family as GT to compare to and the input raw image. This should be how all the datasets that we're going to use should
be like".

- **Predicted graphs are never degree-2 merged** (protect convention). This supersedes the "contract in Table 1"
  proposal.
- **Every dataset is a triplet:** raw image, dense GT centrelines, sparse GT graph.
  - **Graph track:** node / edge F1 against the sparse GT, vs methods that predict explicit nodes and edges.
  - **Centreline track:** centreline metrics against the dense GT, vs trackers / segmentation pipelines. Our splines are
    sampled along arc length.
- **To verify per dataset:** that the sparse GT is derived from the same dense centrelines the tracker-family baselines
  use. The other session's table asserting this for every dataset is not checked.
- **Open (user undecided):** whether the 2 mm cleaning (`simplify`) stays on predicted graphs. User: "removing a super
  short edge or 2 almost overlapping nodes is different from removing ALL the degree-2 nodes … I wanted to avoid post-
  processing as much as possible … if there are reasons to maintain everything that gets predicted we do it".
  **Measured (DONE, job 1270272, `scripts/degree2_convention_20261204.py --compare cleaning`,
  `experiments/parse_dvg_20261123/cleaning_compare_20261204.json`).** Both arms keep every predicted node
  (`protect`); points are chosen on training, and both arms pick the frozen point.
  - What the cleaning does at the frozen point (validation): since every predicted node is protected, it never
    deletes spurs or merges junctions. It removes isolated (degree-0) predicted nodes: PARSE 2,431 of 9,853 raw
    nodes (25%, 8 volumes); IXI 779 of 5,466 (14%, 26 volumes). Beyond that it makes only `junction_to_boundary`
    moves: PARSE 41, IXI 17.
  - Validation, raw − clean (paired over volumes, bootstrap 2000):

    | | PARSE (n = 8) | IXI (n = 26) |
    |---|---|---|
    | edge F1 | −0.0067 [−0.0102, −0.0030], raw higher 1/8 | −0.0012 [−0.0029, +0.0007], 2/26 |
    | node F1 | +0.0094 [−0.0069, +0.0219], 5/8 | +0.0154 [+0.0081, +0.0234], 21/26 |
    | edge precision | −0.0094 [−0.0133, −0.0049] | −0.0025 [−0.0047, −0.0004] |
    | edge recall | −0.0051 [−0.0082, −0.0019] | −0.0004 [−0.0019, +0.0013] |
    | abs β1 error | 0 | 0 |

    Clean vs raw edge F1: PARSE 0.3159 vs 0.3091; IXI 0.4694 vs 0.4682.
  - Not measured: why the raw arm loses matched edges. Removing isolated nodes does not change the edge set. Untested
    hypothesis: under one-to-one Hungarian matching an isolated predicted node can take a GT node away from an
    edge's endpoint; the 41/17 `junction_to_boundary` moves are the other candidate.
  - Decision: pending (user).

## Review findings to resolve before the locked test (pasted review, 4 Dec; each verified in the code)

1. **Node convention (fairness).** `graph_d1` adds every predicted node as a protected stitcher boundary
   (`stitch_select_20261202.py` graph_d1, `boundary=True`).
   - Degree-2 predicted nodes are therefore kept, and in `simplify` spurs ending on them are never deleted and close
     junctions never merge at the midpoint (`simplify_graph_caches_20261110.py`).
   - The volume GT (`volume_gt_dense`, no protection) and Trexplorer's graph (`parse_volume_edges_20261130.tree_volume`,
     protection only for degree != 2) keep only nodes of degree != 2.
   - Validation counts (`d1_node_errors_*_20261203.json`): PARSE 1,490 of 7,381 predicted nodes have degree 2 (860
     matched, 630 not); IXI 1,181 of 4,670 (881 matched, 300 not).
   - Curve F1, Branch F1 and APLS already use degree != 2.
   - **Check DONE** (4 Dec; `scripts/degree2_convention_20261204.py`, CPU job 1263081; output
     `experiments/parse_dvg_20261123/degree2_convention_20261204.json`). The protect rows reproduce the frozen numbers.
     Thresholds chosen on the 24 training volumes per convention; validation paired over volumes:

     | | PARSE | IXI |
     |---|---|---|
     | protect (current): chosen point, val edge F1 | 0.20 / 0.70, 0.316 | 0.30 / 0.80, 0.469 |
     | contract (degree != 2, as GT / Trexplorer): chosen point, val edge F1 | 0.20 / 0.50, 0.272 | 0.25 / 0.50, 0.380 |
     | contract - protect, edge F1 | -0.044 [-0.058, -0.026], 1/8 | -0.089 [-0.099, -0.079], 0/26 |
     | contract - protect, node F1 | -0.040 [-0.055, -0.023] | -0.053 [-0.062, -0.045] |
     | contract - protect, \|β₁\| error | +9.0 [+7.0, +11.5] | -8.0 [-11.2, -4.4] |
     | contract at the frozen point, val edge F1 | 0.243 | 0.337 |

     - Under the GT / baseline node convention, our node and edge F1 are substantially lower.
     - Every node / edge F1 reported so far (fuse-and-decode and the per-patch stitched pipelines) used the protect
       convention. Comparisons with graphs built under degree != 2 (Trexplorer) were therefore not on one convention
       for node / edge F1. Curve F1, Branch F1 and APLS already use degree != 2.
     - Not yet re-measured under contract: the fuse-and-decode vs current-pipeline gain, and the Trexplorer comparison.
     - Decision pending (user): the convention for the paper; if contract, thresholds re-chosen on training under it.
2. **Centreline gaps on BRAVA / TopBrain CTA.** With GT nodes, real centreline-mask gaps remain on BRAVA (30%) and
   TopBrain CTA (62%) (`dense_traced_model_20261102.md` §4.15). Traced-only volume decoding has not been run there.
3. **Topology guard.** `stitch_select_20261202.py` (chosen = max edge F1, then node F1) has no |β₀| / |β₁| guard.
   Journal plan V4 specifies one; the 2 Dec rule says "loops and pieces are guards" without a quantitative form.
   Needs a definition (user).
4. **Edge test-time augmentation.** Fuse-and-decode scores edges single-pass (`T.FLIP_AVERAGE_EDGES = False`), while
   the per-patch rows used 8-flip edge averaging. Disclose, or control.
5. **APLS snap tolerance.** `SNAP_MM = 1.0` mm, vs 2 mm node matching and 1.5 mm centreline. Convention to choose
   (user).

## Training-recipe review (pasted, 4 Dec): what was verified

- **Learning-curve table: VERIFIED** for the from-scratch runs (3D `*_unet_wide_long_r1111`, 2D `*_unet_wide_r1116`).
  - Validation edge F1 peaks early and declines by the final step:
    - TopBrain CTA stage 1: 0.245 at 10k → 0.226;
    - TopBrain CTA stage 2: 0.281 at 1.5k → 0.267;
    - AV-WIDE: 0.149 at 5.8k → 0.133;
    - AV-DRIVE: 0.148 at 1.6k → 0.114;
    - RETA: 0.283 at 9.6k → 0.269;
    - REAVER: 0.512 at 1.6k → 0.483.
  - BRAVA is still rising at 60k (validation edge F1 0.319 stage 1, 0.331 stage 2; training node F1 0.620 vs
    validation 0.622).
  - Final train / validation edge F1 gaps: 0.06 (BRAVA) to 0.73 (AV-DRIVE).
- **Thresholds co-move with the late drops (VERIFIED as a coincidence, cause not proven: no intermediate checkpoints).**
  - PARSE stage 2, 6k → 7.5k: the node threshold chosen on the training monitor moves 0.25 → 0.30. Validation node
    recall 0.530 → 0.441, precision 0.582 → 0.671, edge F1 0.318 → 0.289.
  - PARSE stage 1, 50k → 60k: the edge threshold moves 0.80 → 0.85. Validation edge recall 0.250 → 0.227, node
    recall / precision nearly unchanged.
- **Stage-1 heads discarded: VERIFIED.** The stage-2 warm start loads 93 tensors. `edge_head`, the geometry `heads` and
  the spline bases are fresh; the corridor CNN is carried over.
- **Edge head:** Linear(6982, 256) (1.79M parameters), no dropout, AdamW weight decay 1e-4. One-cycle LR over the fixed
  horizon; only the final step is saved. Both verified in the code.
- **Empty PARSE training patches:** 1,221 of 4,096 have no GT node (the review said 1,024).
- **Not verified (hypotheses):** that the edge head memorises, and that the unfrozen backbone degrades the stage-1 node
  heat in stage 2.
- **Implication:** the fixed-horizon, last-step recipe is not uniformly right: it is early on some datasets and late on
  others. Choosing the checkpoint and thresholds on held-out training subjects is the rule-compliant fix. The frozen
  PARSE / IXI models stay as they are unless the user decides to revise the recipe for every dataset.

## Optional additions after the freeze (not essential)

- **B, recall-oriented deep-supervised centreline loss** (`--centreline-loss tversky_ds`; OPTIONAL, kept 15 Dec 2026).
  - The user's words: "keep it, but flag it as optional or somehow so that we know that is not essential".
  - Result: single seed, with the pre-registered verdict "better" on IXI (thin-node recall on the 2 mm GT +0.009
    [+0.002, +0.017]) and on PARSE (Edge F1 +0.017 [+0.006, +0.029]).
  - Cost: +2-9% training time and no inference cost.
  - It does not address the missing vessel ends, and it is off by default: the locked recipe is unchanged without the
    flag. Details: `end_fixes_20261215.md`.

## Considered and not chosen

- **Fine-tuned control `traced_unet_wide_ft_ctl_r1203`** (13,500 more updates, same recipe):
  - PARSE: validation +0.004 [+0.002, +0.006] (7/8);
  - IXI: +0.007 [+0.003, +0.011] (21/26), about twice the run-to-run noise.
  - Not chosen: the frozen models were decided first and keep the clean recipe. Choosing between them would have to
    rest on training volumes, not on these validation numbers.
- **Every 3 Dec vessel-end change.** Window exits ignored; mechanical extension; long-range offsets with and without a
  dedicated head. None adopted; see `parse_dvg_20261128.md`.
