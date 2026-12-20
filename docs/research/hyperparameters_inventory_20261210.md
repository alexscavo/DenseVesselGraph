# Hyperparameter inventory of the frozen dense vessel-graph recipe (10 Dec 2026)

Status: DONE (read-only inventory; nothing trained or re-run for it). For the first journal paper.
**Updated 16 Dec 2026:** current locked recipe, status changes since 10 Dec, the tuning procedure and the order of work
(sections 0, 6 and 7). The tables of sections 1-5 are the 10 Dec reading of the 3 Dec frozen models; where a row has
changed since, section 0 says so and takes precedence.

**Frozen recipe of 3 Dec** (`frozen_model_20261203.md`; superseded, see section 0):
- **PARSE:** stage 1 `spline6_unet_wide_long_r1128`, then stage 2 `traced_unet_wide_long_r1128`.
- **IXI:** stage 1 `spline6_unet_wide_long_r1111`, then stage 2 `traced_unet_wide_long_r1111`.
- **Decoding:** both are decoded by **fuse-and-decode**. The window outputs are Gaussian-averaged into whole-volume maps, then
  decoded once, traced pairs only, followed by the 2 mm cleaning.

## 0. Current locked recipe (16 Dec 2026) and what changed since 10 Dec

Source of the lock: `scale_normalisation_20261209.md`, "Locked Unified Within-Dataset Recipe (ADOPTED 12 Dec 2026)";
launcher `cluster/jean_zay/option_a_20261213.sh`. Architecture frozen 15 Dec (`node_recall_step0_20261215.md`,
Decision). Everything single seed (364505).

| Component | Current setting |
|---|---|
| Resampling | isotropic `s_fine = max(finest native axis, direct p50 radius / 2)`, single scale 1.0x (IXI 0.469 mm, PARSE 0.500, BRAVA 0.619, TopBrain CTA 0.484, TopBrain MRA 0.332, SyntheticMRI 1.0) |
| Normalisation | CT fixed HU window (PARSE -1000..700, TopBrain CTA -100..400); nonzero-MAD on skull-stripped MRA (BRAVA, TopBrain MRA); legacy MAD clip on SyntheticMRI and IXI |
| Data | 64^3 patches, stride <= 40, 4,096 training patches per dataset, 2 mm simplified GT with radii |
| Augmentation | quarter turns + Gaussian noise; no flips, no intensity augmentation, no multi-scale (those only for transfer / pretraining) |
| Stage 1 | `unet_wide`, F = 32; 60k updates, batch 8, AdamW lr 1e-3 wd 1e-4, OneCycle (pct 0.05), GT warm-up 2k, sigma 1.5 with `--sigma-radius-scale 0.5`, NMS 3, BCE centreline (pos_weight 5) |
| Stage 2 | 7.5k updates, lr 3e-4, warm-up 0, offset radius 1.75, K24 + compression 0.5 + arc penalty 0.1, `--sigma-radius-scale 0.5`, radius head `--radius-controls 6 --radius-weight 1.0`, training peaks >= 0.2 |
| Decoding | fuse-and-decode: overlap grid, Gaussian sigma 8, 8-flip node heat, NMS 5, TAU 0.5, seed ball 2, traced only, `--bidirectional-edges`, `--save-radius`, 2 mm cleaning with every predicted node protected; edge scores single pass (`direction1_volume_decode_20261202.py:540`) |
| Operating point | argmax Edge F1 (ties by Node F1), no topology tie-breaker; in practice IXI on train16, PARSE on val8 (see section 7, P3) |
| Optional, off | B = `--centreline-loss tversky_ds` (`end_fixes_20261215.md`) |

Reference runs (the "ctl" of every test since 12 Dec): IXI `IXI-t1-iso0469/{spline6,traced}_unet_wide_t1_iso_sig_r1211`
(0.25 / 0.85, val26 Edge F1 0.4685); PARSE `PARSE-t2pilot/{spline6,traced}_unet_wide_t2_sig_r1210` (0.20 / 0.50, gate15
Edge F1 0.3656, val8 0.3223). Cost per full pipeline (stage 1 + stage 2 + decode): about 6 GPU-hours on each (IXI
3.9 + 1.8 + 0.25 h; PARSE 3.1 + 1.2 + 1.6 h). STORE copy (DONE 16 Dec, verified): `/lustre/fsstor/projects/rech/vnc/upz25mj/reference_models_20261216/`; it replaced the 3 Dec models.

Rows whose status changed since 10 Dec:

| Row (section) | 10 Dec | Now | Evidence |
|---|---|---|---|
| Voxel spacing, IXI (1) | native 0.469 x 0.469 x 0.8 mm | isotropic 0.469 mm; TESTED, adopted | T1, `scale_normalisation_20261209.md` |
| Normalisation (1) | per dataset | per-modality rule above; adopted | T4 v2 + BRAVA audit, same doc |
| Zoom / multi-scale augmentation (1) | NO | TESTED: off within-dataset, on only for transfer | Track A Option A, same doc |
| Patch size / context (1, shortlist 10) | INHERITED | T2 context stream TESTED, closed (not adopted); 96^3 still untested | same doc, 11 Dec |
| Heat target sigma (3, shortlist 3) | PARTLY | radius-scaled 0.5 TESTED from scratch at full budget, adopted 11 Dec; scales 0.25 / 0.75 untested | T2 2x2, same doc |
| Radius head (new, 2) | - | K_r = 6 log-radius spline, weight 1.0; adopted 10 Dec | `radius_20261208.md` |
| Stage-1 tracing, stage-1 K24, no stage-1 geometry head (2) | NO / PARTLY | TESTED on IXI only (PARTLY), none adopted | A1-A3, `stage1_ablations_20261214.md` |
| Training candidates, traced only (3, shortlist 5) | PARTLY | TESTED on IXI (A4): no Edge F1 change, Curve F1 -0.034; closed | A4, same doc |
| Peak threshold in training (3) | NO | 0.10 vs 0.20 TESTED on IXI and PARSE: no detectable difference; keep 0.2 | C, `train_candidates_20261216.md` |
| Node-loss alternatives (3) | TESTED | + per-class heat (A) not adopted | `end_fixes_20261215.md` |
| Centreline loss (3) | BCE, NO | BCE kept; B (Tversky + deep supervision) better on both, kept OPTIONAL | same doc |
| Bidirectional edge scoring (new, 4) | - | ADOPTED 12 Dec | `scale_normalisation_20261209.md`, Refinement #1 |
| Selection criterion / topology guard (4) | user decision | decided: plain argmax Edge F1, tie-breaker NOT ADOPTED | Refinement #4, same doc |
| Node convention, 2 mm cleaning (4) | user decision | protect + cleaning, part of the 12 Dec lock (user 4 Dec: predicted graphs never degree-2 merged) | `frozen_model_20261203.md`, Evaluation design |
| Edge-score flip averaging in fuse-and-decode (4, shortlist 8) | PARTLY | unchanged: still off | `direction1_volume_decode_20261202.py:540` |

Shortlist after these changes: items 3 and 5 are closed, item 10 is reduced to 96^3 windows (expensive, not planned).
Still open, never varied: 1 data amount, 2 length / checkpoints, 4 learning rate / weight decay / edge-head
regularisation, 6 corridor, 7 TAU / seed ball, 8 decoding fusion and edge flips, 9 loss weights.

Values below were read from:
- the run folders `$SCRATCH/experiments/gnbm/dense_graph_20261030/<entry>/<run>/`, i.e. `final.json`, `warm-start.json`
  and the `args` saved in `model.pt`;
- the selection files;
- the code at the line cited.

Shorthand:
- **F** = the 32 shared U-Net feature channels read by stage 2.
- **TAU** = the centreline-probability threshold that defines the tracing domain.
- **§x.y** = a section of `dense_traced_model_20261102.md`.
- **parse_dvg** = `parse_dvg_20261128.md`.
- **frozen doc** = `frozen_model_20261203.md`.

**Status codes** (every comparison in this project is single seed; that is not repeated in each row):
- **TESTED**: compared against at least one alternative value on ≥ 2 datasets, at the recipe's budget or with the trained
  model unchanged. The doc section and the outcome are cited.
- **PARTLY**: compared, but on one dataset only, at a short fine-tune budget, on an earlier recipe or pipeline
  (U-Net 15k, original GT, per-patch decoding), or only on / off with other values never tried.
- **SELECTED**: chosen by a fixed rule on training data (thresholds).
- **INHERITED**: taken from prior work, from a library default or from the evaluation protocol, and never compared here.
- **NO**: a default that was never compared.
- **UNKNOWN**: the origin could not be established.

**Recommendation codes:** *tune* = worth a matched experiment; *keep* = evidence or protocol supports the value;
*low* = low priority.

## 1. Data

| Name | Component | Current value | Where set | Selected / tested? | Recommendation |
|---|---|---|---|---|---|
| Patch size | cache, model | 64³ voxels (PARSE 32 mm; IXI 30 × 30 × 51 mm) | `generate_synthetic_mri_dataset.py:745` `--patch-size`; `dense_graph_20261030.py:38` `SIZE` | INHERITED (SyntheticMRI / RelationFormer caches). Only related evidence: frozen PARSE model on volumes resampled to 1 mm (64 mm window), inference only; thick-vessel map 17% → 49%, thin vessels collapse (parse_dvg "Thick vessels", test 2) | tune (via context stream T2 of `scale_normalisation_20261209.md`, or 96³): thick vessels and vessel ends are limited by the window |
| Grid stride of training patches | cache | maximum stride 40 voxels (overlap ≈ 24) | `generation_config.json` `maximum_stride`; generator default `generate_synthetic_mri_dataset.py:747` | INHERITED (generator default) | low: only decides which crops exist (inference grid: §4 below) |
| Empty-patch fraction | selection | PARSE 25%: 1,024 of 4,096 training patches have no artery; 1,221 have no GT node after the 2 mm simplification. IXI 0%: only grid positions with a GT graph are listed | `parse_dvg_selection_20261123.py:79` `--empty-fraction 0.25`; plan entry `PARSE-simp2` | NO ("the recommended default of 23 Nov", parse_dvg "Data") | tune (PARSE): 25–27% of fuse-and-decode false-positive length lies on bright tubes away from the annotation (parse_dvg "Where Direction 1 still breaks") |
| Number of training patches | plan | 4,096 per dataset, fixed hash rank (seed 364505). PARSE: 3,072 of 54,521 artery and 1,024 of 246,631 empty grid patches. IXI: 4,096 of the 10,000 listed | `experiments/multidataset_continuous/plan.json` `train_ids`; `build_loop_ab_plan_20261105.py:25`; `parse_dvg_selection_20261123.py` `--train 4096` | NO for the dense recipe. Only related: BRAVA label-budget entries `BRAVA-simp2-b05/b25` of the pretraining pilot, which ask a different question | tune: PARSE validation edge F1 peaks at 40–50k updates (0.310 → 0.287 at 60k); train / validation monitor gap at 60k is 0.50 vs 0.29 (frozen doc, learning curves) |
| Intensity normalisation | cache | PARSE: clip [−1000, 700] HU → [0, 1] (`window_-1000_700_v1`). IXI: legacy rule, clip at median + 4·MAD (normal-scaled) of the integer image, divide; P99.5 fallback | `generate_synthetic_mri_dataset.py:366` / `:341`; `audit_synthetic_mri_grid.py:675` | INHERITED (PARSE: shared with Trexplorer Super, parse_dvg "Data"; IXI: legacy RelationFormer pipeline). Normalisation matters on transfer (T4 v2: edge F1 +0.074 on TopBrain MRA with nonzero-voxel statistics), not tested in-domain | keep for the frozen models; low |
| Foreground-mean shift | loader | image − 0.33335 (SyntheticMRI foreground mean) for every dataset | `node_heatmap_probe_20261030.py:53`; `data/loaders/synthetic_mri.py:166` | INHERITED | low (a constant shift) |
| Quarter turns | loader | random 0–3 quarter turns about each axis, every sample | `data/loaders/synthetic_mri.py:213` | INHERITED (never ablated; `--no-augment` used only for the overfit ceiling, §4.14) | low |
| Axis flips in training | loader | off | `--flip` (`dense_graph_20261030.py:1130`) | TESTED (§4.18: stage 1 + 2 fine-tunes with control, 3 datasets; edge F1 −0.001 to +0.010, CIs span 0; not adopted) | keep |
| Gaussian image noise | loader | p 0.35, std ≤ 0.015 (MONAI `RandGaussianNoise`) | `data/loaders/synthetic_mri.py:90-91` | INHERITED (RelationFormer recipe, e.g. `ixi_long_experiment_20261030.py:276`) | low |
| Zoom / scale augmentation | loader | off: `zoom_range=None`; the spline loader refuses zoom | `node_heatmap_probe_20261030.py:52`; `data/loaders/synthetic_mri.py:117` | NO (code constraint). Scale augmentation is T3 of `scale_normalisation_20261209.md`, PROPOSED | low for the in-domain headline; needed for cross-dataset claims |
| GT simplification scale | GT | 2.0 mm (= node-matching tolerance) | `simplify_graph_caches_20261110.py:291` `--min-edge-mm` | TESTED (§4.14 fix arm, trained on the simplified vs the original GT: edge F1 +0.082 IXI, +0.052 TopBrain CTA, ±0 BRAVA; adopted 11 Nov). 1 mm caches built, never trained | keep; train the 1 mm arm as a sensitivity row |
| Loop subdivision | GT | on (breaking-point anchors) | `data/spline_targets.subdivide_loops`; `prepare_transfer_splines.py` default | TESTED (§4.10, 4 datasets; user decision 5 Nov) | keep |
| Voxel spacing | cache | native. PARSE 0.5 mm isotropic (Trexplorer's resampled volumes). IXI 0.469 × 0.469 × 0.8 mm (anisotropic) | source volumes; rule in `scale_normalisation_20261209.md` | PARTLY: the rule (k = 2 voxels per p50 radius) gives the finest native axis for both (T0, DONE). T4 / T4 v2 are descriptive and about transfer. T1 (native vs isotropic training on IXI) PROPOSED | keep for the frozen models; T1 for IXI anisotropy |

## 2. Architecture

| Name | Component | Current value | Where set | Selected / tested? | Recommendation |
|---|---|---|---|---|---|
| Backbone | stage 1 | MONAI BasicUNet `unet_wide`, widths (56, 56, 104, 208, 424, 56), 15.57M parameters | `dense_graph_20261030.py:58`, `:797` | TESTED: §4.11 at 15k updates and §4.15 at the long schedule (U-Net, U-Net wide, DSC3 slim, DSC3; IXI / BRAVA / TopBrain CTA); U-KAN §4.9. U-Net wide is +0.017 / +0.060 edge F1 on IXI / BRAVA. Decision 12 Nov | keep |
| Normalisation, activation | stage 1 | BasicUNet defaults (instance norm, LeakyReLU) | MONAI | INHERITED | keep |
| Feature channels F | stage 1 → 2 | 32 | `--feature-channels` (`dense_graph_20261030.py:1121`) | TESTED (§4.13: test-time PCA ablation, 5 datasets, 12–16 directions suffice; 16 vs 32 trained, 3 datasets, 16 loses Curve F1 on CTA −0.024; decision 9 Nov) | keep |
| Node-heat output bias | stage 1 | −4.6 (initial p ≈ 0.01) | `dense_graph_20261030.py:805` | INHERITED (CenterNet) | keep |
| Centreline channel | stage 1 | on: auxiliary loss and tracing domain | `dense_graph_20261030.py:1210` | NO ("centreline channel on/off", journal plan E3, not run; tracing needs it) | low as a tuning knob; an E3 ablation row |
| Offset head | stage 1 / 2 | channels 1–3, sub-voxel L1 (CenterNet) | `dense_graph_20261030.py:1204-1205` | PARTLY: long-range offset variants (graph / tip modes, dedicated head) were tried as fine-tune pilots on 3–4 Dec, none adopted (parse_dvg "Graph-partitioned long-range offsets pilot"). The sub-voxel offsets are worth 0.002–0.003 edge F1 (parse_dvg "Fuse-and-decode on IXI") | keep |
| Corridor half-width | stage 2 | ±12 voxels | `dense_graph_20261030.py:792` `radius=12.0` | NO. Radii above ~10 voxels fill it (PARSE ≥ 5 mm; `radius_20261208.md`). An adaptive corridor is PROPOSED in `network_proposals_20261030.md` §4.4 | tune |
| Corridor samples | stage 2 | L = 24 along the path × S = 11 × 11 across | `dense_graph_traced_20261030.py:36` | NO | tune together with the half-width |
| Path resampling | stage 2 | 64 samples, moving average 5, endpoints pinned | `dense_graph_traced_20261030.py:36`, `:268` | NO | low |
| Corridor CNN | stage 2 | 3 × conv 3³, 32 → 64 → 64 → 64, strides 1, 2, (1, 2, 2), GELU → 6,912-d | `dense_graph_20261030.py:810-813` | NO | low |
| Edge head | stage 2 | MLP 6,983 → 256 → 1, GELU, no dropout (1.79M parameters) | `dense_graph_traced_20261030.py:486` | NO (the memorisation hypothesis is not verified, frozen doc review) | tune together with regularisation (weight decay, dropout) |
| Geometry head | stage 2 | MLP 6,983 → 256 → 3 × 22, last layer zero-initialised | `dense_graph_traced_20261030.py:502` | NO | low |
| Control residual scale | stage 2 | 4 voxels on traced pairs, 12 voxels on chord pairs | `dense_graph_traced_20261030.py:575` | NO. A cause of coiled curves (§4.12), handled by the arc penalty instead | low |
| Spline controls (K rule) | stage 2 | `fixed24`: one K24 head (22 interior controls) for every pair | `dense_graph_traced_20261030.py:109`; `final.json` `mode.k_rule` | TESTED (§4.12: ratio rule vs fit rule vs K24, 3 datasets; §4.14 K32 arm, no gain; decision 11 Nov) | keep |
| Output compression | decoding | 0.5 voxel Hausdorff; K8, then K16, then K24 | `dense_graph_traced_20261030.py:109` `COMPRESS_TOL_DEFAULT` | PARTLY: on vs off TESTED (§4.12: 13 → 8 controls per edge, ≤ 0.001 Curve F1). Other tolerances never compared | keep |
| Stage-1 geometry mode | stage 1 | spline K8 (`--interior 6`) on 16-NN pairs. These heads are discarded at stage 2 | `dense_graph_20261030.py:1097`, `:1105` | PARTLY: spline / polyline / straight compared with GT topology (§4.5). Inside the dense pipeline only planned (`network_proposals_20261030.md` §4.3) | low (it only shapes F) |
| Stage-2 initialisation | stage 2 | U-Net + corridor CNN from stage 1 (93 tensors); edge and geometry heads fresh | `warm-start.json` | NO (stage 2 from scratch never run; listed as a limitation, §6) | low |

Notes:
- `k_min_arc` (8, 20) and `INTERIOR` (6, 14, 22) are recorded in `final.json`. Under `fixed24` they only set the
  compression candidates and are otherwise inert.
- The IXI stage-2 checkpoint (built before `single_head`, 12 Nov) also carries the unused K8 and K16 heads: 23.03M
  parameters, against 19.44M for PARSE. The outputs are not affected.

## 3. Training (stage 1 and stage 2)

| Name | Component | Current value | Where set | Selected / tested? | Recommendation |
|---|---|---|---|---|---|
| Updates, stage 1 | stage 1 | 60,000 (IXI 117 epochs; PARSE the same on 4,096 patches) | `--updates` (code default 15,000; `model.pt` args) | PARTLY: TESTED on IXI / BRAVA / TopBrain CTA (§4.14: 15k / 30k / 60k; §4.15 decision, about 100 epochs capped at 60k). PARSE took IXI's schedule untested: its validation edge F1 peaks at 40–50k (frozen doc) | tune (PARSE), by held-out training volumes |
| Updates, stage 2 | stage 2 | 7,500 | `--updates` | TESTED (§4.15: 15k − 7.5k = +0.006 IXI / BRAVA, 0 TopBrain CTA. Frozen doc fine-tune control, +13.5k updates: +0.004 PARSE, +0.007 IXI) | keep |
| Checkpoint choice | both | last step of the fixed horizon only | `dense_graph_20261030.py:1247` (single `torch.save`) | NO (no intermediate checkpoints; frozen doc "Training-recipe review") | tune: save every 5–10k, choose on held-out training volumes |
| Batch size | both | 8 patches | `--batch` (`dense_graph_20261030.py:1108`) | NO | low |
| Learning rate | both | 1e-3 (stage 1), 3e-4 (stage 2) | `--lr` (`model.pt` args) | NO | tune |
| Optimiser | both | AdamW, default betas | `dense_graph_20261030.py:1188`; `dense_graph_traced_20261030.py:1184` | INHERITED | keep |
| LR schedule | both | OneCycle, `pct_start` 0.05, one per stage | `dense_graph_20261030.py:1189`; `dense_graph_traced_20261030.py:1185` | NO | low |
| Weight decay | both | 1e-4 | `dense_graph_20261030.py:1188` | INHERITED (RelationFormer B0 recipe, `network_proposals_20261030.md:421`) | tune together with the learning rate (edge-head overfitting) |
| Gradient clipping | both | norm 5.0 | `dense_graph_20261030.py:1235`; `dense_graph_traced_20261030.py:1277` | NO | low |
| Mixed precision | both | bf16 autocast for the U-Net forward | `dense_graph_20261030.py:1201` | NO | keep |
| Loss weights | both | node, offset, centreline, edge, geometry: all 1 | `dense_graph_20261030.py:1231`; `dense_graph_traced_20261030.py:1272` | NO | tune (node vs edge balance) |
| Node focal loss | both | CenterNet penalty-reduced, α = 2, β = 4, normalised by the number of positives | `node_heatmap_probe_20261030.py:105-112` | INHERITED (CenterNet) | keep |
| Heat target σ | both | 1.5 voxels, fixed | `node_heatmap_probe_20261030.py:30`; `--sigma` | PARTLY. σ 2.0 / 2.5 / 3.5 as 6k-update fine-tunes (§4.18): node F1 unchanged or lower. Radius-scaled σ (0.5 × radius) as a PARSE fine-tune pilot: thick-vessel node recall +0.514, edge F1 −0.006 [−0.012, +0.002]; the gate failed its safety margin by 0.002 (parse_dvg "Thick vessels") | tune: radius-scaled σ at full budget |
| Offset supervision radius | stage 1 / 2 | stage 1: the rounded GT voxel only. Stage 2: every voxel within 1.75 voxels (27-voxel ball) | `dense_graph_traced_20261030.py:1045` `--offset-radius`; stage 1 has no flag (`dense_graph_20261030.py:1204-1205`) | TESTED (§4.7: 1.75 vs 0 in stage 2, 3 datasets; small gains, threshold-confounded). Only one non-zero value tried | keep |
| Centreline target | both | 64-point GT guides upsampled to 256, rasterised, dilated 3³ | `node_heatmap_probe_20261030.py:98-101` | NO | low |
| Centreline BCE `pos_weight` | both | 5 | `dense_graph_20261030.py:1210`; `dense_graph_traced_20261030.py:1207` | NO | tune (cheap; it shapes the tracing domain) |
| Edge BCE `pos_weight` | both | min(#neg / #pos, 20) per patch and source | `dense_graph_20261030.py:937`; `dense_graph_traced_20261030.py:748` | NO | low |
| Negatives per patch and source | both | ≤ 256, random subsample; all positives kept | `dense_graph_20261030.py:50` `MAX_NEGATIVES` | NO | low |
| Geometry loss | stage 2 | symmetric chamfer (mm) to the 64-point GT guide | `dense_graph_traced_20261030.py:765-767` | NO (design) | keep |
| Arc-length penalty | stage 2 | λ 0.1, slack 1.02 · L_GT + 0.1 mm | `dense_graph_traced_20261030.py:1048`, `:771` | PARTLY: 0.1 vs 0 TESTED (§4.12, 3 datasets: coils removed, no metric loss; decision 9 Nov). No other λ or slack tried | keep |
| GT-only warm-up | stage 1 / 2 | 2,000 updates (stage 1); 0 (stage 2) | `dense_graph_20261030.py:1107` `--warmup-gt`; `model.pt` args | NO | low |
| Peak threshold in training | both | 0.2, NMS 3, single pass | `dense_graph_20261030.py:1110`; `dense_graph_traced_20261030.py:1024` | NO. Inference uses NMS 5, an 8-flip average and node thresholds 0.20 / 0.30; this train / inference mismatch was never tested | low (fold it into the candidate-set test below) |
| Peaks per patch | both | at most 200 | `dense_graph_20261030.py:51` `MAX_PEAKS` | NO (safety cap above the largest GT count, 153) | keep |
| Training candidates | stage 2 | traced contacts (hard mask TAU 0.5) ∪ 16-NN fallback, from both jittered-GT and predicted peaks | `dense_graph_traced_20261030.py:680-690`, `:1209` | PARTLY: vs 16-NN only (§4.1, Curve F1 +0.10) and vs soft tracing without fallback (§4.6, two changes at once), both with per-patch decoding. Training without the fallback, to match the frozen traced-only decoder, never run | tune |
| k of the k-NN fallback | stage 1 / 2 | 16 | `dense_graph_20261030.py:49` `NEIGHBOURS` | NO | low |
| GT-node jitter | stage 1 / 2 | 0.5 mm Gaussian, one scalar from the metric's first row | `dense_graph_20261030.py:1221`; `dense_graph_traced_20261030.py:1220` | NO (a per-axis option, added 9 Dec, untrained) | low |
| Label matching tolerance | stage 1 / 2 | 2.0 mm one-to-one Hungarian, the evaluation rule | `dense_graph_20261030.py:891` | INHERITED (= evaluation protocol, by design) | keep |
| Seed | both | 364505, single run | `--seed` | NO (frozen recipe never repeated; run-to-run noise ~0.005–0.01 edge F1, §4.10 and the fine-tune control) | 3 seeds for the paper (journal plan §6) |
| Node-loss alternatives | stage 1 | plain focal loss (PU off, vote off, terminal bags 0, window exits kept) | `dense_graph_20261030.py:180-210`, `:727-737` | TESTED (`node_literature_20261126.md`: PU, vote, terminal bag, 27 Nov, none adopted; window-exit ignore fine-tune 3 Dec, negative on PARSE and IXI, parse_dvg) | keep |
| Stage-2 options | stage 2 | gap features, two-hop, pass-through, node roles, soft tracing: all off | `final.json` `mode` | TESTED (§4.6, §4.8, §4.15; none adopted) | keep |

## 4. Decoding (fuse-and-decode)

| Name | Component | Current value | Where set | Selected / tested? | Recommendation |
|---|---|---|---|---|---|
| Window grid | fuse | the dataset's overlap grid of 64³ windows, maximum stride 40 | `predict_volume_grid_20261112.py:92` | PARTLY: overlap vs thin vs zero-overlap TESTED for the per-patch stitcher (§4.16 follow-up b); never for fuse-and-decode | low (cheap to test) |
| Gaussian window weights | fuse | σ = 64 / 8 = 8 voxels | `fused_volume_decode_20261130.py:53` | NO | tune (cheap, decoding only) |
| Node-heat flip averaging | fuse | 8 axis flips, mean of sigmoids | `direction1_volume_decode_20261202.py:454`; `dense_graph_20261030.py:759` | TESTED (§4.18, patch level: node F1 +0.016 / +0.045 / +0.035; 24 rotations equal at 3× the cost) | keep |
| Edge-score flip averaging | fuse | off (single pass) | `direction1_volume_decode_20261202.py:454` | PARTLY: adopted at patch level (+0.009 edge F1, 3 datasets, §4.18) but never run in fuse-and-decode (frozen doc review item 4) | tune (7 more fusions per volume) |
| Centreline flip averaging | fuse | off | — | TESTED (§4.18: no further gain at patch level) | keep |
| NMS window | fuse | 5 × 5 × 5 | `direction1_volume_decode_20261202.py:436` | TESTED (§4.18: neutral on IXI / TopBrain CTA, +0.02 node F1 on BRAVA; adopted with the flips) | keep |
| Node threshold | selection | PARSE 0.20 (grid 0.10–0.30); IXI 0.30 (grid 0.15–0.50) | `stitch_select_20261202.py:57`; selection files | SELECTED on 24 training volumes (maximum pooled edge F1) | keep; report the sensitivity curve |
| Edge threshold | selection | PARSE 0.70, IXI 0.80 (grid 0.50–0.90) | `stitch_select_20261202.py:58` | SELECTED; edge threshold 0.50–0.90 sensitivity DONE (frozen doc, 4 Dec) | keep |
| Selection set | selection | the first 24 training volumes (PARSE 24 of 72) | `train_patients` of the selection files | NO (size never varied) | low (all training volumes would be the cleaner choice) |
| Selection criterion | selection | maximum pooled edge F1, then node F1; no topology guard | `stitch_select_20261202.py:407` | NO (the V4 guard of journal plan §6.1 is undefined; frozen doc review item 3) | user decision |
| TAU | fuse | 0.5 on the averaged centreline probability | `dense_graph_traced_20261030.py:37` | NO (only "no mask at all" tried, as soft tracing at patch level, §4.6) | tune (decoding only) |
| Seed ball radius | fuse | 2 voxels around every node | `dense_graph_traced_20261030.py:38` `SEED_RADIUS` | NO | tune together with TAU |
| Traversal cost | fuse | 1 / (p + 0.05) | `dense_graph_traced_20261030.py:179` | NO | low |
| Relaxation cap | fuse | 4,000 sweeps per volume (320 per patch), early stop | `direction1_volume_decode_20261202.py:62` | NO (a convergence cap) | keep |
| Candidate set | fuse | traced pairs only, no 16-NN | `stitch_select_20261202.graph_d1(traced_only=True)` | PARTLY: TESTED on PARSE only (with 16-NN: edge F1 0.325, loops error 124; traced-only: 0.316, loops error 9.4; parse_dvg "New stitching approaches"). IXI not compared | keep |
| Saved-candidate floor | fuse | P(edge) ≥ 0.05 | `direction1_volume_decode_20261202.py:61` `KEEP` | NO (inert: the edge grid starts at 0.50) | keep |
| 2 mm cleaning | post-processing | `simplify` at 2 mm, every predicted node protected | `stitch_select_20261202.graph_d1` | TESTED (raw − clean edge F1: PARSE −0.0067, IXI −0.0012; job 1270272). Keeping it is pending a user decision | user decision |
| Node convention | post-processing | protect: degree-2 predicted nodes are kept | `graph_d1(protect=True)` | TESTED (contract − protect edge F1: PARSE −0.044, IXI −0.089; frozen doc). Pending a user decision | user decision |

## 5. Evaluation

| Name | Component | Current value | Where set | Selected / tested? | Recommendation |
|---|---|---|---|---|---|
| Node matching | scorer | one-to-one Hungarian within 2.0 mm | `stitch_volume_20261112.py:369` | INHERITED (protocol, journal plan §5; also fixes the GT simplification scale) | keep; add 1 mm as a sensitivity row |
| Edge correctness | scorer | both ends matched and the matched GT nodes joined (multiset) | `stitch_volume_20261112.py:406-416` | INHERITED (protocol) | keep |
| Centreline precision / recall | scorer | 1.5 mm, curves sampled every 0.5 mm | `stitch_volume_20261112.py:364`, `:418-419` | INHERITED (protocol). Trexplorer's point metric uses 1.5 voxels, i.e. 0.75 mm on PARSE (parse_dvg "Whole-volume comparison") | keep; state the unit difference |
| Curve F1 / Branch F1 (patch level) | scorer | Curve: 1.0 mm, 0.25 mm samples. Branch: anchors matched within 1.0 mm | `metrics/common_vessel_metrics.py:38`, `:47` | INHERITED | keep |
| APLS | scorer | snap 1.0 mm, route sampling 0.5 mm, controls = nodes of degree ≠ 2 | `stitch_select_20261202.py:60` `ROUTE_MM, SNAP_MM` | NO (open, frozen doc review item 5) | user decision (1.0 vs 1.5 / 2 mm) |
| Statistics | report | subject-paired bootstrap, 2000 resamples | `stitch_select_20261202.py` | INHERITED (protocol, journal plan §6.1) | keep |

## Counts

| | Data | Architecture | Training | Decoding | Evaluation | Total |
|---|---|---|---|---|---|---|
| Rows | 13 | 17 | 30 | 18 | 6 | **84** |
| TESTED | 3 | 3 | 4 | 5 | 0 | **15** |
| PARTLY | 1 | 3 | 4 | 3 | 0 | **11** |
| SELECTED | 0 | 0 | 0 | 2 | 0 | **2** |
| NO | 3 | 9 | 18 | 8 | 1 | **39** |
| INHERITED | 6 | 2 | 4 | 0 | 5 | **17** |
| UNKNOWN | 0 | 0 | 0 | 0 | 0 | **0** |

Two of the NO rows are design or convergence values rather than knobs: the geometry loss form and the relaxation cap.
Three decoding rows are user decisions rather than tuning questions: the selection criterion, the cleaning and the node
convention.

## Discrepancies found while reading (no change made)

- **Offset training.** parse_dvg ("Fuse-and-decode … ADOPTED") says the offsets are "trained only at the peak voxel".
  That holds for stage 1. The stage-2 runs, whose U-Net is the frozen one, were trained with `offset_radius` 1.75
  (`model.pt` args; `dense_graph_traced_20261030.py:1199-1200`).
- **Training vs inference decoding.** Training candidates come from single-pass peaks with NMS 3 at a threshold of 0.2,
  plus 16-NN pairs. The frozen decoder uses flip-averaged peaks with NMS 5 at 0.20 / 0.30 and traced pairs only.
- **PARSE stage-1 schedule.** 60k updates was carried over from IXI, which has the same number of patches. On PARSE the
  validation edge F1 stops rising after 40k (frozen doc).
- **Missing fields.** The IXI stage-1 `final.json` predates the `augment` / `sigma` / `nms` fields. The code defaults
  (augment on, σ 1.5, NMS 3) equal PARSE's recorded values.

## Shortlist: most worth tuning (high expected impact, never or partly tested)

Every choice is to be made on training data only (held-out training volumes), as the project rule requires. All
validation numbers cited above are single seed.

1. **Training data amount and sampling** (NO).
   - Why: PARSE uses 3,072 of 54,521 artery patches and IXI 4,096 of 10,000.
   - Why: PARSE overfits, with validation edge F1 peaking at 40–50k and a 0.50 vs 0.29 train / validation gap.
   - Range: PARSE 4k / 8k / 16k / 32k artery patches at a fixed update count; IXI 4,096 vs 10,000. Vary the empty
     fraction 10 / 25 / 40% in the same design.
2. **Stage-1 length and checkpoint selection** (PARTLY / NO).
   - Why: the fixed horizon and last-step checkpoint are early on some datasets and late on others (frozen doc review).
   - Range: save every 5k up to 60k; choose the checkpoint and the thresholds on held-out training volumes.
3. **Node heat target σ, radius-scaled** (PARTLY).
   - Evidence: +0.51 thick-vessel node recall on PARSE at −0.006 edge F1, as a fine-tune only.
   - Range: `--sigma-radius-scale` {0, 0.25, 0.5} with σ_min 1.5, trained from scratch at the full budget. Fixed σ
     {1.0, 1.5, 2.0} only as a secondary arm.
4. **Learning rate, weight decay and edge-head regularisation** (NO / INHERITED).
   - Why: none was ever varied, and the 1.79M-parameter edge head has no dropout.
   - Range: stage-1 LR {5e-4, 1e-3, 2e-3}; stage-2 LR {1e-4, 3e-4, 1e-3}; weight decay {1e-4, 1e-3, 1e-2}; edge-head
     dropout {0, 0.2}.
5. **Stage-2 training candidates matched to the traced-only decoder** (PARTLY).
   - Arm: `--no-knn-fallback` without soft tracing, plus training peaks at NMS 5.
   - Range: {traced ∪ 16-NN (current), traced only}.
6. **Corridor half-width and sampling** (NO).
   - Why: radii above ~10 voxels fill the ±12-voxel corridor, and long edges depend on the corridor evidence.
   - Range: half-width {8, 12, 16, 24} voxels; L {24, 32}; S {11, 15}.
7. **Tracing domain at decoding: TAU and seed ball** (NO; decoding only, no retraining).
   - Why: on PARSE, 25 of the per-volume gaps lie where the averaged map shows vessel but no candidate exists (parse_dvg
     "Where Direction 1 still breaks").
   - Range: TAU {0.3, 0.4, 0.5, 0.6}; seed ball radius {1, 2, 3} voxels. Choose on the training volumes with the
     thresholds.
8. **Edge-score flip averaging and Gaussian fusion weights in fuse-and-decode** (PARTLY / NO; decoding only).
   - Why: edge flip averaging gave +0.009 edge F1 at patch level.
   - Range: edge averaging {off, 8 flips}; fusion σ {4, 8, 16} voxels or uniform; grid stride {32, 40}.
9. **Loss weights** (NO).
   - Why: node detection is the main limit (§4.14–4.15), yet every term has weight 1, centreline `pos_weight` is 5 and
     the edge `pos_weight` cap is 20.
   - Range: node weight {1, 2, 4}; centreline `pos_weight` {2, 5, 10}; edge cap {10, 20, 50}.
10. **Patch size or context** (INHERITED; expensive).
    - Why: the 64³ window (32 mm on PARSE) misses thick vessels, and vessel ends are window-limited.
    - Range: T2 context stream (`scale_normalisation_20261209.md`), or 96³ windows. Test it together with item 3, as
      that doc requires.

## 6. Tuning procedure (16 Dec 2026; best practice, to follow)

Literature read on 16 Dec (user: "what is usually done and best-practice"):
- Google Deep Learning Tuning Playbook (developers.google.com/machine-learning/guides/deep-learning-tuning-playbook):
  inside one tuning study the number of steps is fixed and equal for every trial; tune in 1-3 rounds with increasing
  step limits; then check where the best checkpoint falls (last 25%: train longer and retune the decay; first 10%: too
  long). Results of short runs may not carry over to long ones.
- Multi-fidelity search (Hyperband, ASHA; Li et al., MLSys 2020): length as a resource, early stopping of weak
  configurations; built for many parallel workers.
- Constant LR + short cooldown (WSD; Hägele et al., NeurIPS 2024): one run serves several lengths; matches cosine on
  language models; untested on 3D segmentation.
- nnU-Net / nnU-Net Revisited (Isensee et al., MICCAI 2024): fixed recipe with rule-based configuration; poorly
  configured baselines inflate claimed gains, so tuning effort must be comparable and transparent.
- Reporting: Dodge et al. (EMNLP 2019) report expected validation performance against the search budget; Bouthillier
  et al. (MLSys 2021) seeds, data sampling and hyperparameter choice all move results.

Procedure for this project (selection on validation, as the project rule requires; test untouched):
- **Round 1, fixed length** (stage 1 60k, stage 2 7.5k, as now). Quasi-random search, about 12-16 configurations on IXI
  and PARSE, over the knobs never varied: stage-1 lr (log 3e-4..3e-3), weight decay (log 1e-5..1e-2), stage-2 lr (log
  1e-4..1e-3), node loss weight {1, 2, 4}, centreline pos_weight {2, 5, 10}, sigma radius scale {0.25, 0.5, 0.75}
  (optionally edge-head dropout {0, 0.2}: a new flag). Score each with the full pipeline and the usual readout.
  Optional screening rung (successive halving): run every configuration to 15k stage-1 updates with its own complete
  schedule, keep the best half by the patch-level validation monitor, run those to 60k; the agreement of the patch
  monitor with volume Edge F1 has to be checked first.
- **Round 2, length.** The best 2-3 configurations at 2x length (stage 1 120k; stage 2 15k), with checkpoints every
  10k. OneCycle anneals to ~0, so the best checkpoint of a run is near its end by construction; the explicit 2x runs are
  the length test. If longer wins, adopt it and re-check the learning rate briefly (the knob most tied to length).
- **Round 3, decoding only** (no retraining; re-decode): TAU {0.3, 0.4, 0.5}, seed ball {1, 2, 3}, fusion sigma
  {4, 8, 16}, edge flip averaging {off, on}, on the chosen model.
- **Freeze**: 3 seeds of the chosen recipe on every core dataset; report the search budget and the expected best
  validation score against the number of configurations (Dodge); competitors on their published recipes, with that
  difference stated.
- Run-to-run noise is about 0.005-0.01 Edge F1 (section 3, Seed): a single-seed difference below that is not a
  finding; only the top configurations get seeds.
- Cost estimate (to measure in the smoke test): about 6 GPU-hours per configuration and dataset. Round 1 with 14
  configurations on 2 datasets about 170 GPU-hours (about 20-25 h wall at 8 concurrent jobs); round 2 about 6 runs x
  ~11 h = 66 GPU-hours; round 3 about 20 re-decodes.

## 7. Order of work (16 Dec 2026)

Before round 1 (prerequisites; the search objective and data must not change after it):
- **P1. Data regime** (shortlist 1). The training set is 4,096 patches per dataset (PARSE: 3,072 of 54,521 artery
  patches). The optimum learning rate and length depend on the data amount, so the amount used in the final runs has to
  be fixed first. User decision (e.g. all available patches, or a fixed larger number), optionally informed by one cheap
  arm per dataset (16k vs 4k patches at the current recipe).
- **P2. Safe copies: DONE 16 Dec** (`reference_models_20261216/` on STORE, checksums verified; the 3 Dec copies removed).
- **P3. One selection rule.** IXI thresholds are chosen on train16 (16 training volumes), PARSE on val8; the project
  rule since 10 Dec is validation. Decide the split each dataset uses for thresholds and for the search, and keep the
  scoring set separate from it (IXI: e.g. choose on a validation half, score on the other; PARSE: val8 / gate15 as now).
- **P4. Harness.** Intermediate checkpoints (every 10k) in both trainers; a configuration list, launcher and collector
  on top of the existing readout; flags for the searched knobs that are not yet arguments (node loss weight,
  centreline pos_weight, edge-head dropout); a CPU check that defaults reproduce the reference runs bit-for-bit where
  possible; smoke test.
- Then rounds 1-3 and the freeze above.

Independent of the search, in parallel: competitor runs (Sobisch reimplementation on the other cluster, baselines on
the core targets), dataset preparation. After the freeze: the 3-seed runs, then the pretraining pilot (E4-pilot of the
journal plan), which fine-tunes with the tuned recipe.

### User decisions and status (16 Dec 2026, later)

- **P1 data: all available training data per dataset**, in the search as in the final runs (user: "I'd go with the whole
  volume of data"). In this pipeline a run costs updates x batch whatever the number of patches, so the full data does
  not slow the search; only cache building and SCRATCH space grow. Available vs used now: IXI 24,702 graph-positive
  training patches vs 4,096; PARSE 54,521 artery (+ 246,631 empty) vs 3,226; SyntheticMRI 25,000 vs 4,096; TopBrain CTA /
  MRA and BRAVA already use all. **Before the caches are rebuilt the user updates the ground truth of some datasets.**
- **P2: DONE** (above).
- **P3: thresholds and configurations chosen on the validation split**; the test split is used once, at the locked
  evaluation. PARSE validation is 8 volumes (noisy); if all 72 training patients are used, the 15 gate patients go back
  into training and are no longer a scoring set.
- **P4 harness: DONE 16 Dec.** CPU check 2030163 ALL CHECKS PASSED (defaults bit-identical to the trainers before
  the edits in both stages: training log, every tensor, final.json; flags recorded and acting; checkpoint at step 2 only;
  `experiments/hparam_search_20261216/check_tuning_flags_20261216.json`). GPU smoke array 2030515: 4/4 tasks (configs
  0 and 3 x IXI, PARSE) ran stage 1 -> stage 2 -> decode, flags applied in both stages, decode --check same pairs;
  collector tested on the smoke decodes.
  - Trainer flags (both stages, defaults = every earlier run): `--node-weight`, `--centreline-pos-weight`,
    `--weight-decay`, `--save-every` (`dense_graph_20261030.py` NODE_WEIGHT / CENTRELINE_POS_WEIGHT / WEIGHT_DECAY,
    `save_checkpoint`; stage 2 uses the same module values).
  - Check: `scripts/checks/check_tuning_flags_20261216.py` + `cluster/jean_zay/check_tuning_flags_cpu.slurm`
    (defaults bit-identical to the trainers before the edits, `experiments/hparam_search_20261216/code_before`, both
    stages; flags recorded and acting; checkpoints at the requested steps).
  - Search driver: `scripts/hparam_search_20261216.py` (`sample` Sobol configurations, configuration 0 = locked recipe;
    `tasks`; `collect`: validation operating point per task, ranking, expected best vs budget) and
    `cluster/jean_zay/hparam_task_gpu.slurm` (job array, one GPU per task, `%8` throttle, stage 1 -> stage 2 -> validation
    decode, finished stages skipped on rerun; `SMOKE=1`).
  - Round 1 configurations drawn: `experiments/hparam_search_20261216/configs_round1.json` (14, seed 261216). Edge-head
    dropout was left out (it would renumber the edge-head tensors and break warm starts); weight decay covers
    regularisation.
  - New entries (rebuilt caches) must be added to `ENTRIES` in the driver before round 1.

### User decisions (18 Dec 2026)

- **Search datasets: TubeTK-iso0513 + PARSE** (user: "If the best option is tubetk + parse do that"). Both core targets
  with expert / official GT, one MRA and one CT. Not chosen: IXI (no official vessel labels: pseudo-GT); SyntheticMRI
  (clean synthetic labels, terminal recall 0.92 vs 0.07-0.31 on real data, so it tunes to a regime unlike the real
  targets; it is also a pretraining source for E4, and tuning on it would mix the two); BRAVA and TopBrain CTA as
  search sets (8 and 5 validation volumes: too noisy to rank configurations; BRAVA repeats TubeTK's modality; a third
  dataset costs 1.5x). Instead, **BRAVA and TopBrain CTA serve as held-out transfer checks**: the tuned recipe vs the
  locked recipe on them, single seed, validation only (PROPOSED, after round 3), which tests whether the recipe chosen
  on two datasets carries over.
- **TubeTK D1 / D2**: keep Skwerer as delivered (gap reported); keep the 14 tall-grid subjects.
- **E4 scope**: decided after round 1 of the search.
- **PARSE split for the search**: 57 train / 23 validation (the published 8 + the 15 gate patients); the published
  72 / 8 / 20 stays for the final runs and the test set.
- **Audit fixes** #5 and #14 on in every search run (`audit_fixes_20261216.md`); #1 and #4 dropped.

### Search datasets (DONE, 18 Dec; checked 19 Dec)

| Entry | Patients train / val | Training patches | Validation patches | Job |
|---|---|---|---|---|
| `TubeTK-iso0513` | 67 / 14 | 18,941 (all graph-positive) | 3,828 | 2128763 |
| `PARSE-search57` | 57 / 23 | 57,829 (all 43,372 artery + 14,457 empty) | 1,024 (monitor only) | 2129785 |

- PARSE: 17,087 training patches (29.5%) end without any GT node: the 14,457 empty ones plus 2,630 artery patches whose
  only vessel pieces are removed by the 2 mm simplification.
- At 60,000 updates x batch 8 = 480,000 samples, stage 1 sees TubeTK about 25 times and PARSE about 8 times (the earlier
  4,096-patch caches: about 117 times). Round 2 (2x length) tests whether that is enough.
- GPU tests (DONE, 19 Dec, all passed on the second set):
  - Array 2180527 (`SMOKE=1`): TubeTK passed; PARSE stopped in the decoder's self-check because `--smoke` trains on the first
    8 patch ids, all empty on this entry (test design, not data). Replaced by `SMOKE=full` in `hparam_task_gpu.slurm`.
  - Array 2180733 (`SMOKE=full`, 200 updates per stage on the full split, then 1 volume decoded): both datasets completed,
    losses finite, nonzero edge loss, both audit fixes on.
  - Decoder self-check with `exact_ends` on and real traced pairs (reference weights, 2180734 TubeTK with the IXI model,
    2180735 PARSE): 6 and 4 traced pairs, same pairs, path difference 0, max P(edge) difference 2.9e-5.
  - Measured: decode about 30 s per TubeTK volume, 3-4 min per PARSE volume (about 1.5 h for 23); peak 13.3 GB in
    training, 30.3 GB in decoding. Estimate per run about 5-6 GPU-hours, round 1 about 150-170.
- Round 1: **27 of 28 DONE** (20 Dec), array 2182420, launched 19 Dec (user go-ahead, GT as it is; code snapshot `code_round1/`). Task list:
  `experiments/hparam_search_20261216/tasks_round1.json` (28 tasks = 14 configurations x 2 datasets).
- Round 1, first ranking (20 Dec, validation, one seed, each configuration at its own operating point;
  `summary_round1.json`): TubeTK hp06 missing (8 h limit reached in stage 2 on a slow node; rerun 61723, RUNNING).
  PARSE Edge F1 0.337-0.359, locked recipe 0.3442 (8th of 14), best hp05 0.3589. TubeTK 0.255-0.265, locked recipe 0.2601
  (6th of 13), best hp07 0.2653. The two datasets do not agree on the order (rank correlation -0.02 over 13
  configurations). No operating point on the edge of its grid. Paired intervals: next item.
- Round 1, paired intervals vs the locked recipe (DONE 20 Dec, job 61724, `scripts/hparam_paired_20261220.py`,
  `paired_round1_27of28.json`; bootstrap over volumes, so seed variation is NOT included; one seed):
  - PARSE: hp05 +0.0147 [+0.0096, +0.0198]; hp10 +0.0065 [+0.0010, +0.0121]; hp12 +0.0059 [+0.0014, +0.0106]; hp03 and
    hp08 worse. hp10 / hp12 are within the run-to-run noise of section 6 (0.005-0.01).
  - TubeTK: no configuration differs from the locked recipe (best hp07 +0.0051 [-0.0030, +0.0129]; hp05 +0.0005
    [-0.0074, +0.0080]).
  - hp05 = stage-1 lr 3.06e-4 (bottom of the searched range 3e-4..3e-3), stage-2 lr 1.68e-4, weight decay 3.7e-5, node
    weight 2, sigma radius scale 0.25.
  - TubeTK, locked recipe: centreline precision 0.93, recall 0.50; Edge precision / recall 0.315 / 0.221.
- Round 2 (**RUNNING**, user go-ahead 20 Dec; arrays 61909 (2x length) and 61910 (lr 1e-4); configs `configs_round2.json`, id 14 = hp05 with stage-1 lr 1e-4): hp00, hp01 and hp05 at 2x length on both datasets (6 runs; hp00 separates
  the effect of length from that of the recipe), plus hp05 with stage-1 lr 1e-4 at 1x on both (2 runs: the best value sat on
  the edge of the range). Driver: `tasks --length 2 --save-every 10000 --only ...` (20 Dec; defaults reproduce round 1).
