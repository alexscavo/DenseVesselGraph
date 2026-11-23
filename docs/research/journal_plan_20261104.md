# Journal plan: curved vessel graphs from limited labels (draft, 4 Nov 2026)

Target: **Medical Image Analysis** (MICCAI-extension special issue), submission in about 3 months
(early Feb 2027). This is the journal extension of the MICCAI 2026 paper *"Structural Congruence
Matters"* (provisional accept). Status labels: DONE / RUNNING / PROPOSED. Literature and resources:
[`journal_literature_20261104.md`](journal_literature_20261104.md) and the 13 Nov architecture survey
[`architecture_competitors_20261113.md`](architecture_competitors_20261113.md). The current model and its results:
[`dense_traced_model_20261102.md`](dense_traced_model_20261102.md).

**16 Nov 2026 (decisions by U in a QA session):** competitor set, fairness protocol, cost reporting, datasets and
their tiers, seeds for baselines. They replace §2's 3D-target table and §4, and update §6–§11.

Shorthand:
- **Dense model**: the two-stage detect-and-trace extractor (stage 1 U-Net maps; stage 2 traced candidates, edge head, B-spline geometry).
- **Source**: pretraining data. **Target**: vessel data the model is fine-tuned and evaluated on.
- **Budget**: the fraction of target training subjects used.
- **Regimes**: scratch / sequential (pretrain on the source, then fine-tune) / mixed (source + target co-training, then fine-tune; the MICCAI setting).

## 1. Story and claims

One story with two pillars: **learning curved vessel graphs from limited labels.**

1. **Method (main contribution).** A dense detect-and-trace graph extractor with continuous B-spline edges.
   - It beats set-prediction transformers and tree trackers on real 3D vessels.
   - It is competitive with segment-then-skeletonise pipelines.
   - Curved edges are learnable and better than straight ones.
   - The traced connectivity recovers long, tortuous edges.
   - The failure analysis of set prediction on real data is the motivation, not a separate claim.
2. **Data (MICCAI extension).** With few vessel labels, pretraining on *non-medical biological* branching structures helps, and *which* source matters more than pretraining itself. Two claims back this up:
   - Biological sources must beat a fabricated (procedural) source rendered identically, so the gain is attributed to biological structure, not to the rendering.
   - Transfer gain is related to measured structural congruence between source and target.

These claims address the MICCAI reviews: medically relevant baselines; more than one botanical source; image-to-graph methods beyond RelationFormer; the missing ablation, whose exact item is to be checked in the meta-review.

## 2. Datasets

**3D targets** (fine-tuning and evaluation), decided 16 Nov. Graph GT extraction must start from very good
segmentations. Every target is trained and scored on its 2 mm GT (§4.14 of the model doc), with the original GT
reported next to it.

*Core targets: every method, baselines with 3 seeds.*

| Dataset | Modality | GT | Why core | Status |
|---|---|---|---|---|
| BRAVA | MRA, healthy | manual SWC traces | expert-traced | DONE (in use) |
| TubeTK (Skwerer trees) | MRA, healthy, 97 subjects (67/14/16) | expert semi-automatic centreline trees with radii; rooted, loop-free | second expert-traced MRA set; trackers run natively | prepared 5 Nov (`TubeTK_skwerer_20261105`); not yet trained |
| TopBrain CTA | CTA, patients | graphs from masks with our pipeline | CT modality, mask-derived GT | DONE (in use) |
| PARSE 2022 | CT pulmonary arteries | Kimimaro graphs (Naeem et al., Zenodo 15888958, academic use only) | shared benchmark of Trexplorer Super, RefTr and Vesselpose | PROPOSED (to acquire) |

*Extended targets: our model + RelationFormer + Vesselpose + nnU-Net/Skeleton Recall; baselines with 1 seed.*

| Dataset | Modality | GT | Role | Status |
|---|---|---|---|---|
| SyntheticMRI (DeepVesselNet / Tetteh, Berger's version) | synthetic MRA | provided graphs | literature benchmark of the RelationFormer family; clean-label control (terminal recall 0.92 against 0.07–0.31 on real data). Reported on the original and the 2 mm GT | DONE (in use) |
| IXI | MRA, healthy | graphs from vessel masks (our pipeline) | largest real set | DONE (in use); **mask provenance: U documents it (Phase 0)** |
| TopBrain MRA | MRA, same patients as TopBrain CTA | graphs from masks | modality pair | entries exist (`TopBrainMRA-simp2`); not yet trained |
| SMILE-UHURA | 7T TOF MRA, 14 subjects | graphs to derive from the corrected masks | small vessels at ultra-high resolution | raw + preprocessed here; graphs PROPOSED |

*Reproduction benchmarks: only each competitor's native method plus our model, to reproduce the published number
first and then add our metrics (§4.1).*

| Dataset | Native competitors | Status |
|---|---|---|
| TopCoW 2024 + CoW centreline graphs (Musio et al., CC BY-NC) | Sobisch et al., Musio et al. | images here (125 MRA + 125 CTA); graphs to download. **TopBrain patients are TopCoW patients: splits must be subject-disjoint** |
| ATM'22 | Trexplorer Super, RefTr (airways) | PROPOSED (to acquire) |
| ImageCAS | DeformCL, VesselFusion | PROPOSED (to acquire); masks only, graphs derived by us |
| SyntheticMRI | RelationFormer, Vesselformer, Berger | already a target |

Not adopted (16 Nov): VesSAP, single-tree synthetic (Naeem), ASOCA / AortaSeg24 (TopoVST's benchmarks; TopoVST is
reproduced on our core targets only).

**2D targets:** retinal fundus (AV-WIDE; DRIVE-like sets), REAVER, OCTA (OCTA-Synth plus a real OCTA set).
Status: AV-WIDE, REAVER and OCTA-Synth DONE (prepared); the rest PROPOSED. More datasets are coming from
the user in a few weeks.

**Sources** (pretraining):

| Source | Dim | Structure | Status |
|---|---|---|---|
| Leaves (HALVS; Blonder venation) | 2D | loops | HALVS DONE; Blonder PROPOSED |
| Plants (3D2cut grapevines, CC BY-NC-SA) | 2D | trees | DONE |
| Neurons (Janelia MouseLight / HiNeuron / BigNeuron) | 3D microscopy | trees | PROPOSED |
| Physarum / fungal networks | 2D | loops | PROPOSED |
| Synthetic vessels (SyntheticMRI) | 3D | trees | DONE |
| **Fabricated control** (procedural random trees, same renderer) | 3D | trees / loops | PROPOSED |
| Roots | — | — | no public 3D traced set found; skipped unless one appears |

## 3. 2D → 3D lifting of 2D sources

- **MICCAI:** a flat 5-voxel slab at a random depth.
- **17 Oct** (`data/source_augmentation.py`, opt-in): a smooth RBF height field bends the slab; the nodes and GT paths are warped consistently; multi-scale noise texture is added.

Proposed default (PROPOSED):
1. **Lift the 2D GT graph into 3D.** Smooth out-of-plane bending, then an arbitrary 3D rotation (0–360° on all axes).
2. **Render round tubes.** Radii come from the 2D widths. The appearance is MRA-like: vessel intensity profile, bias field, Rician noise, blur.
3. **Compose 2+ independently rotated trees per volume.**
   - Reject near-coplanar pairs.
   - Branches from different trees may pass over and under each other. A crossing is not a junction, because the trees remain separate graphs.
   - Reject placements where tubes actually intersect.
4. **Rotation validity.** Clip the rotated graphs at the volume boundary with the same boundary-node convention as real patches. Reject a placement only when too little of the graph remains. This avoids biasing towards compact trees, which "rotate until valid" would do.

Ablation: flat slab vs bent textured sheet vs tube rendering vs tube rendering with multi-tree composition.

## 4. Baselines (decided 16 Nov 2026)

Scope: methods that map an image to a vessel (or airway) graph or centreline. Excluded: pure graph models
(unconditional vessel-graph generation such as Prabhakar 2024 diffusion or VesselTok's generation; link prediction on
VesselGraph / ogbl-vessel) and road-only methods. Details and links: [`architecture_competitors_20261113.md`](architecture_competitors_20261113.md).

| Baseline | Paradigm | Native regime | Notes |
|---|---|---|---|
| RelationFormer (ECCV 2022) | set prediction | 64³ patches | Apache-2.0; DONE on IXI / BRAVA / SyntheticMRI on the original GT; to redo on the 2 mm GT |
| Vesselformer (MIDL 2023) | set prediction + radius token + patch merger | 64³ patches | separate row (built for 3D vessels); no stated license. Its merger is the zero-overlap stitching row of E7 |
| Berger et al. (WACV 2025) | RelationFormer + 2D→3D projection | 64³ patches | MIT; the **pretraining** baseline of pillar 2, not a separate architecture row |
| Sobisch et al. (MICCAI 2026, SWITCH workshop) | detector + kNN GNN + spanning-tree decoder | whole volume (sliding windows) | closest architecture; TopCoW only; no code: **reimplemented**, labelled as such, checked against its TopCoW number first. Cannot output loops |
| Mathys et al. (ICLR 2025 workshop) | node regressor + full adjacency network | patches | no code: **reimplemented**, labelled as such |
| Vesselpose (MIDL 2026) | mask + direction field + guided TEASAR | whole volume | MIT; closest "dense map + tracing" method; tree-oriented reconstruction |
| DeformCL (CVPR 2025) | deformable centreline graph from coarse segmentation | whole volume | no license; old Detectron2 / PyTorch3D stack |
| TopoVST (2026 preprint, under review) | GNN tracker on sphere graphs + wave-propagation tracing | whole volume, seeds from a coarse nnU-Net | code partial (configurations "coming soon") |
| RefTr (MICCAI 2026), else Trexplorer Super (MICCAI 2025) | tree tracking | whole volume, one root per tree | one tracker only; RefTr if its code can be run faithfully. **GT roots given on every dataset** (oracle advantage, disclosed); loops it cannot output count against it, and a loop-free subset is reported too |
| nnU-Net ResEnc + Skeleton Recall → Voreen → 2 mm rule | segment, then skeletonise | whole volume | the reference reviewers asked for |
| clDice → Voreen → 2 mm rule | segment, then skeletonise | whole volume | topology-aware loss |
| DSCNet → Voreen → 2 mm rule | segment, then skeletonise | whole volume | dynamic snake convolution |

Not adopted as trained baselines: plain nnU-Net and vesselFM (U, 16 Nov; vesselFM can come back if a reviewer asks),
GraphMorph (no code), VesselFusion (ISBI 2026, no code; cite), Musio's CoW A* baseline (reproduced on TopCoW only).
**Novelty caveat:** dense detection plus learned connectivity already exists (Mathys, Sobisch), and curved-path
feature sampling exists in 2D (VisAdj, CIKM 2026). The claims rest on geodesic traced candidates, path-aligned 3D
features, loop-capable output and the learned compact B-spline geometry.

### 4.1 Fairness protocol (decided 16 Nov 2026)

1. **Native input regime.** Patch-native methods (RelationFormer, Vesselformer, Mathys) train and predict on our
   64³ patches. Volume-native methods (Sobisch, Vesselpose, DeformCL, TopoVST, the tracker, segment-then-skeletonise)
   train and predict on whole volumes; their output graph is cut into our evaluation patches with the same
   boundary-node rule as the GT. Segment-then-skeletonise graphs are built exactly as our GT patches are built (to
   verify in the cache code). No method is forced onto an input it was not designed for.
2. **Identical scoring.** Every method is scored on the 2 mm GT with the full metric suite (§5): graph F1s, Curve F1,
   components, loops, Betti errors, representation size and compute.
3. **Published recipes, trained to convergence**, checkpoint and thresholds chosen on training data only (§6.1).
   Each method may use its usual test-time mirroring, since our flip-averaged decoding is test-time augmentation; our
   tables give both of our decodings.
4. **Reproduction first.** On each competitor's own benchmark (§2) we rerun it, reproduce its published number, and
   then add our metrics, including the ones its paper does not report (components, loops, Betti errors,
   efficiency). This needs each method's outputs, not only its published tables.
5. **Disclosed adaptations.** GT roots for the tracker, reimplementations (Sobisch, Mathys), any conversion of
   densely sampled centreline graphs to junction / end / boundary nodes, and any post-hoc spline fitting of a
   competitor's curves are all labelled.

### 4.2 Training cost (decided 16 Nov 2026)

- The main table compares every method at its own best (published recipe, trained to convergence).
- A **measured cost table** for every method, all on our H100 nodes: training GPU-hours, updates × batch (samples
  seen), parameters, peak memory, inference time per patch and per volume (ours with and without flip averaging).
  Numbers quoted from papers on other hardware are not compared.
- **Accuracy against GPU-hours** on one dataset: saved checkpoints of every method scored at matched compute points
  (e.g. 1, 3, 10, 30, 100 GPU-hours). Checkpoints must be saved during the main runs.
- Compute efficiency is kept separate from label efficiency (pillar 2, E4).

## 5. Metric suite

- **Geometry:**
  - node F1 / edge F1 at a mm tolerance (2 mm);
  - Curve F1 and guide distance (mm);
  - centreline point/branch F1 as in Trexplorer / Vesselpose (for alignment with that literature);
  - HD95 of centrelines.
- **Topology:** Branch F1; β₀/β₁ errors (absolute; relative as in GrEVe in the supplement); loops per patch; SMD; long-edge recovery by arc length.
- **Representation efficiency:**
  - nodes and edges per patch versus GT;
  - control points per edge (adaptive K);
  - bits or parameters per graph;
  - compression of dense paths at a fixed geometric error.
- **Compute efficiency:** model parameters, training GPU-hours, inference time per patch and per volume, peak memory.

Each metric is computed at patch level and, when available, at full-volume level (stitched graphs).

## 6. Protocol

- Fixed subject-level train/val/test splits per dataset. The test sets stay untouched until a single
  final locked evaluation.
- Thresholds, checkpoints and hyperparameters are chosen on the train monitor only (current rule).
- Three seeds for every main and ablation run of our model. Report mean ± sd and subject-paired bootstrap 95% CIs on
  paired differences.
- **Baselines: 1 seed, extended only by a rule fixed in advance (decided by U, 16 Nov 2026; replaces "3 seeds on the
  core targets" of the same day).** The heaviest (tracker, TopoVST, DeformCL) run on the core targets only. A baseline
  on a given target gets 2 more seeds (3 in total) when, after its first seed, either:
  1. its primary endpoint (edge F1, Curve F1, |β₀| or |β₁| error at the headline operating point, §6.1) is within
     0.03 F1 or 0.10 Betti error per patch of our model's 3-seed mean, or ahead of it; or
  2. the subject-paired 95% CI of our model minus that seed includes zero on a primary endpoint.

  The rule is applied once, per baseline, target and endpoint, and its outcome is reported (which baselines got more
  seeds and why). A baseline that is clearly behind keeps one seed, which is usual in this literature (only Trexplorer
  Super reports repeated runs). Single-seed baselines are stated as such in the tables.
- Equal total update counts across regimes, so "more exposure" is not mistaken for transfer.
- Literature-scale training budget for every method before any option is dismissed.

### 6.1 Decoding and threshold protocol (fixed 6 Nov 2026, before any locked evaluation)

Implemented in `scripts/protocol_tables_20261106.py` and `scripts/protocol_report_20261106.py`
(results: `experiments/evaluation_protocol_20261106/report.md`).

- **Two kinds of claim are kept apart.**
  - Model claims (architecture, edge representation, loop training, pretraining, sources) rest on threshold-free
    metrics: node AP @2 mm, edge ranking AP, box mAP/mAR (RelationFormer/GrEVe protocol), PR curves; plus F1 and
    topology at the single global operating point below.
  - Decoding claims (tree-rule hysteresis V4 vs single thresholds V0) are a separate ablation on the same models.
- **Four operating points, always labelled:**
  1. *global, leave-one-dataset-out (headline)*: settings chosen on the training monitors of the other datasets
     only (macro average). Nothing is tuned on the reported dataset; this is what an unseen dataset gets.
  2. *global, pooled*: chosen on all training monitors; the frozen setting for any future dataset, including small
     ones, which then need no tuning at all.
  3. *per dataset*: chosen on the dataset's own training monitor (best achievable without validation data).
  4. *oracle*: best on the evaluated set; an upper bound only, never claimed.
- **Rules, identical for every dataset, operating point and method with a tunable decoder:**
  - V0: node threshold by node F1, then edge threshold by edge F1.
  - V4 (rule A): maximise edge F1 subject to |β₀| error, |β₁| error ≤ V0 and Curve F1 ≥ V0 on the same data.
  - The unconstrained V4 (edge F1 only) is reported too, to show the constraint does not create the gains.
- **Primary endpoints:** edge F1, Curve F1, |β₀| and |β₁| errors at the headline operating point; node AP @2 mm and
  box edge mAP as threshold-free endpoints. Everything else is secondary.
- **Statistics:** subject-paired bootstrap (2000 resamples), two-sided bootstrap p, Holm across datasets per
  comparison and primary endpoint. Non-inferiority margins fixed in advance: F1 −0.01, Betti error +0.10 per patch.
  "No loss" is claimed only when the CI clears the margin.
- **Robustness evidence:** sensitivity curves (metric vs each threshold, descriptive), and the variance of
  per-dataset choices when the rule runs on 100- and 256-patch monitor subsamples.
- **Reporting:** all datasets, including unfavourable ones, in the main table; per-patch results and exact settings
  released with the code. Validation is used for development only; the locked test runs once (Phase 6).

Sensitivity curves on validation (`scripts/protocol_report_20261106.py`; descriptive only, since settings are chosen
on training monitors). Dotted line: per-dataset choice; dashed: leave-one-dataset-out; red: |β₁| error:

![Validation sensitivity of edge / node F1 and |β1| error to the node, edge and high thresholds](figures/evaluation_protocol_20261106/sensitivity.png)

## 7. Experiments

**E1. Main comparison (method pillar).**
- Final dense model vs all baselines (§4), under the fairness protocol (§4.1).
- 3D core targets (every method): BRAVA, TubeTK, TopBrain CTA, PARSE. 3D extended targets (ours + RelationFormer +
  Vesselpose + nnU-Net/Skeleton Recall): SyntheticMRI, IXI, TopBrain MRA, SMILE-UHURA. 2D targets: fundus, REAVER, OCTA.
- E1b, reproduction benchmarks: TopCoW (Sobisch, Musio), ATM'22 (tracker), ImageCAS (DeformCL), SyntheticMRI
  (RelationFormer family), plus PARSE (tracker, Vesselpose); our model run there, our metrics added for everyone.
- Seeds: 3 for ours; baselines 1, extended to 3 only by the pre-set rule of §6. Full budget. Cost table and
  accuracy-vs-GPU-hours curve (§4.2).

**E2. Continuous vs straight edges.**
- The same model with straight, polyline and spline edges (fixed K vs adaptive K), with nodes identical.
- Geometry and representation-efficiency metrics.
- DONE in part: single seed, on SyntheticMRI/IXI/BRAVA.

**E3. Architecture ablations of the dense model:**
- centreline channel on/off;
- candidate generation (16-NN vs traced vs traced + fallback);
- soft tracing; gap features;
- neighbourhood offsets;
- pass-through decision;
- adaptive-K rule;
- backbone: U-Net / U-KAN / DSCNet (RUNNING) with capacity-matched controls.

Many of these are DONE on a single seed; they need 3 seeds on the final configuration.

**E4-pilot. Does pretraining help the dense model at all? (decided by U, 16 Nov 2026; PROPOSED)** A go / no-go for
the pretraining pillar before Phase 3 is built. Pretraining has never been tested on the dense model, which already
beats the pretrained RelationFormer from scratch.
- **Target:** BRAVA (2 mm GT), U-Net wide, current recipe.
- **Arms:** scratch / plants (3D2cut) / leaves (HALVS) / roads (20 US Cities) / **procedural control** (random
  branching trees, size statistics matched to the plants: nodes per patch, branch lengths, branching angles).
- **Input, identical for every source:** each source is drawn from its GT graph only (node positions and edge paths),
  with one line profile and one width rule for all (U, 16 Nov). **No per-source or per-target attribute is used:**
  the sources' own widths (plant drawing widths, vein widths) are discarded, and target radii (e.g. BRAVA's SWC
  radii) are not used, because not every source has them. Width is drawn per edge from one fixed distribution, a
  renderer constant set once before the runs and identical for every arm. The drawing is then placed as a 5-voxel slab at a random depth, bent by the smooth height field (nodes and paths warped
  consistently), noise-textured, then rotated / flipped as the targets are. Arms therefore differ only in graph
  structure. This answers the objection "you changed the inputs so much that synthetic data would do the same": the
  procedural control is that synthetic data, rendered identically.
- **Regime:** sequential (pretrain once per source, then fine-tune on BRAVA). **No domain-adaptation head** in the
  pilot. The MICCAI RelationFormer used Berger's image- and graph-level adversarial heads (B0 configs); they align
  source and target during co-training, which this regime does not do. The graph-level head has no counterpart in the
  dense model. If the pilot shows no gain, step 2 is the mixed regime with an image-level adversarial head on the
  U-Net bottleneck.
- **Budgets:** 5%, 25%, 100% of BRAVA training subjects; 1 seed, then 3 seeds at the deciding budget.
- **Go / no-go, fixed in advance:** go if plants or leaves beat scratch at 5% or 25% on edge F1 (subject-paired CI
  excludes zero) **and** beat both roads and the procedural control. If biological ≈ procedural > scratch, the
  finding is "any branching structure helps" and the claim drops "biological". If nothing beats scratch, the journal
  becomes a method paper with a limited-label analysis, and the null result is reported.
- **Cost:** roughly 15 fine-tunes and 4 pretraining runs, ~60–100 GPU-hours (estimate, to measure).

**E4. Pretraining pillar**, pruned as agreed:
- Full label-budget curves on 1–2 2D targets and 1–2 3D targets:
  - budgets 1, 2, 5, 10, 25 and 100% of subjects;
  - all sources plus the fabricated control and scratch;
  - all three regimes;
  - 3 seeds.
- Other targets: the best regime and best source, against scratch and the fabricated control, with 3 seeds. Open: at which budgets.
- Zero-shot as a secondary diagnostic only.

**E5. 2D → 3D lifting ablation** (§3), on one 3D target at small budgets.

**E6. Structural congruence.** Per-source structural statistics (branch angles, segment lengths, tortuosity, loop density, radius distribution) versus per-target statistics, related to the transfer gain from E4.

**E7. Full-volume evaluation.** A single experiment (U, 16 Nov), with the methods that produce whole-volume graphs:
ours (stitched), Vesselformer + its merger, Vesselpose, Sobisch, DeformCL, TopoVST, the tracker and the
segment-then-skeletonise rows. Methods not designed for whole volumes are not forced into it. A section of its own
if strong, otherwise supplementary.

## 8. Compute (rough)

| Item | Runs | GPU-hours |
|---|---|---|
| One dense run (stage 1 + traced) | 1 | ~2.5–3 |
| E4 curves, per target (7 arms × 6 budgets × 3 seeds) | ~126 | ~350 |
| E4 curves, 3–4 targets | | ~1,000–1,400 |
| E4 regime selection: done on 1 target at 2 budgets first, then the best regime only for the curves | | |
| One-off source pretraining runs | | ~100 |
| Baselines | | ~300–600 (Trexplorer Super dominates) |
| E1–E3 with 3 seeds | | ~300 |

At today's usage rate (~50 GPU-h/day) this fits in about 2 months, if the H100 queue cooperates.

**To re-estimate (16 Nov).** The table above predates the 16 Nov baseline and dataset decisions: 8 targets, about
12 trained methods. Untiered, at 3 seeds, that was about 290 runs and several thousand GPU-hours before the tracker
(reported at 4×A100 for ~2M iterations per run). The tiering (core / extended, heavy methods on the core only) and
single-seed baselines extended only by the §6 rule were chosen to bring this back towards the plan. Each baseline's cost is to be measured with a smoke
run before its production runs, and this section rewritten from those measurements.

## 9. Timeline (13 weeks)

| Weeks | Work |
|---|---|
| 1–2 | Lock the architecture (backbone results; pass-through/offset decision). Build the GT pipelines for TopBrain / VesSAP / CoW. Settle IXI provenance. Write the 3D renderer and multi-tree composer and the fabricated control. Implement the metric suite. Set up baselines. |
| 3–6 | E1 (all targets, 3 seeds). E4 regime selection. One-off source pretraining. |
| 6–9 | E4 budget curves; E2/E3/E5 with 3 seeds; E6 analysis. |
| 9–11 | E7 (if the full-volume pipeline is ready); locked test evaluation; figures. |
| 11–13 | Writing and internal review. |

## 10. Open items and risks

- **IXI mask provenance.** Required for publication. Candidates: Bizjak et al. 2022, VesselVerse.
- **Missing ablation in the MICCAI meta-review:** read the reviews and add it explicitly.
- **E4 "other targets" protocol:** which budgets, or all budgets.
- **Baseline reproducibility:** Vesselpose reports that it could not reproduce the published baselines. Use published recipes and report our numbers alongside theirs.
- **Licenses:** CC BY-NC sets are research-only. Trexplorer Super data is academic-only, and several codebases have no license.
- **GT-tool bias:** if Voreen or Kimimaro produced the GT, the skeletonise baseline using the same tool is favoured. Use a different tool, or report both.
- **GT coverage (10 Nov, §4.14):** 40–59% of the false node detections on IXI and TopBrain CTA are outside the vessel mask, and 97% of BRAVA's are at the patch face, mostly off any traced vessel. Precision on these datasets is bounded by what the labels cover; it concerns every method and must be stated. It makes the IXI mask provenance item more important.
- **Terminals:** recall 0.07–0.31 on real data whatever the edge length (0.92 on SyntheticMRI): a free end is where the mask or the manual trace stops, not an image feature.
- **Backbone:** U-KAN shows no gain at our budget. DSCNet is RUNNING; its capacity is 3× the U-Net's, so a straight-branch control is needed before any claim.
- **Baseline compute (16 Nov):** see §8. The tracker dominates; if its measured cost does not fit, the fallback is
  its own benchmarks only (PARSE, ATM'22), to be decided by U with the measurement in hand.
- **Reimplementations (Sobisch, Mathys):** a weak reimplementation invites the reply "not their method". Each must
  first reach the published number on the paper's own data (Sobisch: TopCoW), or the gap must be reported.
- **Licences of the added data:** PARSE and ATM'22 graphs (Zenodo 15888958) are academic-only, redistribution needs
  permission; CoW graphs CC BY-NC; TubeTK free for medical research (non-medical use needs Bullitt's approval);
  SMILE-UHURA terms on its Synapse page, to check before release.
- **Subject overlap:** TopBrain patients are TopCoW patients; TopCoW's external test set also contains IXI images
  (`MRA_IXI_HH`). Splits across these sets must be subject-disjoint, checked by patient ID.

## 11. Checklist (ordered)

Work through the phases in order. Within a phase, items can run in parallel unless marked *(needs X)*. `[x]` = done. Owner: **U** = user, **C** = Claude.

### Phase 0: decisions and inputs (week 1)
- [ ] **U** Document the provenance of the IXI vessel masks (source, method, version).
- [ ] **U** Identify the "missing ablation" in the MICCAI meta-review and add it to §7.
- [ ] **U** Confirm the MedIA special-issue deadline and pin the timeline to it.
- [ ] **U** Decide the E4 protocol for the "other targets": full budget only, or a few budgets too.
- [ ] **U** Decide whether to add the same-size DSCNet control (straight, frozen-offset branches).
- [ ] **U** Hand over the additional 2D datasets when available.

### Phase 1: lock the architecture (weeks 1–2)
- [x] **C** Dense model, traced connectivity, adaptive-K splines (single seed, 3 datasets).
- [x] **C** Soft tracing, gap features, two-hop, pass-through and offset fix evaluated (single seed).
- [x] **C** U-KAN (concat), MLP control and U-KAN (add) trained on both stages.
- [x] **C** DSCNet (kernels 3 and 9) on both stages; size-matched controls U-Net wide and DSC3 slim (dense_traced_model §4.11).
- [ ] **C** Full paired backbone comparison: U-Net / U-KAN concat / U-KAN add / MLP / DSCNet 3 / DSCNet 9, with shared thresholds, long edges and topology.
- [x] **C** Curve shape (9 Nov, §4.12): short edges coiled; arc-length penalty λ = 0.1 adopted as the stage-2 training default (decided by U); fit K rule not adopted.
- [x] **U** Number of controls (decided 11 Nov): (a) one K24 head + output compression at 0.5 voxel; both are the stage-2 defaults in code.
- [x] **C** Missed-node diagnosis (10 Nov, dense_traced_model §4.14): nodes on GT edges shorter than the 2 mm matching tolerance hold 70% of the IXI misses; false detections sit mostly on structures the GT does not label; stage 2 reaches edge F1 0.66–0.70 with perfect nodes.
- [x] **U** GT definition (decided 11 Nov): every dataset's graphs are simplified at 2 mm (criterion in §4.14; plan entries `<dataset>-simp2`, originals untouched). Every method, baselines included, is trained and scored on it; results on the original GT are reported next to it.
- [x] **C** Fix arm on the simplified GT, both stages (10 Nov, §4.14): on the same validation GT, edge F1 +0.082 [+0.073, +0.091] on IXI and +0.052 [+0.039, +0.067] on TopBrain CTA; BRAVA unchanged. Single seed.
- [ ] **C** Before the GT definition is adopted: 1 mm sensitivity arm (caches built), RelationFormer on the simplified GT, an audit sheet of removed nodes for U (all PROPOSED).
- [x] **C** Training length, stage 1 (10 Nov, §4.14): 15k updates was not converged (2×: +0.023 node F1 on IXI and BRAVA, BRAVA edge F1 +0.047; TopBrain CTA starts to overfit at 2×).
- [x] **U** Stage-1 schedule (decided 11 Nov): about 100 epochs, capped at 60k updates.
- [x] **C** Backbone comparison at that length (12 Nov, §4.15): U-Net wide +0.017 edge F1 on IXI and +0.060 on BRAVA, no gain on TopBrain CTA; DSC3 slim's small-size advantage mostly disappears; DSC3 equals U-Net wide on IXI, loses on BRAVA, leads on TopBrain CTA at twice the cost. Single seed.
- [x] **U** Backbone (decided 12 Nov): U-Net wide; default of new training runs. New models build only the K24 head.
- [x] **C** Stage-2 length (12 Nov): 2× gives +0.006 edge F1; 7.5k updates kept unless U prefers 15k.
- [x] **C** Long edges (§4.15): node-role head and two-hop candidates on the simplified GT, both without edge F1 gain (ceiling +0.08). Also not adopted: degree-2 contraction, centreline tips as end nodes, probability-following fallback path.
- [x] **C** Long edges, decoding attempts (12 Nov, §4.15 item 7): exclusive / dedupe two-hop decoding and hysteresis on the U-Net wide models; no edge F1 or long-edge gain, topology improves. Long edges are reported as a limitation; the lever left is stage 1 (endpoints, centreline continuity).
- [x] **C** K32 head (10 Nov, §4.14): no gain over K24 on IXI or BRAVA; K24 kept.
- [ ] **C** Missing endpoints are the largest loss of long edges (43–70%, §4.15); no fix yet (PROPOSED: after the role arm, look at terminals).
- [x] **C** Feature width (9 Nov, §4.13): test-time ablation and 16-channel training; 32 channels kept (decided by U).
- [ ] **C** Re-run the U-Net baseline on current code, to close the 30 Oct vs 3 Nov code gap.
- [ ] **C** Fix the BRAVA node-threshold confound (one fixed node threshold with re-traced evaluation) for all comparisons.
- [ ] **U+C** Freeze the final model configuration: backbone, offsets, pass-through yes/no, candidate rule.
- [ ] **C** Merge the `KanKan` / `DSCNet` work into the main line; push after U approves.

### Phase 2: data and ground truth (weeks 1–3, parallel with Phase 1)
- [x] **U** Datasets and tiers decided (16 Nov, §2): core BRAVA / TubeTK / TopBrain CTA / PARSE; extended
  SyntheticMRI / IXI / TopBrain MRA / SMILE-UHURA; reproduction-only TopCoW, ATM'22, ImageCAS. VesSAP dropped.
- [x] **C** TopBrain CTA / MRA: graph GT extracted, patches and splits made (entries `TopBrain*-simp2`).
- [ ] **C** TubeTK (Skwerer): 2 mm GT entry, first training run of the final model.
- [ ] **C** SMILE-UHURA: graph GT from the corrected masks with our pipeline, 2 mm rule, patches, splits.
- [ ] **C** PARSE 2022: images from the challenge, Kimimaro graphs from Zenodo 15888958 (academic terms), splits as
  in Naeem et al., 2 mm GT entry next to the original.
- [ ] **C** TopCoW + CoW graphs (Musio et al.): download the graphs, align with the local TopCoW images, splits
  subject-disjoint from TopBrain by patient ID.
- [ ] **C** ATM'22 and ImageCAS: acquire, graphs as in their competitors' papers (reproduction only).
- [ ] **C** 2D: check AV-WIDE / REAVER / OCTA-Synth splits; add a real OCTA set and a DRIVE-like fundus set.
- [ ] **C** Write a held-out test split for every dataset, and lock it (no access until Phase 6).
- [ ] **C** GT quality audit per dataset: alignment with the image, as in the BRAVA check; skeleton-tool bias.

### Phase 3: sources and 2D→3D rendering (weeks 2–4)
- [ ] **C** Acquire neuron data (MouseLight / HiNeuron / BigNeuron) and convert it to image + graph patches.
- [ ] **C** Acquire Physarum / fungal networks and Blonder leaf venation, and convert them to graphs.
- [ ] **C** Fabricated control: a procedural tree / loop generator with matched size statistics.
- [ ] **C** 3D lifting: graph bending, arbitrary rotation, and boundary clipping with boundary nodes.
- [ ] **C** Tube renderer with MRA-like appearance: profile, bias field, Rician noise, blur.
- [ ] **C** Multi-tree composer: independent rotations, rejection of coplanar pairs and of intersecting tubes.
- [ ] **C** Visual and statistical QA of rendered sources against real targets. **U** reviews the samples.
- [ ] **C** Structural statistics (angles, segment lengths, tortuosity, loops, radii) per source and per target, for E6.

### Phase 4: metric suite and baselines (weeks 2–5)
- [ ] **C** Metric suite in one module, unit-tested on toy graphs:
  - node/edge F1;
  - Curve F1;
  - Trexplorer point/branch F1;
  - HD95;
  - β₀/β₁;
  - SMD;
  - long-edge recovery;
  - representation size;
  - compute.
- [ ] **C** Patch-to-volume stitching (for E7). First version DONE 12 Nov (dense_traced_model §4.16): cores of overlapping patches, cut points matched one-to-one; near-lossless on GT patch graphs (node / edge F1 0.99). Stitched predictions: IXI node / edge F1 0.536 / 0.372, centreline P / R 0.955 / 0.668. Follow-ups DONE 12 Nov: using the overlap for unmatched cut points is not adopted (edge F1 falls on all three datasets); against the zero-overlap tiling with face matching (Vesselmerger), the overlap method gains edge F1 +0.071 [+0.057, +0.087] on IXI and +0.031 [+0.016, +0.046] on BRAVA, and ties on TopBrain CTA; one-to-one matching beats greedy by +0.026 to +0.051 edge F1; volume-level thresholds change edge F1 by at most +0.008. Single seed, validation. PROPOSED: extend the node-threshold range below 0.25 for BRAVA and TopBrain CTA.
- [x] **C** Final try on nodes and edges (13 Nov, dense_traced_model §4.18): flip-averaged node heat with a 5×5×5 window at test time adopted (`--flip-average --nms 5`; edge F1 +0.028 IXI, +0.060 BRAVA, +0.038 TopBrain CTA, no retraining); wider heat target, mirrored training augmentation, face / interior thresholds, heat-mass scoring and a centreline-topology rule not adopted. Terminals remain the main miss (limitation). Single seed, validation.
- [x] **C** Edge scores averaged over the flips as well, adopted by U on 16 Nov (`--flip-average-edges`, in the pipeline, reproduces the study exactly): a further +0.009 edge F1 on each dataset; patch-level node / edge / Branch F1 now IXI 0.782 / 0.560 / 0.403, BRAVA 0.664 / 0.405 / 0.209, TopBrain CTA 0.589 / 0.353 / 0.238.
- [x] **C** Stitched full-volume scores with the adopted decoding (16 Nov, §4.18): node / edge F1 IXI 0.576 / 0.425, BRAVA 0.275 / 0.134, TopBrain CTA 0.316 / 0.178 (edge F1 +0.053, +0.046, +0.036 against the decoding before 13 Nov; all intervals exclude zero; 26 / 8 / 5 subjects).
- [ ] **C** Defence of the 2 mm GT (12 Nov, §4.14): on expert-traced BRAVA, 96.8% of the operations remove patch-cropping leftovers; 0.26% of the nodes are changed inside a patch. At volume level (DONE 12 Nov) the rule makes 20 junction merges in the 8 BRAVA validation subjects (203.0 → 200.5 nodes per volume) and the stitched prediction scores the same against the untouched expert GT (node / edge F1 0.211 / 0.084 against 0.211 / 0.088). Decoder ceiling (DONE 12 Nov, ten-patch overfit): node / edge F1 on the training patches 0.883 / 0.711 (IXI), 0.975 / 0.925 (BRAVA), 0.898 / 0.730 (TopBrain CTA) on the original GT against 0.994 / 0.975, 0.997 / 0.989, 0.982 / 0.975 on the 2 mm GT; every missed node has another GT node within 2 mm. One seed. PROPOSED: count of sub-2 mm labelled Circle-of-Willis segments on TopBrain.
- [x] **U** Competitors, fairness protocol and cost reporting decided (16 Nov, §4).
- [ ] **C** Baselines, on our splits, with published recipes and the fairness protocol (§4.1); smoke run first,
  with its measured cost recorded for §8:
  - [x] RelationFormer (IXI, BRAVA, SyntheticMRI; original GT);
  - [ ] RelationFormer on the 2 mm GT and the new targets;
  - [ ] Berger et al. (pretraining pillar);
  - [ ] Vesselformer;
  - [ ] Sobisch et al. (reimplementation; TopCoW number first);
  - [ ] Mathys et al. (reimplementation);
  - [ ] Vesselpose;
  - [ ] DeformCL (core targets);
  - [ ] TopoVST (core targets);
  - [ ] RefTr, else Trexplorer Super, with GT roots (core targets);
  - [ ] nnU-Net ResEnc + Skeleton Recall, clDice, DSCNet, each → Voreen → 2 mm rule.
- [ ] **C** Reproduce each baseline's own published number on its own benchmark before training on ours (§4.1 item 4).
- [ ] **C** Save checkpoints at matched compute points in every main run, for the accuracy-vs-GPU-hours curve (§4.2).

### Phase 5: experiments (weeks 3–9)
- [ ] **C** E1: final model vs all baselines, all targets, 3 seeds *(needs Phases 1, 2, 4)*.
- [ ] **C** E4a: regime selection (scratch / sequential / mixed) on one 3D target at 2 budgets, 3 seeds *(needs Phase 3)*.
- [ ] **C** One-off source pretraining runs, for each source and the fabricated control.
- [ ] **C** E4b: full label-budget curves (1, 2, 5, 10, 25, 100%) on 1–2 2D and 1–2 3D targets, all sources, best regime, 3 seeds.
- [ ] **C** E4c: other targets, scratch vs best source + regime vs fabricated control, 3 seeds.
- [ ] **C** E2: straight vs polyline vs spline (fixed vs adaptive K), with nodes identical, 3 seeds.
- [ ] **C** E3: architecture ablations on the final configuration, 3 seeds.
- [ ] **C** E5: 2D→3D lifting ablation (slab / bent sheet / tubes / multi-tree), small budgets, 3 seeds.
- [ ] **C** E6: relate the structural-congruence statistics to the E4 gains.
- [ ] **C** E7: full-volume evaluation of the final model and the main baselines *(needs stitching)*.

### Phase 6: locked evaluation (weeks 9–11)
- [ ] **U+C** Freeze every model, threshold and checkpoint (chosen on the train monitor only).
- [ ] **C** Run the single locked test evaluation for E1, E4 and E7, with subject-paired CIs.
- [ ] **C** Figures: qualitative 2D/3D examples, budget curves, congruence plot, representation-efficiency plot, 3D viewers.
- [ ] **C** Results tables (main text and supplement), with every caveat stated.

### Phase 7: writing (weeks 11–13)
- [ ] **U+C** Outline mapped to the claims (§1) and the reviewer requests.
- [ ] **U** Draft the introduction and related work (C provides the literature notes).
- [ ] **C** Draft the methods, experiments and results from the docs; U revises.
- [ ] **U+C** Internal review against the MICCAI reviews and the MedIA guidelines; reproducibility package (code, configs, splits).
- [ ] **U** Submit.
