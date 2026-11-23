# Competitor architectures: families and a proposed comparison set (17 Nov 2026)

Status: **PROPOSED**. It would replace the baseline table of
[`journal_plan_20261104.md`](journal_plan_20261104.md) §4 (decided 16 Nov) only if U approves.
Sources:
- the literature report of 17 Nov, [`reports/Vessel graph extraction competitors.md`](../../../reports/Vessel%20graph%20extraction%20competitors.md),
  which has the full citations, links and verification flags;
- the 13 Nov survey, [`architecture_competitors_20261113.md`](architecture_competitors_20261113.md).

Shorthand:
- **Ours**: the two-stage dense model of [`dense_traced_model_20261102.md`](dense_traced_model_20261102.md).
  - Stage 1: a U-Net predicts a node heatmap, a centreline map and feature channels.
  - Stage 2: candidate edges are found by tracing the predicted centreline between nodes. Each candidate is judged by a
    CNN on features sampled in a tube along its traced path (the *corridor*). Its shape is a B-spline predicted around
    that path.
- **GT**: ground truth. **CoW**: Circle of Willis.
- **Hungarian matching**: one-to-one assignment of predictions to GT, used only during training by set-prediction models.
- **PR / PR-W / PP**: peer-reviewed / peer-reviewed workshop / preprint.

## 1. How the literature turns an image into a vessel graph: seven families

Every image-to-vessel-graph method we found falls into one of seven families. Each must answer two questions: where the
nodes are, and which pairs of nodes are joined by a vessel.

| Family | How it builds the graph | Representative works | What it does well | How ours differs |
|---|---|---|---|---|
| **F1. Set-prediction transformers** | A fixed set of learned queries each predicts a node; pairs of tokens are classified as edges. Training uses Hungarian matching. Edges are straight. | Relationformer (ECCV 2022), Vesselformer (MIDL 2023), Berger et al. (WACV 2025), our MICCAI 2026 paper; GraphMorph (NeurIPS 2024) is a hybrid with F3 | End to end, one network; strong on synthetic vessels | No queries and no matching: nodes are heatmap peaks, and training uses the model's own detections, as inference does. Edges are judged from the image *between* the nodes, and are curved. Measured: ours beats every RelationFormer variant on IXI, BRAVA and SyntheticMRI (validation, single seed; e.g. IXI edge F1 0.31 vs 0.16) |
| **F2. Dense detection + learned pairwise connectivity** | Nodes are detected densely; candidate pairs come from proximity (k nearest neighbours, a radius, or all pairs); a classifier scores each pair from endpoint features and pair geometry. | **Sobisch et al.** (MICCAI 2026 workshop, TopCoW), Mathys et al. (ICLR 2025 workshop); roads: SAM-Road (CVPR 2024 workshop), SAM-Road++ (CVPR 2025), LineGraph2Road (2026 PP); 2D: VisAdj (CIKM 2026); neurons: PointNeuron (WACV 2023) | Same decomposition as ours; fast; Sobisch reports node F1 0.85–0.91 on TopCoW | (1) Candidates come from tracing along the predicted centreline, not from proximity, so long or tortuous edges can be proposed and implausible shortcuts are not. (2) Evidence is sampled along the traced path in 3D, not at the endpoints (VisAdj samples along a curve, but in 2D). (3) Nodes are junctions and ends joined by B-splines, not dense centreline samples (Sobisch) or straight segments. (4) Loops are allowed; Sobisch's spanning-forest decoder cannot output them. **Not a difference:** training on predicted nodes (Sobisch, SAM-Road++ already do it) |
| **F3. Dense maps + rule-based tracing** | A network predicts dense fields (centreline, direction, distance, keypoint heatmaps); an algorithm then connects them (TEASAR skeletonisation, minimal paths, minimum spanning tree, minimum-cost arborescence). | **Vesselpose** (MIDL 2026), DeepCenterline (IPMI 2019), He et al. (MICCAI 2020), Bertrand & Cohen (IMPROVE 2024, 2D), Jia & Ming (2026 PP), Alblas et al. (Sci. Rep. 2024, CoW), DOST (MICCAI 2021) | No learned edge decision to fail; interpretable; Vesselpose beats Trexplorer Super on PARSE | We share stage 1 and the tracing. The difference is stage 2: a learned decision on which traced connection is a real vessel, and a learned shape for it. The rules in this family mostly force a tree (spanning tree, arborescence, Vesselpose's cycle rejection) |
| **F4. Trace, then classify the path** (our own family) | Candidate paths are traced between points; a learned classifier scores each path from image evidence along it; a selection step keeps the good ones. | Türetken et al. (TPAMI 2016), Mosinska et al. (TPAMI 2020), Zhang et al. 2020 (liver CT, PP), Selvan et al. (MedIA 2020, airways), Morand et al. (MICCAI 2026 workshop, 2D fundus); roads: MaGRoad (2025 PP); heuristic: CorSegRec (MedIA 2025) | Long-standing idea; Türetken handles networks with loops | A deep 3D tube CNN instead of hand-crafted path histograms plus integer programming (Türetken); 3D brain angiography instead of 2D, roads, neurons, liver or airways; trained jointly with the node detector and a curve head. **Reviewers will place us here**, as a deep 3D descendant of path classification. Two details are unverified: what Mosinska's classifier reads along the path, and how Zhang 2020 aggregates branch features |
| **F5. Iterative tree tracking** | From a root or seed, a network steps along the vessel, predicting direction, radius and branching. | **Trexplorer Super** (MICCAI 2025), **RefTr** (MICCAI 2026), Trexplorer (MICCAI 2024), TopoVST (2026 PP), NETracer (ICCV 2025), Wolterink et al. and successors (2019–2025), RL trackers (2018–2025), Su et al. (MedIA 2022, brain CTA) | Strongest published numbers on lung and coronary trees (ATM'22, PARSE); predicts radius | One pass over the whole patch, no root needed, errors do not propagate down a tree. A tracker outputs a tree by construction, so CoW loops and anastomoses are impossible for it |
| **F6. Segment, skeletonise, convert to a graph** | A segmentation network (often with a topology-aware loss) predicts a mask; a skeleton is converted to a graph by Voreen or Kimimaro, with rule-based clean-up. | nnU-Net with Skeleton Recall, clDice or cbDice; DSCNet; vesselFM (CVPR 2025); Musio et al. CoW graphs (nnU-Net + A* + Voreen, 2025/2026); VesselExpress | Best voxel accuracy; what challenges and clinical studies use; what MICCAI reviewers asked for | The graph is a by-product: breaks, spurs and merged parallel vessels are settled by rules, not learned. Edges are dense polylines rather than compact curves |
| **F7. Continuous or generative centreline models** | A centreline template is deformed, or centreline points are generated by diffusion; explicit edges are absent or secondary. | DeformCL (CVPR 2025), VesselFusion (ISBI 2026), Chebyshev-curve diffusion (MICCAI 2026), PPCAR-Net (2026 PP, X-ray) | Smooth, continuous geometry | Different tasks (segmentation via centreline, point clouds without explicit topology, sparse X-ray input). Relevant only to the curved-edge claim |

**Out of scope** (no image input, or no graph output): VesselGraph (NeurIPS 2021; graph learning on mouse-brain graphs),
VesselTok and vessel-graph diffusion generators, artery-labelling methods that take a graph as input (TaG-Net, iCafe,
Chen et al.), and graph-scaffold segmentation (VGN).

## 2. Selection criteria

1. **One representative per family** F1–F6. F7 is cited only.
2. **The closest threat in each family**, i.e. the paper a reviewer would name.
3. **Runnable**: public code with a licence, on 3D vessel or airway data. A method without code is reimplemented only if
   it is the closest threat in its family.
4. **A native benchmark** where we can reproduce its published number before adding our metrics (fairness rule 4 of the
   journal plan).
5. **Mechanism differences that live inside our own pipeline are tested as ablation arms**, not as separate baselines.
   An arm that swaps one component isolates the difference better than a different codebase, and costs a fraction.

## 3. Proposed comparison set

### 3.1 Trained baselines (3D)

| # | Method | Family | Why it is chosen | Code | Where it runs |
|---|---|---|---|---|---|
| B1 | **RelationFormer** | F1 | The standard image-to-graph baseline, the base of Berger et al. and of our MICCAI paper. DONE on IXI, BRAVA and SyntheticMRI on the original GT; to rerun on the 2 mm GT | Apache-2.0 | Every target |
| B2 | **Sobisch et al.**, reimplemented | F2 | The closest architecture, on our own data (TopCoW). Leaving it out is the most likely reviewer objection | None; reimplemented and labelled as such, checked against its TopCoW number first | TopCoW (reproduction), then core targets |
| B3 | **Vesselpose** | F3 | The closest dense-map-plus-tracing method; 3D; multi-tree; the most rigorous published metric protocol (false splits and merges), which we should adopt | MIT | PARSE (reproduction), then every target |
| B4 | **Trexplorer Super**, or RefTr if its code runs faithfully | F5 | The strongest trackers with code; native ATM'22 and PARSE benchmarks. GT roots are given (an oracle advantage, disclosed) | Public (RefTr: clean-up ongoing) | PARSE (reproduction), then core targets |
| B5 | **nnU-Net ResEnc + Skeleton Recall → Voreen → 2 mm rule** | F6 | The baseline the MICCAI reviewers asked for; strongest segmentation | Public | Every target |

Not trained, but run:
- **Musio et al. CoW baseline** (F6, public code and weights): inference on TopCoW only. It defines the CoW graph
  benchmark and costs no training.
- **Berger et al.** stays the pretraining baseline of pillar 2, not an architecture row (unchanged from 16 Nov).

### 3.2 Ablation arms inside our pipeline (they stand in for F2 and F4)

| Arm | Swap | Answers | Status |
|---|---|---|---|
| A1 | Proximity candidates (k nearest neighbours) instead of traced ones | Sobisch, LineGraph2Road | **DONE** as the 16-NN control (single seed, validation): traced is +0.10 Curve F1 on IXI and BRAVA, edge F1 unchanged. To redo on the final configuration |
| A2 | Edge evidence: endpoint features only / hand-crafted path histogram / tube CNN (ours) | Mathys, SAM-Road / Türetken, Mosinska / ours | PROPOSED |
| A3 | Branch-level graph network that prunes the traced graph, instead of per-pair scoring | Zhang et al. 2020, Selvan et al. | DROPPED (17 Nov, user decision): §4.19 of `dense_traced_model_20261102.md` — redundant false edges are 21–36% of false edges, oracle ceiling +0.02–0.04 edge F1; greedy redundancy pruning lowers edge F1 (−0.007 to −0.032) because duplicates usually contain the correct edge and scores do not separate them; remaining errors are node errors |
| A4 | Stage 2 trained on GT nodes instead of predicted nodes | SAM-Road++, Sobisch | PROPOSED |
| A5 | Straight / fixed cubic Bézier / K24 B-spline around the path | Relationformer / BGFormer, DOGE / ours | Straight vs curved DONE with the true graph given; the cubic arm is PROPOSED |

### 3.3 2D twin

- **RelationFormer 2D**: existing.
- **VisAdj** (code public): the closest 2D method; run on OCTA-500 and our retina sets.
- **Morand et al.** (code public, FIVES): optional, as the 2D path classifier.

## 4. Not selected, and why

| Method | Family | Reason | Covered instead by |
|---|---|---|---|
| Vesselformer | F1 | Same mechanism as RelationFormer (queries, Hungarian matching) plus a radius token and patch merging; synthetic data only; no licence. It does not answer the reviewers' request for methods beyond RelationFormer | B1; its patch merger stays in the stitching study (E7) |
| Mathys et al. | F2 | A weaker version of Sobisch for our purpose: at most 32 nodes per patch, Hungarian matching, endpoint-only edge features, two-photon microscopy; no code | B2, and arm A2 (endpoint features) |
| GraphMorph | F1/F3 | No code; 2D | Cited; its tracing between predicted nodes is the same ingredient as ours |
| DeformCL | F7 | Evaluated as segmentation; old Detectron2 / PyTorch3D stack; no licence; coronary and head-neck CT | Cited |
| TopoVST | F5 | A second tracker; preprint under review; code partial | B4 |
| RefTr or Trexplorer Super (the other one) | F5 | One tracker is enough to represent the family | B4 |
| NETracer | F5 | No code | Cited |
| clDice and DSCNet arms | F6 | Loss or convolution variants of the same pipeline as B5 | B5; supplement only if time allows |
| vesselFM | F6 | Not adopted on 16 Nov; can return if a reviewer asks | B5 |
| Türetken, Mosinska, Zhang 2020, Selvan | F4 | No 3D vessel code; reimplementing each would mostly re-test our own candidate generator | Arm A2 (A3 dropped, see above) |
| SAM-Road, SAM-Road++, MaGRoad, LineGraph2Road | F2/F4 | Road-only (excluded on 16 Nov) | Arms A1, A2, A4 |
| Alblas et al., DOST, Su et al. | F3/F5 | CoW- or anatomy-specific trees, or no code | Musio baseline on TopCoW |
| VesselFusion | F7 | No code; no explicit edges | Cited |

## 5. Effect on the plan

- **16 Nov list:** 12 trained baselines. **This proposal:** 5 trained baselines (B1–B5), one inference-only baseline
  (Musio), Berger in pillar 2, and five ablation arms in our own code (A1 is already DONE in its first form).
- **Removed as trained rows:** Vesselformer, Mathys, DeformCL, TopoVST, clDice, DSCNet.
- **Risk 1, the Sobisch reimplementation.** If it does not reproduce its TopCoW number, report it as "Sobisch-style" and
  rely on arms A1, A2 and A4 for the mechanism comparison.
- **Risk 2, unverified details.** Mosinska's classifier input and Zhang 2020's feature aggregation decide how narrow
  the corridor claim is; both papers should be read in full before the ablation design is fixed.

## 6. Decisions for U

1. Accept the five trained baselines, or keep some of the six removed rows.
2. One tracker: RefTr or Trexplorer Super.
3. ~~Whether arm A3 (branch-level pruning network) is worth building.~~ Decided 17 Nov: dropped.
