# Architecture competitors for dense detect-and-trace vessel graphs

Research date: 13 November 2026. Scope: architectures to compare against the current dense node detector, geodesic-Voronoi edge proposal, path-feature connectivity classifier, and learned B-spline geometry. Sources are papers, official proceedings, and author repositories. Priority is our assessment of relevance, not a ranking of independently reproduced accuracy. No experiments were launched.

## Recommended comparison set

Use a compact set covering different mechanisms: **Relationformer, Vesselformer, Vesselpose, a current tree tracker (RefTr or Trexplorer Super), nnU-Net followed by graph extraction, and the new Sobisch et al. decoupled detector/GNN method if implementation becomes available**. TopoVST is a strong additional tracking baseline. Mathys et al. is essential related work on dense graph prediction and limited-label training, even if reproducing it is less practical.

The new Sobisch paper means that **two-stage dense detection plus learned connectivity is not, by itself, a defensible novelty claim**. Our comparison should isolate traced candidate generation, image evidence along paths, and learned compact spline geometry. This is an inference from the architectural overlap described below, not a claim that these components are individually unprecedented.

## Direct and close architectures

### 1. Sobisch et al.: decoupled node localization and edge assignment (SWITCH+, MICCAI 2026)

**Highest new architectural relevance.** A 3D ResNet/FPN detector produces nodes, offsets, and radii on a physical anchor lattice, fused across aligned sliding windows. A gated GNN scores k-nearest-neighbor pairs from detector descriptors and pair geometry. Stage 2 trains on predicted node clouds. A spanning-tree decoder removes cycles and reconnects components; the authors explicitly acknowledge that true Circle of Willis loops cannot be represented. The paper does not describe learned spline edges. Its nodes densely sample centerlines, so node counts and edge metrics require representation-aware comparison with our junction/end/border nodes. Evaluated on TopCoW MRA/CTA. [Official paper](https://papers.miccai.org/miccai-2026-sat/paper/SWITCH_014.pdf), [proceedings page](https://papers.miccai.org/miccai-2026-sat/SWITCH_014.html).

**Practical status:** No official implementation link was located in the paper, proceedings page, or targeted title search. This is a search result, not proof that no implementation exists.

**Our distinguishing comparison:** geodesic candidates and path-aligned features versus local kNN connectivity; continuous spline prediction versus a dense sampled centerline graph; loop-capable output versus forest decoding.

### 2. Vesselpose (MIDL 2026)

Predicts a vessel mask and voxel-wise direction vectors, then reconstructs graphs with direction-guided TEASAR, automated roots, and multi-root processing. This is a particularly relevant learned-field-plus-tracing comparator. It handles multiple trees and closely apposed vessels. The reconstruction is tree-oriented: its false-split postprocessing explicitly rejects an added connection if it creates a cycle. It produces sampled centerline geometry, rather than a learned B-spline head. Benchmarks include synthetic vessels and real pulmonary data, with additional rat-heart micro-CT demonstrations. [Paper](https://arxiv.org/html/2605.00538v1), [MIDL proceedings record](https://mlanthology.org/midl/2026/palaniappan2026midl-vesselpose/).

**Practical status:** [Official MIT repository](https://github.com/Kainmueller-Lab/Vesselpose) includes training, testing, modified TEASAR, and a `trained_models_and_results/mt_syn` directory. Its presence alone does not establish which pretrained weights are usable; contents were not verified.

**Our distinguishing comparison:** learned graph-node detection and edge classification with spline geometry versus dense direction prediction and algorithmic tree reconstruction.

### 3. Mathys et al.: Synthetic Data for Blood Vessel Network Extraction (SynthData workshop, ICLR 2025)

A close dense two-stage predecessor: a 3D U-Net node detector followed by another U-Net-based feature extractor, grid sampling at nodes, MLP processing, and a symmetric full adjacency prediction. The described output is connectivity; no learned edge-curve head is described. This is also directly relevant to our limited-label story: synthetic graph-to-mask-to-image pretraining followed by fine-tuning on five real microscopy patches is reported. Synthetic rendering uses curved geometry, which must not be confused with learning predicted output curves. [Paper, especially methodology and Appendix C](https://arxiv.org/html/2504.11858v1), [author publication record](https://joelmathys.com/publications.html).

**Practical status:** No official code link was located in the paper or author publication links and targeted searches. A reimplementation should be labelled as such.

**Our distinguishing comparison:** geodesic/path-feature edge reasoning and learned B-spline geometry versus endpoint-feature adjacency prediction. Dense detection and synthetic pretraining are shared ideas.

### 4. Relationformer (ECCV 2022)

Query-based image-to-graph transformer with object/node tokens and relation reasoning. It is the essential historical graph-native reference and already underlies our existing baseline implementation. [Paper](https://arxiv.org/abs/2203.10202), [official code, including the 3D `vessel_graph` branch](https://github.com/suprosanna/relationformer).

### 5. Vesselformer (MIDL 2023 conference; PMLR volume published 2024)

Extends the transformer image-to-graph family with radius prediction and whole-volume patch-graph merging. Include it because it is explicitly designed for 3D vessel reconstruction rather than generic image-to-graph prediction. Do not interpret its dense sampled centerline graph edges as our branch-level spline representation. [Official paper](https://proceedings.mlr.press/v227/prabhakar24a/prabhakar24a.pdf), [official training/evaluation code](https://github.com/chinmay5/vesselformer).

### 6. RefTr (MICCAI 2026) and Trexplorer Super (MICCAI 2025)

RefTr uses producer/refiner trajectory prediction with a SWINUNETR-based architecture; Trexplorer Super is the preceding recurrent transformer tree tracker. These represent an important alternative to local graph prediction. They require tree/root handling and should be evaluated on appropriate tree/forest cases with the initialization protocol disclosed. Genuine GT loops should not silently be removed to make a headline comparison favorable. [RefTr final paper](https://papers.miccai.org/miccai-2026/paper/1612_paper.pdf), [RefTr repository](https://github.com/RomStriker/RefTr), [Trexplorer Super paper](https://papers.miccai.org/miccai-2025/paper/0795_paper.pdf), [Trexplorer Super code](https://github.com/RomStriker/Trexplorer-Super).

**Practical status:** RefTr's current README still says code/hyperparameter cleanup is underway. Trexplorer Super has documented training/evaluation commands and is the practical fallback. Prefer the current RefTr architecture if it can be faithfully reproduced; running both is not essential just to increase the baseline count.

### 7. TopoVST (March 2026 preprint; repository says under review)

Uses multi-scale sphere graphs and GNNs to predict tracking directions and vessel radii. A wave-propagation algorithm expands a skeleton tree, with occupancy filtering to suppress revisits. The original initialization derives seeds from a rough nnU-Net segmentation. Real-data experiments cover coronary ASOCA and aortic AortaSeg24 CTA. It is a strong medical tracking comparator, not a learned spline graph model. [Paper](https://arxiv.org/html/2603.14909v1).

**Practical status:** [Official repository](https://github.com/EndoluminalSurgicalVision-IMR/TopoVST) contains sample generation and training/testing commands; its README says example CSV configurations are coming soon. Do not treat public code as a completed reproduction.

### 8. DeformCL (CVPR 2025)

Constructs an adaptive graph template from coarse segmentation, then deforms and unpools it using image features; the refined centerline representation supports segmentation. This is a relevant competitor to broad claims about continuous, image-conditioned vessel geometry. Its reported main task is vessel segmentation, and its connected centerline vertices are different from our compact branch-level B-splines. [Official proceedings](https://openaccess.thecvf.com/content/CVPR2025/html/Zhao_DeformCL_Learning_Deformable_Centerline_Representation_for_Vessel_Extraction_in_3D_CVPR_2025_paper.html), [full method](https://arxiv.org/html/2506.05820v1).

**Practical status:** [Official code](https://github.com/barry664/DeformCL) provides preprocessing, training, and evaluation, with an older PyTorch/Detectron2/PyTorch3D environment. Strong related work; include as an experiment if the continuous-geometry claim is central and adaptation cost is acceptable.

## Essential segmentation and transfer references

- **nnU-Net plus skeleton-to-graph extraction:** necessary practical reference for the image-to-graph task. Use a fixed, documented graph extraction procedure and representation conversion. This is an experimental recommendation, not a single published graph architecture. [Official nnU-Net](https://github.com/MIC-DKFZ/nnUNet).
- **clDice / Skeleton Recall:** topology-oriented training losses, not independent image-to-graph architectures. Pair one with the segmentation baseline if the purpose is to test whether topology-aware voxel training already delivers the gain. [clDice, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_Segmentation_CVPR_2021_paper.html), [Skeleton Recall, ECCV 2024 code](https://github.com/MIC-DKFZ/Skeleton-Recall).
- **vesselFM, CVPR 2025:** pretrained vessel segmentation plus the same graph extraction is especially relevant to the limited-label claim. It is not graph-native. The official README says August 2026 checkpoints include the authors' evaluation set; audit target overlap and checkpoint provenance before any zero-shot or held-out comparison. [Official repository](https://github.com/bwittmann/vesselFM), [README](https://raw.githubusercontent.com/bwittmann/vesselFM/main/README.md).
- **Berger et al., WACV 2025:** cross-domain/cross-dimension training built on Relationformer, so primarily a transfer comparator rather than a new architecture family. [Official paper](https://openaccess.thecvf.com/content/WACV2025/html/Berger_Cross-Domain_and_Cross-Dimension_Learning_for_Image-to-Graph_Transformers_WACV_2025_paper.html), [official code](https://github.com/AlexanderHBerger/cross-dim_i2g).

## Priority comparator for the 2D experiments: VisAdj (CIKM 2026)

Uses a SAM-family backbone, dense node map, adaptive neighbor sampling, and a line-graph transformer. Its candidate feature extraction learns a quadratic Bézier midpoint offset and samples along the resulting curved path (§4.1.3). The target is adjacency, rather than supervised B-spline edge geometry. Thus curved-path feature sampling is already prior work; the distinction should concern our specific 3D geodesic candidate construction and learned spline graph representation. Tested on 2D OCTA500, roads, and diagrams. A 3D port would be an adaptation, not the published method. [Paper](https://arxiv.org/html/2608.21825v1), [official code](https://github.com/Jiahao-Xie-86/VisAdj), [README](https://raw.githubusercontent.com/Jiahao-Xie-86/VisAdj/main/README.md). Code contains training and inference scripts; not executed in this survey.

## Adjacent methods: cite selectively rather than force into the 3D main table

- **VesselTok, ECCV 2026:** graph/centerline-point-conditioned latent representations, occupancy reconstruction, graph generation, and completion/link prediction. The published input task differs from raw angiogram-to-graph extraction, despite the word reconstruction in its title. [Paper](https://arxiv.org/abs/2603.18797), [official code](https://github.com/chinmay5/vessel_tok).
- **PPCAR-Net, October 2026 preprint:** segmented sparse X-ray views to 3D coronary branches, with B-spline trajectories and radius profiles. Different input and reconstruction problem, but relevant to the scope of any claim that predicting spline vessel geometry is new. [Paper](https://arxiv.org/abs/2610.09383).
- **FPG-Seg, October 2026 preprint:** annotation-free 2D retinal segmentation using Frangi pseudomasks, Bayesian probability maps, topology-aware graph reconstruction, and a final segmentation model. Graph reconstruction supplies an intermediate training mask. It is secondary related work for our 2D/limited-label setting, not a main 3D graph-native comparator. [Paper](https://arxiv.org/html/2610.22259v1).

## Fair comparison requirements

These are recommendations for our experiments, not claims from competitor papers.

1. Train on identical subject splits and report additional inputs, initialization, and pretraining data. Root and segmentation priors need an explicit protocol.
2. Compare branch topology and sampled geometry in a common physical coordinate system. Dense degree-2 samples must not be treated as equivalent to our junction/end/border nodes without conversion.
3. Report curves from each method's native output before optional spline fitting. Post-hoc spline fitting for a competitor must be labelled; adding a learned spline head creates an adapted baseline.
4. Keep loop-capable graphs and forest-constrained methods distinguishable. Report both shared-subset and full-task limitations without altering GT assumptions silently.
5. Use a common threshold-selection protocol, sufficient published training schedules, and measured runtime/memory. Published scores on different datasets or graph definitions do not establish the ranking on ours.

## Search limitations

This is a targeted primary-source survey rather than an exhaustive systematic review. Code availability is a dated observation; public code was inspected but not installed or executed. Missing links and incomplete configuration files should be recorded as reproducibility limitations, not interpreted as poor method performance. The existing 4 November literature note remains unchanged.
