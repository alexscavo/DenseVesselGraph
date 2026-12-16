# Node recall, step 0: where thin-vessel nodes are lost, and whether labels set the limit (15 Dec 2026)

Status: **PRE-REGISTERED** (written 15 Dec 2026 before any D1 / D2 / D3 result). Results are appended below the
rules; the rules above them are not edited after the first result (amendments are dated and marked).
User request (15 Dec): "let's start with step 0" of the node-recall discussion (ideas A-D, PROPOSED, summarised at
the end).

Shorthand:
- **G2** = the adopted 2 mm GT (volume graph simplified at 2 mm, `stitch_select_20261202.gt_of`), the GT every edge /
  node F1 is scored on. **G0** = the raw GT graph (`graphs/adaptive`), whose degree != 2 nodes are the node set of
  today's `thin_node_recall` (`t1_ixi_eval_20261211._gt_world_with_radius`).
- **thin** = GT radius < 3 voxels (IXI 1.4 mm as in `thin_node_recall`; PARSE 1.5 mm). Radii as in that metric
  (native mask EDT ridge for IXI, GT radii for PARSE), node radius = radius of the nearest raw GT sample.
- **lenient hit** = a decoded peak >= t within max(2 mm, r) of the GT node (today's `thin_node_recall`); **strict
  hit** = one-to-one 2 mm Hungarian match (the node F1 rule).
- **t** = the reference operating point: IXI `iso_sig` 0.25 (`bidir_reselected`, chosen on train16), PARSE `sig` 0.20
  (chosen on its 8 validation volumes, `bidir_compare_20261212`).
- Node classes on G2: **terminal** (degree 1, > 3 voxels from the volume box), **border end** (degree 1, within 3
  voxels of the box), **junction** (degree >= 3).

## Why (context, measured earlier)

- Training-patch node recall of the IXI control is flat from 30k to 60k updates (0.757 / 0.752 / 0.750 / 0.753) and
  training-patch node F1 (0.783) equals validation (0.761): not under-training, not a generalisation gap
  (`spline6_unet_wide_t1_iso_sig_r1211/learning-curve.jsonl`).
- Three node-loss changes (PU, vote, terminal bag; `node_literature_20261126.md`) moved the operating point along the
  same precision-recall curve.
- Thin-node recall moves +0.096 with the node threshold alone (0.30 -> 0.25, `scale_normalisation_20261209.md`).
- With clean synthetic labels the same model finds terminals and junctions at ~0.9 (§4.14 of
  `dense_traced_model_20261102.md`; older recipe).

Hypothesis under test (H_L, not established): on real data the node labels at thin vessels are only partly
consistent with the image (annotations stop where vessels continue; thin vessels left unlabelled), and this, not the
architecture, sets most of the thin-node gap.

## D1: what kind of thin nodes are missed, and why (CPU, existing models; validation, descriptive)

Data: one GPU fuse per volume with the reference decode settings plus `--save-heat` (new opt-in flag of
`direction1_volume_decode_20261202.py`: flip-averaged node heat as uint8 and every 5^3-NMS peak >= 0.02), launcher
`cluster/jean_zay/node_recall_heat_gpu.slurm`. Models: IXI `traced_unet_wide_t1_iso_sig_r1211` (val26, train16) and
PARSE `traced_unet_wide_t2_sig_r1210` (val8, gate15). Check before any analysis: the saved peaks >= t must equal the
reference decodes' nodes at t (same count, max position difference < 1e-3 mm).

Per GT node (G2 and G0): class, radius (node; for junctions also the thinnest and thickest incident branch), lenient
and strict hit at t, and for each lenient miss one cause:
- **C1 sub-threshold peak**: the best peak within max(2 mm, r) has score in [0.02, t) (reported in bins 0.02-0.05,
  0.05-0.10, 0.10-0.15, 0.15-t);
- **C2 heat without a peak**: no peak >= 0.02 there, but max heat >= 0.02;
- **C3 no heat**: max heat < 0.02;
and for strict-only misses **C0 shared peak** (a lenient hit whose peak is matched to another GT node).
Crossed with **map on** (averaged centreline map >= 0.5 within 1 mm of the node).
Threshold-free readout: thin recall (lenient and strict) at the score threshold where node precision (strict, G2) is
0.70 / 0.75 / 0.80, from the full peak list.

Pre-registered reading (applies to validation, both datasets reported separately):
- **A (stop decision for open branches)** is supported if non-border terminals are >= 50% of thin strict misses at t
  and >= 60% of those have the map on.
- **B (node rescoring)** has a target if C1 with score >= 0.05 is >= 50% of thin lenient misses, and D2 does not
  classify the competing peaks as mostly unannotated vessel (below).
- **C (representation / training recipe)** is indicated if C3 with map off is >= 30% of thin lenient misses.
- G0 vs G2: the share of today's `thin_node_recall` misses that are G0 nodes absent from G2 (hairs, merged junction
  pairs) is reported; the metric is rescored on G2.

## D2: what the threshold competes against (CPU; validation, descriptive)

Peaks in the band [0.10, t) (what lowering the threshold would add) and peaks >= t that are strict false positives,
each classed once, first match wins:
- **F1 duplicate**: within max(2 mm, r) of a G2 node matched to another peak;
- **F2 on GT centreline**: within max(1.5 mm, r) of a G2 centreline sample (a mid-vessel node);
- **F3 past a GT end**: off GT, within 10 mm of a G2 terminal, map on at the peak (annotation-stop candidate);
- **F4 unannotated vessel**: off GT, map on, and image vesselness (Frangi, sigmas 1, 2, 3 voxels, bright tubes, in a
  25^3 crop around the peak, max within 1 voxel) >= the 10th percentile of the same measure at the strict-true peaks
  of the dataset;
- **F5 map on, not tube-like**; **F6 map off**.
Band peaks that are strict hits are counted as **true** (the band's precision).

Pre-registered reading: if F3 + F4 >= 50% of the false band peaks, lowering the threshold mostly finds vessel that
G2 does not label; then node-recall ideas must be judged on clean labels (D3, SyntheticMRI) or expert-traced GT
(BRAVA, TubeTK) as well, and an architecture gain cannot show fully on IXI / PARSE. If F2 or F6 dominate (>= 50%),
the competition is model error and B has a target. Caveats fixed in advance: Frangi also responds to veins / sinuses
(MRA) and bronchial walls / veins (CT); the model's map is not independent of the model.

## D3: does label incompleteness reproduce the real-data signature? (GPU, SyntheticMRI; validation patches)

Arms, all with the locked recipe (`option_a_20261213.sh`: stage 1 60k updates, `unet_wide`, seed 364505,
`--sigma-radius-scale 0.5`; stage 2 7.5k with the radius head; evaluation `--flip-average --flip-average-edges
--nms 5`), thresholds chosen on each arm's own (degraded) training monitor, as real data forces:
- **clean**: the existing `SyntheticMRI-simp2-radius` / `traced_unet_wide_optA_r1213` (same recipe and seed);
- **trunc**: training-patch GT degraded by tip truncation only;
- **trunc_drop**: tip truncation + omission of thin terminal branches.

Degradation (`scripts/degrade_graph_caches_20261215.py`; applied to the training patches; the validation patches of
the training entry are the clean ones; a degraded copy of the validation patches, made with the same rule and other
seeds, is used only for readout R2):
- **truncation**: every free terminal (degree 1, not boundary, not an inserted anchor) is cut back along its branch,
  with probability 0.4, by L ~ U(2, 8) mm (IXI: the model's map runs >= 4 mm past 36-47% of GT tips, reach quartiles
  2-7 mm, `parse_dvg_20261128.md` "Label limit at vessel ends");
- **omission** (trunc_drop only): a junction-to-terminal branch with median radius <= 1.0 mm (one voxel) is deleted
  with probability 0.5;
- then the adopted 2 mm simplification and contraction (`simplify_graph_caches_20261110.simplify_cache`), and the
  radii of the new guides and nodes from the nearest original path sample (no EDT recomputed);
- deterministic per patch (seed = hash of the sample id); decisions are independent across overlapping patches
  (no patch positions are stored for SyntheticMRI), a known difference from real annotations, which are consistent
  within a volume.
Patch images are untouched (hard links).

Readouts (`pu_finetune_compare_20261126.py`, subject-paired bootstrap, each arm vs clean, own and shared thresholds,
plus the training-monitor values):
- **R1** against the clean validation GT; **R2** against the degraded validation GT.
- Primary: terminal recall and node F1; secondary: junction recall, best node F1 of the threshold sweep, training
  monitor vs validation node F1.

Pre-registered reading:
- **Signature reproduced** (supports H_L) if, in R2, the degraded arm's terminal recall is >= 0.25 below the clean
  arm's (clean on clean GT) and training-monitor node F1 is within 0.03 of validation.
- R1 then separates two cases:
  - terminal recall vs clean GT stays >= 0.15 above R2: the model still finds true ends; the evaluation GT is the
    main ceiling, and measured recall on IXI / PARSE understates the model;
  - it drops about as much as R2: training on incomplete labels suppresses the heat itself; training-side fixes
    (label-noise-robust losses, idea D) have a target.
- **Not reproduced** (R2 terminal drop < 0.10): incompleteness of this size does not explain the real-data gap;
  the cause is in the images or the model, and A-C remain the candidates.
- Single seed per arm; synthetic images make ends easier to see than real ones, so a reproduced signature is
  evidence for H_L, not proof for real data.

## Ideas this step decides between (PROPOSED, discussion of 15 Dec)

- **A.** Stop decision for open branches in stage 2: dead-end arms of the traced regions as candidates, corridor
  features, P(terminal edge) + a categorical over positions for the tip.
- **B.** Second-stage node rescoring of low-score peaks with local features and traced-edge context; gate on frozen
  features first.
- **C.** nnU-Net training ingredients for the centreline / heat channels (deep supervision, FN-weighted Tversky or
  Skeleton Recall, larger patch).
- **D.** Label-noise-robust node training, only if D3 says the training labels suppress the heat.

## Jobs

Ledger with every id: `experiments/node_recall_step0_20261215/jobs.txt`.
- Heat: smoke 1931668 / 1931669 (saved peaks >= t equal the reference decodes' nodes at every threshold, 0 mm);
  full IXI 1931877, PARSE 1931960. D1 / D2: IXI 1932189, PARSE 1932190.
- D3: degraded caches 1932407 (identity check on 200 patches: 0 mismatches, radii identical; degraded centrelines
  within 0.025 mm of the original polylines); plan entries `SyntheticMRI-degtrunc`, `SyntheticMRI-degtruncdrop`
  (backup `plan.before-degraded-entries-20261215.json`); smoke 1933325 -> 1933327, 1933329 -> 1933330 (COMPLETED);
  full trunc 1933836 -> 1933837, truncdrop 1933838 -> 1933839; readout 1933868.

## Results

(appended below as each part finishes)

### D1 / D2, IXI (DONE 15 Dec, job 1932189; `experiments/node_recall_step0_20261215/d1d2_ixi_{val,train16}.json`)

Model `traced_unet_wide_t1_iso_sig_r1211`, t = 0.25 / e = 0.85; single model, single seed. Checks: the analysis
reproduces today's `thin_node_recall` (0.6424) and the volume node F1 (0.6479) exactly; every volume's saved peaks
equal the reference nodes. train16 gives the same picture as val26 (numbers below are val26; train16 in the JSON).

**Today's metric mixes in nodes the GT definition removes.** 40% of the thin misses of `thin_node_recall` (1,484 of
3,707) are raw-GT nodes with no 2 mm-GT node within 2 mm (hairs and split junctions of §4.14). On the raw nodes that
the 2 mm GT keeps, lenient thin recall is 0.716 instead of 0.642.

On the 2 mm GT (G2), by class (thin = r < 1.4 mm), recall lenient / strict detection / official (graph):

| | n | lenient | strict detection | graph | map on |
|---|---|---|---|---|---|
| thin terminal | 2,538 | 0.496 | 0.468 | **0.291** | 0.905 |
| thin junction | 2,757 | 0.889 | 0.848 | 0.828 | 0.999 |
| thin border end | 293 | 0.778 | 0.775 | 0.590 | 0.939 |
| thick, all classes | 512 | 0.859 | 0.801 | 0.768 | 1.000 |

By node radius (graph recall): < 0.7 mm 0.314 (n 2,358), 0.7-1.4 mm 0.760, 1.4-2.8 mm 0.784. Junction recall barely
depends on the thinnest incident branch (0.80 below 0.7 mm vs 0.84 for 0.7-1.4 mm); thick/thin branch ratios at IXI
junctions are small (median 1.2-1.4), so the "thin branch off a thick parent" case is rare here.

Causes of the 2,393 thin graph misses: C1 sub-threshold peak 1,217 (score 0.15-0.25: 850), C2 heat without a peak 426,
C3 no heat 8, C0 shared peak 183, **C4 detected but not in the scored graph 559** (no kept edge; 449 of them terminals).
Map on at 97% of the misses.

Pre-registered rules (val26):
- A: terminals are **75%** of thin strict misses (rule >= 50%), map on at **87%** of those (rule >= 60%): **supported**.
- B: C1 >= 0.05 is **72%** of thin lenient misses (rule >= 50%); D2 below: F3 + F4 = 34% (< 50%): **B has a target**.
- C: C3 with map off **0.5%** (rule >= 30%): **not indicated** on IXI.

Threshold-free: at node precision 0.70 / 0.75 / 0.80 thin strict recall is 0.600 / 0.565 / 0.512.

D2: the band [0.10, 0.25) holds 14,336 peaks over 26 volumes, of which **1,167 are true (precision 0.081)**. The false
ones: F2 on the GT centreline (mid-vessel peaks) 43%, F3 past a GT end 18%, F4 unannotated vessel 16%, F6 map off
18%, F1 duplicate 2%, F5 3%. Strict false peaks at t (97 per volume): F2 51%, F3 26%, F4 16%. Neither reading rule
fires (F3 + F4 = 34% < 50%; the largest single class F2 = 43% < 50%).

Reading (single model, validation, descriptive):
- On IXI the thin-node problem is the vessel-end problem: thin terminals are found at 0.29 in the scored graph against
  0.83 for thin junctions, and the model's own map covers 90% of them.
- About a quarter of the terminal losses are not detection: the peak exists (strict detection) but no edge to it is
  kept, so the 2 mm cleaning drops it. This is an edge-side loss on short end branches.
- Lowering the threshold cannot recover the rest cheaply: 92% of what it adds is false, mostly mid-vessel peaks on
  annotated vessels (F2), then vessel the GT does not label (F3 + F4).

### D1 / D2, PARSE (DONE 15 Dec, job 1932190; `experiments/node_recall_step0_20261215/d1d2_parse_{val,gate}.json`)

Model `traced_unet_wide_t2_sig_r1210`, t = 0.20 / e = 0.50; val8 and the 15 gate volumes (held-out training patients);
single model, single seed. **Check, amended 15 Dec:** the reference 0.5543 written above for PARSE val is the node F1 of
the 15 gate volumes (`scale_normalisation_20261209.md`, bidir table "15 gate vols"), my error in the pre-registration.
The gate run reproduces it exactly (0.5543); the val run reproduces the documented val edge F1 (0.3223). Saved peaks
equal the reference nodes on every volume. PARSE's raw GT nodes all have a 2 mm-GT node within 2 mm (G0 = G2 here).

| (thin = r < 1.5 mm) | val n | val graph recall | val map on | gate n | gate graph recall | gate map on |
|---|---|---|---|---|---|---|
| thin terminal | 5,170 | **0.214** | 0.559 | 5,702 | **0.384** | 0.800 |
| thin junction | 3,295 | 0.694 | 0.985 | 2,962 | 0.785 | 0.989 |
| thick, all classes | 1,354 | 0.662 | 0.959 | 2,319 | 0.679 | 0.957 |

Causes of the thin terminal graph misses (val / gate): C2 heat without a peak 45% / 35%, C1 sub-threshold peak 42% /
44%, C4 detected but not in the graph 11% / 20%, C3 no heat 1.6% / 0.7%. Map on at the missed terminal: 44% (val) /
65% (gate); among C2 misses only 38% / 62%.

Pre-registered rules (val / gate):
- A: terminals 80% / 85% of thin strict misses (>= 50%: met); map on at 44% / 68% of those (>= 60%: **not met on val,
  met on gate**).
- B: C1 >= 0.05 = 45% / 51% of thin lenient misses (rule 50%: borderline); F3 + F4 = 27% / 31% (< 50%).
- C: C3 with map off 1.4% / 0.8% (rule 30%: not met).

D2: band [0.10, 0.20) precision 0.16 / 0.11; false band peaks F2 43% / 36%, F6 23% / 27%, F3 + F4 27% / 31%. Strict
false peaks at t: 595 / 481 per volume, F2 59% / 48%.

Reading (single model, descriptive):
- As on IXI, the thin-node problem is the vessel-end problem (terminals 80-85% of thin misses; thin junctions 0.69-0.79).
- Unlike IXI, a large share of the missed PARSE ends lie where the model's own map has already stopped (val 56% map
  off within 1 mm of the GT tip), with some heat but no peak there: the fading ends seen on 3 Dec ("Label limit at
  vessel ends"). An end decision along the predicted map (idea A) cannot reach those; the map itself would have to go
  further (idea C territory). Rule C as written (no heat and map off) does not capture this case; it is reported here
  as a descriptive observation, not as a rule outcome.
- val8 is clearly harder than the gate volumes (thin terminal recall 0.21 vs 0.38); 8 volumes, so treat the split
  difference as volume variance until more volumes are read.
- Junctions on PARSE do depend on branch asymmetry: thinnest branch < 0.75 mm (thick/thin ratio 1.8) 0.67 vs 0.78 for
  0.75-1.5 mm on val (gate 0.77 vs 0.77: not reproduced), and junctions with a thinnest branch >= 3 mm are found at
  0.29-0.38 (the known thick-vessel problem).

### C4 follow-up, IXI (DONE 15 Dec; login node, `$SCRATCH/tmp/c4_check.py`, val26, exploratory after D1)

Detected thin terminals that are not in the scored graph (456): best traced edge with P(edge) in [0.5, 0.85) 55%,
< 0.5 25%, only 16-NN pairs (dropped by the traced-only rule) 15%, no saved pair 4%, kept edge but removed by cleaning
< 1%. Median best P(edge) 0.63 against the edge threshold 0.85; the traced edges are short (arc quartiles 5.4 / 10.8 /
18.6 mm). The edge head is systematically less confident on terminal edges than the global threshold requires.

### Thin / thick node recall on the 2 mm GT added to the IXI evaluations (DONE 15 Dec; user: "do just 1")

`t1_ixi_eval_20261211.g2_node_hits`, called by `t1_ixi_eval_20261211._eval_one` and `bidir_compare_20261212._ixi_eval_one`
(so also by `stage1_ablations_eval_20261214.py`): new keys `thick_node_recall_g2` / `thin_node_recall_g2` (same hit rule
as the old keys, GT nodes = the 2 mm GT that node / edge F1 use), added to `KEYS` / `IXI_KEYS` so they get paired
bootstrap contrasts. The old raw-GT keys are unchanged, so every documented number stays reproducible. Verified on the
control (val26, 0.25 / 0.85, login node): old keys 0.8225 / 0.6424 unchanged, edge / node F1 0.4685 / 0.6479; new keys
thick 0.8594, **thin 0.7045** (equal to D1). Report the `_g2` keys from now on. PARSE needs no change (its raw GT nodes
all lie within 2 mm of a 2 mm-GT node). Pre-edit copies: `$SCRATCH/tmp/{t1_ixi_eval_20261211,bidir_compare_20261212}.before-g2.py`
(both scripts are untracked in git).

User decision (15 Dec): **idea A (learned stop / end decision) is not pursued.** Learning where each dataset's
annotators stop would fit an annotation convention per dataset, not vessels.

### Where the missed GT nodes and edges go (DONE 15 Dec, job 1940887; `experiments/node_recall_step0_20261215/miss_breakdown_<ds>_<split>.json`)

User question (15 Dec): are we missing sub-2 mm nodes / edges that the cleaning prunes, unconnected nodes that the
cleaning prunes, or something else? `scripts/node_miss_breakdown_20261215.py`: each 2 mm-GT node missing from the
official scored graph gets one cause (M1a no peak >= t, sub-threshold peak; M1b no peak >= t, no separate peak or no
heat; M2 peak shared with another GT node; M3 peak matched but no kept edge, so the cleaning drops it; M4 peak with a
kept edge removed by the 2 mm cleaning; M5 kept but matched differently). Checks: the breakdown reproduces the
scorer's node recall and edge TP exactly on every split. Single model per dataset, single seed.

Share of the missed GT nodes (all classes):

| | node recall | M1a sub-threshold | M1b no peak | M2 shared peak | M3 no kept edge | M4 sub-2 mm cleaning |
|---|---|---|---|---|---|---|
| IXI val26 | 0.588 | 50% | 19% | 8% | 22% | 0.8% |
| IXI train16 | 0.584 | 50% | 22% | 7% | 20% | 0.5% |
| PARSE val8 | 0.437 | 45% | 43% | 2% | 9% | 0.2% |
| PARSE gate15 | 0.555 | 44% | 37% | 4% | 15% | 0.3% |

- **The sub-2 mm cleaning of the predicted graph is not the problem**: it removes a node with a kept edge for 0.2-0.8%
  of the misses (IXI val: 35 nodes removed this way in 26 volumes).
- **Unconnected nodes pruned (M3) are the second cause**: 22% of the misses on IXI (25% of terminal misses, 44% of
  border-end misses), 9-15% on PARSE. Pruning them is still a net gain in precision: of the isolated nodes the cleaning
  removes, 35% (IXI val, 585 of 1,679) and 28-29% (PARSE) were correct, the rest false.
- **The main cause is detection (M1): no peak above the node threshold** at 69-72% of the misses on IXI and 81-88% on
  PARSE, mostly terminals. Shared peaks (M2) matter for junctions only (IXI: 25% of junction misses).
- Edges (val): of the GT edges, 41% (IXI) / 28% (PARSE) are found, 14% / 5% have both ends in the graph but no edge
  between them (longer edges, median 15-17 mm), and 45% / 66% miss an endpoint, mostly for an M1 reason.

False peaks at the operating point (D2 classes, detection level, before edges): mid-vessel peaks on annotated vessels
51% (IXI val) / 59% (PARSE val) / 48% (PARSE gate); past an annotated end 26% / 21% / 26%; elsewhere on unannotated
vessel-like structure 16% / 13% / 16%; duplicates 5-7%; off the map ~1%. Overshoot past annotation ends is a minority
of the false peaks; mid-vessel peaks are the largest class (not checked: how many of them sit at unannotated side
branches).

### Why ends get no peak above threshold (DONE 15 Dec, job 1942054; `experiments/node_recall_step0_20261215/end_mechanism_<ds>_<split>.json`)

User question (15 Dec): why does "no peak above threshold" happen, and is there a fix that does not depend on the
dataset or its annotation conventions? `scripts/end_mechanism_20261215.py`: every non-border terminal of the 2 mm GT,
followed 8 mm inward along its branch and extrapolated 5 mm past the tip along the end tangent (0.5 mm samples). Image
**visibility** (independent of model and labels) = (intensity - median intensity on a shell at r + 1.5 mm) / the same
contrast 3-8 mm inward on the branch; 1 = looks like the vessel further in, 0 = background. Mechanisms of the misses
without a peak >= t (first that applies): early_stop (a peak >= t 2-8 mm inward), beyond (a peak >= t 2-5 mm past the
tip), low_at_tip (best peak at the tip in [t/2, t)), weak_at_tip ([0.02, t/2)), smeared (heat, no peak), nothing.
Terminals with a peak >= t that were shared or pruned are listed apart. Single model per dataset; descriptive.

Share of all missed terminals:

| | IXI val | IXI train16 | PARSE val | PARSE gate |
|---|---|---|---|---|
| terminals (found) | 2,584 (759) | 1,522 (410) | 5,179 (1,107) | 5,718 (2,190) |
| early_stop (model ends ~4.5 mm inward) | 24% | 24% | **46%** | **39%** |
| low_at_tip (peak at the tip, 0.13-0.22) | 27% | 31% | 15% | 18% |
| weak_at_tip / smeared / nothing | 14% | 14% | 24% | 15% |
| beyond (model ends 2-3 mm past the tip) | 6% | 5% | 4% | 8% |
| peak >= t but pruned (no kept edge) / shared | 29% | 26% | 11% | 20% |

Image and model profiles along the branch, medians (s = mm from the tip, positive inward; IXI val):

| s (mm) | -3 | -2 | -1 | 0 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| visibility, found tips | 0.01 | 0.12 | 0.44 | 0.88 | 0.90 | 0.96 | 1.00 |
| visibility, missed tips | 0.02 | 0.16 | 0.50 | 0.89 | 0.91 | 0.94 | 1.00 |
| heat, found / missed | 0.00 / 0.00 | 0.02 / 0.01 | 0.07 / 0.05 | 0.25 / 0.14 | 0.17 / 0.11 | 0.13 / 0.11 | 0.09 / 0.09 |
| map, found / missed | 0.00 / 0.01 | 0.16 / 0.16 | 0.71 / 0.61 | 0.93 / 0.85 | 0.96 / 0.91 | 0.97 / 0.94 | 0.98 / 0.96 |

PARSE val, missed vs found: visibility at the tip 0.65 vs 0.73 (2 mm inward 0.85 vs 0.92), map at the tip 0.23 vs 0.77,
heat 0.08 vs 0.17.

Ranking at the operating point (peaks >= t; strict-true terminal / junction peaks vs strict-false peaks), AUC:
terminals vs false **0.615 (IXI val), 0.614 (IXI train16), 0.485 (PARSE val), 0.535 (PARSE gate)**; junctions vs
false 0.896 / 0.909 / 0.807 / 0.852.

Reading (single model per dataset, descriptive):
- **On IXI the missed ends are visible ends, image-wise like the found ones.** The contrast profiles of found and missed
  tips are the same, and in both the vessel fades into background within ~2 mm past the annotated tip; only 5-6% of
  misses look like a vessel continuing past the annotation (model ends 2-3 mm further, visibility past the tip ~0.5).
  So on IXI the "annotation stops early" explanation does not account for most misses. Caveat: the outward profile
  follows the straight end tangent, so a continuation that bends sharply is under-counted.
- **The model's node heat does not separate true ends from false peaks** (AUC 0.49-0.62), while it separates junctions
  well (0.81-0.91). Missed tips carry about half the heat of found ones at the same visibility. This is why no node
  threshold, loss reweighting (PU, bag) or decoding change recovered ends: they move the operating point along a
  ranking that carries little information about ends.
- **On PARSE the main mechanism is an early stop in still-visible vessel**: the model's last node and its centreline
  map end ~4.5 mm before the annotated tip while the vessel is still at ~0.6-0.65 visibility there (a sensitivity
  failure on faint thin vessel; this is the "fading ends" of 3 Dec, now measured on the image).
- Caveats: AUCs are restricted to peaks >= t (a compressed score range), so they compare classes under the same
  selection rather than measure absolute separability; visibility uses a fixed shell (r + 1.5 mm) and may mix in
  neighbouring vessels in dense PARSE lung.

### D3, SyntheticMRI label degradation (DONE 15 Dec; stage 1 1933836 / 1933838, stage 2 1933837 / 1933839, readout 1933868; `experiments/node_recall_step0_20261215/d3/compare_{trunc,truncdrop}_*_{R1,R2}.json`)

The test asks whether incomplete labels can produce the real-data signature. Models are trained on degraded training
patches and compared with the clean model `SyntheticMRI-simp2-radius/traced_unet_wide_optA_r1213` (same recipe and
seed). Evaluation covers 480 validation patches from 13 subjects, with a subject-paired bootstrap.

Thresholds come from each arm's own training monitor, on degraded GT for the degraded arms: clean 0.40 / 0.90,
trunc 0.35 / 0.85, truncdrop 0.35 / 0.85. The tables use these thresholds ("own"); deltas are given with 95% CIs.

R1, scored against the clean validation GT:

| arm | node F1 | node recall | terminal recall | junction recall | edge F1 |
|---|---|---|---|---|---|
| clean | 0.932 | 0.906 | 0.904 | 0.884 | 0.840 |
| trunc | 0.925 (-0.007 [-0.010, -0.004]) | 0.896 | 0.856 (-0.047 [-0.058, -0.039]) | 0.880 (-0.005) | 0.819 (-0.021 [-0.027, -0.017]) |
| truncdrop | 0.909 (-0.023 [-0.027, -0.020]) | 0.863 | 0.761 (-0.143 [-0.160, -0.123]) | 0.842 (-0.042 [-0.049, -0.035]) | 0.781 (-0.059 [-0.066, -0.053]) |

R2, scored against the degraded validation GT (each degraded arm against its own degradation rule):

| arm | node F1 | node precision | terminal recall | off-GT FP / patch |
|---|---|---|---|---|
| clean, on trunc GT | 0.851 | 0.850 | 0.651 | 2.13 |
| trunc | 0.849 | 0.852 | 0.623 | 2.06 |
| clean, on truncdrop GT | 0.837 | 0.819 | 0.661 | 2.39 |
| truncdrop | 0.836 | 0.837 | 0.570 | 2.00 |

Training monitor (degraded training GT) vs R2 validation node F1: trunc 0.853 vs 0.849; truncdrop 0.838 vs 0.836
(clean: 0.938 vs 0.932).

**Pre-registered reading: the signature is reproduced, and the evaluation GT is the main ceiling.**
- Terminal recall in R2 is 0.280 (trunc) and 0.334 (truncdrop) below the clean arm on clean GT (0.904), which is at
  least 0.25. The training monitor matches validation within 0.03 for both arms.
- R1 minus R2 terminal recall is 0.233 (trunc) and 0.191 (truncdrop), at least 0.15 in both arms. So the
  "evaluation GT is the main ceiling" case applies.

What lies beneath the rule (descriptive; single seed per arm; synthetic images):
- **Most of the drop comes from the GT alone.** The clean model, unchanged, loses 0.25 / 0.24 terminal recall and
  0.11 / 0.14 node precision when scored on degraded GT. Its off-GT false positives rise from 0.45 to 2.13 / 2.39 per
  patch. So 79-81% of the "false" nodes it is charged with under the degraded GT are true nodes on vessel the GT
  dropped. Under incomplete GT, precision and recall understate a correct model by about this much.
- **Training on truncated labels costs a little; training on omitted branches costs more.**
  - Truncation alone costs 0.047 terminal recall against clean GT.
  - Omitting thin terminal branches costs 0.143 terminal recall and 0.042 junction recall: a dropped branch also
    removes its junction, and the model learns to skip some thin branches.
  - So idea D (label-noise-robust training) has a target when labels omit branches, and only a small one when they
    stop early.
- **The suppression is mostly a downward shift of the end heat, recovered by the monitor-chosen threshold.**
  - At the clean model's node threshold (0.40), the degraded arms lose 0.20 (trunc) / 0.35 (truncdrop) terminal
    recall against clean GT, instead of 0.05 / 0.14 at their own 0.35.
  - Their node-recall curves fall much faster above 0.40: clean GT, t = 0.45, gives 0.74 / 0.70 against 0.90 for the
    clean model.
  - So incomplete labels push true-end scores into the band just above the threshold. They do not remove the peaks.
- Limits:
  - Degradation decisions are independent across overlapping patches, whereas real annotators are consistent within a
    volume. The magnitudes (p 0.4, 2-8 mm; p 0.5 omission at r <= 1 mm) are set from IXI measurements, not fitted.
  - Synthetic ends are cleaner than real ones.
  - This shows that incomplete labels *can* produce the real-data signature. It does not show that they do on
    IXI / PARSE. The end-mechanism readout above found IXI missed tips image-wise like found ones, with only 5-6%
    "beyond". So on IXI the label explanation can at most be partial, unless the annotation stops sit exactly where
    the vessel fades. Whether degraded training also flattens the end-vs-false ranking (the AUC 0.49-0.62 seen on
    real data) is not measured here; that needs heat dumps of the D3 arms (PROPOSED, cheap).
- Consequences for the running A / B test (`end_fixes_20261215.md`):
  - If IXI / PARSE labels are incomplete, any gain in end sensitivity shows up partly as lost precision against
    their GT.
  - The pre-registered verdict, which uses Edge F1 and G2 thin recall on real GT, is therefore conservative for
    recall-raising arms.
  - A SyntheticMRI clean-GT check of the same arms would measure the gain without this bias (PROPOSED).

## Decision (user, 15 Dec 2026 evening): architecture frozen; vessel ends a documented limitation

- After D1-D3, the miss breakdown, the end mechanism and the A / B test (`end_fixes_20261215.md`), the user agreed:
  freeze the architecture now and treat missed vessel ends as a documented limitation.
- B (`--centreline-loss tversky_ds`) is kept as OPTIONAL and off by default. A and AB are not adopted.
- What stays open: no peak above threshold at thin vessel ends (69% of IXI misses, 81-88% of PARSE misses; thin terminal
  recall 0.29 on IXI). Also open: detected nodes whose edge falls just under the edge threshold (22% / 9-15%).
- What the paper can state, with evidence:
  - sub-2 mm GT detail is a scoring artefact (G2 rescoring);
  - ends fade in the image and the end score has little ranking information (AUC ~0.6);
  - incomplete labels understate end recall (D3).
- Conditional follow-up (PROPOSED, only if the competitor comparison shows that ends are where we lose): a second-stage
  rescorer of low-score peaks and just-dropped edges using traced-vessel context (idea B of this doc).

## Candidate ceiling and separation: hysteresis or a second "final" head? (DONE 16 Dec 2026; jobs 2015433 / 2015434)

User question (16 Dec): keep low-score candidates (hysteresis-like) and decide among them with a second head, or a
second threshold? Measured on the frozen model (single model, validation, descriptive), CPU only, from the saved
reference decodes: `scripts/candidate_ceiling_20261216.py`, `cluster/jean_zay/candidate_ceiling_cpu.slurm`, results
`experiments/node_recall_step0_20261215/candidate_ceiling_{ixi,parse}_val.json`. Candidates = peaks >= the node
threshold t, at the operating point and at the lowest saved threshold (IXI 0.15, PARSE 0.10; traced edges saved down to
P = 0.05). Node oracle = perfect keep / drop of each candidate node with the current edge head (false nodes dropped if
they are left with <= 1 kept edge, otherwise contracted), official cleaning and score. Full oracle = perfect node and
edge decisions among the traced candidate edges (a G2 edge counts if its two matched candidates are joined through false
candidates lying within 2 mm of it, <= 4 hops); precision 1 by construction, so only recall. Check: "actual" at t
reproduces the D1 graph scores exactly on both datasets.

| | IXI t 0.25 | IXI t 0.15 | PARSE t 0.20 | PARSE t 0.10 |
|---|---|---|---|---|
| candidates per volume (precision) | 257 (0.62) | 542 (0.36) | 1,193 (0.50) | 2,627 (0.31) |
| thin ends with a matched candidate | 0.47 | **0.72** | 0.30 | **0.53** |
| thin-end recall, actual graph | 0.29 | 0.29 | 0.21 | 0.26 |
| thin-end recall, node oracle | 0.27 | 0.25 | 0.21 | 0.23 |
| thin-end recall, full oracle | 0.34 | 0.43 | 0.21 | 0.31 |
| Edge F1, actual / node oracle | 0.469 / 0.551 | 0.398 / 0.546 | 0.322 / 0.440 | 0.261 / 0.494 |
| edge recall, actual / node oracle / full oracle | 0.41 / 0.44 / 0.55 | 0.39 / 0.43 / 0.63 | 0.28 / 0.32 / 0.35 | 0.30 / 0.38 / 0.47 |

Separation among the low-threshold candidates (IXI 14,087: 1,822 true thin ends, 9,040 false; PARSE 21,019: 2,722 /
14,431). Classifier = histogram gradient boosting on candidate features (heat; kept degree; best incident edge P;
centreline-map exits and on-fraction on 2.5 / 4 mm spheres; map at the peak), true vs false, folds by volume. Equal
count = keep as many candidates as heat >= t keeps.

| AUC thin end vs false (true vs false); thin ends kept at equal count | IXI | PARSE |
|---|---|---|
| heat | 0.727 (0.854); 1,157 | 0.649 (0.768); 1,537 |
| classifier, context features only | 0.654 (0.829); 926 | 0.607 (0.756); 1,426 |
| classifier, all features | 0.724 (0.860); 1,141 | 0.639 (0.780); 1,432 |
| one map exit at 4 mm (share thin ends / false) | 0.574 (0.44 / 0.29) | 0.677 (0.79 / 0.44) |

Reading (single model, validation):
- **Lowering the candidate threshold does reach the ends** (thin ends with a candidate 0.47 -> 0.72 IXI, 0.30 -> 0.53
  PARSE), so the low band holds them, as D1 said.
- **Deciding the nodes better does not turn them into graph ends.** Even a perfect node decision leaves thin-end recall
  at 0.25 (IXI) / 0.23 (PARSE): the current edge head keeps no edge to most of the recovered ends. Hysteresis or a
  second node head is bounded by this; the binding step after detection is the edge (proposal and classification) of
  short terminal branches.
- **Even perfect node and edge decisions among the traced candidates reach 0.43 / 0.31** against 0.72 / 0.53 detected:
  for many detected ends no traced candidate edge joins them to their matched neighbour (not split further here between
  "neighbour not matched" and "no traced pair").
- **The candidate features carry nothing beyond heat** for ends or for true vs false (classifier AUC = heat AUC within
  0.01; fewer thin ends kept at equal count). Graph and map context separates ends from false peaks a little on PARSE
  (one exit at 4 mm, AUC 0.68), but by the previous point even a perfect node decision would not add ends.
- **The large ceiling is precision, not ends:** perfect removal of false nodes would add +0.08 (IXI) and +0.12 (PARSE)
  Edge F1 at the operating point, +0.17 on PARSE with the 0.10 candidates; no candidate feature tested here finds those
  false nodes better than heat (true vs false AUC 0.86 vs 0.85, 0.78 vs 0.77). This repeats the 11 Nov node-role head
  result.
- Limits: one model per dataset, validation only; oracles use the 2 mm one-to-one matching; the classifier sees
  candidate-level features, not image patches (the November node-role head did and also did not help); it was trained on
  true vs false, not on ends, which the node oracle makes moot for end recall.
- **Decision input:** neither hysteresis nor a second node head on these candidates is worth training for vessel ends.
  What would have to change is the stage-2 proposal and classification of short terminal edges; that stays outside the
  frozen architecture unless the competitor comparison shows that ends are where we lose (the conditional rescorer
  above would then have to cover edges, not only nodes).
