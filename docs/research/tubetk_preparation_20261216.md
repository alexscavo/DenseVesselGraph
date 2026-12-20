# TubeTK as a core dataset: what the preparation does (16 Dec 2026)

Status: **DONE** (restore, evaluation-GT check, build and data checks; results in the last section). D1 = (a) keep
Skwerer and D2 = keep the 14 tall-grid subjects (user, 18 Dec). No model trained on it yet.
User (16 Dec): "we should necessarily use TubeTK as one of the main datasets too, restore it on scratch, and prepare it
in terms of what is needed for the training and evaluation, but tell me exactly what you do".
The journal plan already lists TubeTK as a core 3D target (decision of 16 Nov, `journal_plan_20261104.md` §2).

## Source (DONE)

- Restored 16 Dec from STORE `datasets-originals-20261105/TubeTK_preprocessed.tar.zst` (the colleague's preprocessing
  of the TubeTK "Normal" MRA database, UNC / Bullitt et al.) to
  `$SCRATCH/datasets/TubeTK_restored_20261216/TubeTK/` (16 GB, 10,337 files = the archive inventory; job 2034527).
  The originals are not modified; everything below writes new folders.
- Facts from the dataset README (`TubeTK/README.md`) and tables:
  - 109 subjects. **97 have a Skwerer tree**, 42 a Bullitt tree (41 both), 11 none.
  - **Skwerer trees are a redistribution of the Bullitt expert tracings**: same node positions (within 1e-5 mm),
    child tubes linked to their parents. Bullitt alone is a forest of unlinked tubes (no junctions), so it cannot be
    graph GT. All 97 Skwerer subjects therefore carry expert GT.
  - The subjects the database says not to use (Normal-084, 098, 101; 048 "unless really needed") have no Skwerer tree:
    no exclusion is needed.
  - 6 families (004/024, 041/066, 042/073, 047/067/068, 049/059, 069/074): kept on one side of the split.
  - MRA grids: 95 subjects 448 x 448 x 128 at 0.513 x 0.513 x 0.8 mm (slab from about the circle of Willis upward, no
    cervical carotids); 14 subjects (Normal-096 to 109) 352 x 448 x 176 with cervical carotid / vertebral segments.
  - Radius in mm (the trees store voxels; scaled by the in-plane spacing 0.513 mm, checked against the MRA).
  - Brain mask `desc-brain_mask`: HD-BET mask widened at the skull base (carotid-inclusive). Vessel share inside it:
    median 99.97%; Normal-096 (94.0%) and Normal-099 (94.9%) below 95%.
  - **Skwerer drops some Bullitt tubes, notably the intracranial carotids / siphons on several subjects** (D1).
- Skwerer radius over the 97 trees: p10 / p50 / p90 0.44 / 0.55 / 0.75 mm (per node; length-weighted p50 0.55).

## Steps (each change to the GT is listed; nothing else touches it)

1. **Subjects and split.** The 97 Skwerer subjects. Split 70/15/15, seed 42 (the IXI / BRAVA helper), then families
   moved to one side and the vacated places refilled (`family_safe_split`, as on 5 Nov: 67 / 14 / 16). Test subjects
   are built but never used for any choice.
2. **Image.** The skull-stripped MRA `desc-brain_MRA` (= `desc-preproc_MRA` x `desc-brain_mask`, verified per subject on
   5 Nov). Not the denoised or SCUNet variants. Normalisation `legacy_mad_clip_v1_nonzero` (the locked rule for
   skull-stripped MRA; the 5 Nov build used plain `legacy_mad_clip_v1`).
3. **Resampling** (locked rule `s_fine = max(finest native axis, p50 radius / 2)` = max(0.513, 0.276) = **0.513 mm
   isotropic**): image linear, mask nearest; only the 0.8 mm slice axis changes (upsampling, so the audit's missing
   anti-aliasing when coarsening does not apply). The GT graph is in world mm and is not resampled.
4. **GT graph, per subject.** Two graphs from the same tree (user decision 17 Dec: the evaluation GT is the tree as
   delivered; the cleanup below exists only for the training targets):
   - **Evaluation graph** = the Skwerer tree as delivered, edits ii and iv only (clip; duplicate removal on 008 / 014).
     No contraction, no thinning. Exception, forced: on Normal-008 / 014 the duplicate rule identifies nodes by
     position, which is ambiguous where two samples coincide, so those two subjects are contracted before the duplicate
     removal (without it the removal creates 2 cycles on Normal-008; smoke job 2080869, 17 Dec).
   - **Training graph** = the 5 Nov import, unchanged:
   1. Skwerer tree imported directly as a graph (nodes, parent links, radius in mm). No skeletonization, no
      re-extraction from a mask, no smoothing.
   2. Clipped to the same brain mask as the image: an edge with an endpoint outside the mask is cut; the inside parts
      are kept. (Removes the few extracranial samples; on the tall-grid subjects possibly cervical stretches.)
   3. Zero-length edges (coincident consecutive samples) contracted. Geometry unchanged.
   4. Normal-008 and Normal-014: the exactly duplicated subtree removed (identical positions and edges only).
   5. Sample thinning along each branch with tolerance max(0.1 mm, 0.75 x radius), as BRAVA's SWC import: fewer
      points on the same curve; topology unchanged.
5. **Patches.** 64^3 windows on the overlap grid (stride <= 40, endpoint-distributed), as every dataset. Training: **all
   graph-positive patches** (no cap; user decision 16 Dec). Each patch graph = the subject graph cropped to the window
   (edges cut at the faces, exits marked as boundary nodes).
6. **Training targets per patch** (as every dataset): K8 B-spline targets with loop subdivision (trees: no loops);
   then the **2 mm simplification** (`simplify` at 2.0 mm: branches shorter than 2 mm removed or merged, junctions
   closer than 2 mm merged; the same G2 convention as all datasets and the scorer); radius fields `guide_radius_mm`
   and `node_radius_mm` from the tree's own radii (as BRAVA's SWC radii; not the mask-EDT ridge used for IXI /
   TopBrain, a difference the audit asks to state).
7. **Evaluation GT (whole volume).** The evaluation graph of step 4, simplified at 2 mm, as for every dataset
   (`stitch_select_20261202.gt_of`); radius metric on the raw tree radii. Check (**DONE**, 17 Dec, job 2087323,
   `scripts/checks/check_tubetk_eval_gt_20261217.py`, result `experiments/tubetk_prep_20261217/check_eval_gt_all97.json`):
   the scorer's GT built from the evaluation graph vs from the 5 Nov training graph is **identical on all 97 subjects**,
   raw (46,101 nodes / 45,350 edges in both) and at 2 mm (40,003 nodes / 39,390 edges in both); node positions and curves
   agree within 2e-13 mm. The raw trees hold 4,658 zero-length edges (9 to 108 per subject; 4,531 inside the mask): none
   changes what the scorer sees, so the paper can state the GT is used as delivered (clipped to the brain mask;
   duplicate copy removed on Normal-008 / 014). Note: the 5 Nov thinning keeps every original sample in the edge curves (only
   extra degree-2 nodes, which the scorer dissolves), so it is not expected to move the GT curve.
8. **Plan entry and tools.** New entry `TubeTK-iso0513` (training / validation lists, monitors 256 / 128 patches),
   added to `plan.json`, to the decoder's sources and to the search driver's `ENTRIES`. Old entries untouched.
9. **Checks before any training.** Counts per split; GT inside the brain mask; vessel brightness along the GT vs a
   shifted copy (alignment, flags of 5 Nov: Normal-023, 029, 100); one validation patch through the official viewer
   converter; a 200-update smoke of both stages and a 1-volume decode check.

Code: the 5 Nov script `prepare_tubetk_skwerer_20261105.py` (source path to the restored folder, nonzero-MAD
normalisation) plus the resampling and radius steps used for the 12 Dec datasets; new output folder
`$SCRATCH/datasets/TubeTK_iso0513_20261216/`. CPU jobs only.

## Decisions (user, 18 Dec: D1 (a), D2 keep)

- **D1. Carotid siphons missing from some Skwerer trees** (5 Nov QC: 17 subjects with large Bullitt vessels, r >= 2 mm
  or >= 10% of length, not covered by Skwerer, on the 41 with both trees; the 56 others cannot be checked). The model
  will predict these vessels and be scored as false positives there.
  - (a) Keep Skwerer as it is; report the gap; measure afterwards how much of our false-positive length lies on
    Bullitt-only tubes (41 subjects). No GT edit. **Recommended.**
  - (b) Add the missing Bullitt tubes on the 41 subjects, linking each to the nearest Skwerer branch: a GT edit we
    would have to design and justify; only 41 of 97 subjects can be repaired.
- **D2. The 14 tall-grid subjects** (cervical carotid / vertebral segments, mask containment issues on 096 / 099):
  keep them as they are (**recommended**: real variety; the mask clips both image and GT identically), or drop them.

## Build results (DONE, 18 Dec; job 2128763, 4 h 16; checks 19 Dec)

`scripts/prepare_tubetk_iso0513_20261218.py`, `cluster/jean_zay/tubetk_iso0513_build_cpu.slurm`; output
`$SCRATCH/datasets/TubeTK_iso0513_20261216/` (24 GB); plan entry `TubeTK-iso0513`.

- 97 subjects, 67 / 14 / 16; the 6 families each on one side; no patient in both train and val.
- Patches: 18,941 train + 3,828 val = every graph-positive patch (of 41,217 / 8,470 on the grid); 0 excluded,
  0 crop mismatches; at most 92 GT nodes in a patch. Test: indexed only, no patch files.
- GT samples inside the brain mask >= 99.9% (1st percentile over subjects), inside the rasterized tree 97-99%.
- Radius lookup distance p50 0.015 mm, max 0.125 mm; training guide radius p50 0.554 mm.
- Alignment flags as on 5 Nov: Normal-023, 029, 100 (all train). Their GT brightness (0.72-0.82 of samples bright) is below
  the median (0.889) but far above any 2 mm shifted copy (0.21-0.27), so they are not misaligned; kept.
- Scoring uses `graphs/adaptive` (its scorer view is identical to the as-delivered tree, check above); `eval_tree.npz` per
  subject holds the as-delivered tree with radii for the radius metric.
