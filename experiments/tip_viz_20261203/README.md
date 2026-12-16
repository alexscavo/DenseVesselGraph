# Vessel-end figures: fuzzy tip (H1) or drowned-out / cropped tip (H2)? (3 Dec 2026)

Status: DONE (validation volumes only, diagnostic, uses GT; single model per dataset, single seed).

Question: fuse-and-decode (the adopted stitcher: window outputs Gaussian-averaged into volume maps, nodes = NMS-5
peaks of the 8-flip-averaged heat, edges traced on the centreline map) misses most real vessel ends (terminal
recall 0.20 PARSE / 0.32 IXI vs junction recall 0.68 / 0.81). Two explanations:

- **H1, fuzzy tip / localisation.** Near a real end the contrast and the centreline map fade gradually, so a heat
  peak cannot sit at the end; heat is broad and peaks inward. Predicts: image and centreline probability decline over
  the last few mm before the GT tip; heat peaks 2-5 mm inward; the missed end's error is along the vessel, not
  lateral; tip recall barely depends on the tip's distance to the window face.
- **H2, drowned out / cropped.** Real tips are rare in training next to crisp window exits and junctions, and the
  64^3 window crops their context, so tip heat is weak even where the vessel is clearly visible to its end.
  Predicts: image and probability stay high up to the GT tip while heat there is far below junction heat; tip
  recall rises strongly with the tip's distance from the window face.

H2 has two parts that the figures separate: **H2a "weak tip heat although the vessel is visible"** (F2, F3) and
**H2b "cropping"** (F4, F4b).

## Bottom line (validation, single model per dataset; read the caveats)

| | PARSE (8 volumes) | IXI (26 volumes) |
|---|---|---|
| GT tips used (volume-border ends excluded) | 5,179 (0 excluded) | 2,539 (362 excluded) |
| a found / b drawn, end short / c undrawn but covered / other | 1,012 / 1,261 / 655 / 2,251 | 704 / 201 / 939 / 695 |
| fused centreline probability at the tip, median (share >= 0.5) | 0.61 (59%) | 0.97 (90%) |
| fused heat within 1 mm: junctions vs tips with probability >= 0.5 at the tip, medians | 0.27 vs 0.20 | 0.55 vs 0.26 |
| junction minus tip median heat (all tips), mean over volumes [95% volume bootstrap], volumes junction higher | +0.112 [+0.102, +0.121], 8/8 | +0.295 [+0.275, +0.315], 26/26 |
| heat peak along the branch (window -8 ... +2 mm), median [IQR]: a / c | -1.5 [-2.3, -0.5] / -3.5 [-5.0, -2.0] mm | -0.8 [-1.5, -0.3] / -1.5 [-4.3, -0.3] mm |
| tip recall at patch level, nodes 4-8 / 8-12 / 16-24 voxels from the face | 0.011 / 0.010 / 0.011 | 0.27 / 0.23 / 0.29 |
| same tip, most central minus most peripheral window: heat, median [95% bootstrap] | +0.003 [+0.000, +0.005] (3,963 tips) | -0.000 [-0.003, +0.003] (1,612 tips) |

- **H2b (cropping): not supported on either dataset.** Tip recall does not rise with distance from the window face.
  Beyond 4 voxels it is flat, and it is highest within 2 voxels of the face. For the same tip, the window that holds it
  centrally gives the same heat as the window that holds it near a face (F4, F4b). These are the clearest results.
- **H2a (weak tip heat although the vessel is visible): supported on IXI, partly on PARSE.** At 90% of IXI tips the
  centreline map is >= 0.5 at the tip (median 0.97), and the image is still at 0.78 of the vessel level for group c. Yet
  tip heat is about half of junction heat and mostly below the 0.30 node threshold. In single windows, tips get
  less heat than junctions and much less than window exits (F3). On PARSE the gap is smaller (+0.11) because PARSE
  heat is low everywhere (junction median 0.27); 41% of PARSE tips also have centreline probability < 0.5 at the tip.
- **H1 (fading end, heat peaks inward): supported on PARSE, weak on IXI.** PARSE: on missed branches the centreline
  probability falls over the last ~3 mm (0.85-0.89 at -3 mm to 0.61 at the tip, groups b and c). Heat peaks 3.5-4 mm inside
  the tip (group c median -3.5 mm, not selected on heat) and is lower at the tip itself. IXI: group c's heat rises
  almost to the tip (median peak -1.5 mm, 34% within 1 mm); it is weak there, not misplaced. The image fades towards
  the tip in all groups, including found tips (PARSE image at the tip: a 0.69, b 0.63, c 0.65 of the vessel level).
  So image fade alone does not separate found from missed tips; the centreline map does (PARSE at the tip: a 0.88, b
  and c 0.61).
- In short: no evidence for cropping. IXI's misses look like "visible end, weak but roughly well-placed heat"
  (H2a without cropping). PARSE's look like a mix of fading ends, with heat peaking ~3.5 mm inside (H1), and
  generally weak heat. What makes tip heat weak (training frequency, appearance of thin ends, or the target) is not
  tested here. The 3 Dec PARSE window-exit pilot (exits removed from the targets) did not raise tip recall, which
  argues against "drowned out by exits" in that form.

## Data and definitions

- Models / thresholds (chosen on training volumes earlier): PARSE `traced_unet_wide_long_r1128`, node 0.20 / edge
  0.70 (patch decoding 0.30); IXI `traced_unet_wide_long_r1111`, node 0.30 / edge 0.80 (patch decoding 0.35).
  Validation volumes: PARSE 8, IXI 26. No test data used.
- Maps: the fuse step of fuse-and-decode rerun unchanged (`scripts/tip_maps_20261203.py`, which calls
  `direction1_volume_decode_20261202.fuse`); check: the re-fused centreline map equals the stored
  `<patient>-centreline.npz` byte for byte on every volume. Saved on SCRATCH:
  `$SCRATCH/experiments/gnbm/stitching_20261112/tip_maps_20261203/{PARSE,IXI}/<patient>-{maps,windows}.npz`
  (heat, probability, model-input image as uint8; single-window records).
- GT = the 2 mm simplified volume GT the scorer uses. **Tip** = GT node of degree 1; **junction** = degree >= 3.
  Tips and junctions < 3 voxels from a volume face are **volume-border** nodes (a vessel leaving the scan, not an end)
  and are excluded from every figure.
- Tip outcome groups (fuse-and-decode at the chosen thresholds):
  - **a found**: matched one-to-one within 2 mm by a predicted node (the scorer's matching).
  - **b drawn, end short**: not found, and an unmatched predicted degree-1 node lies within 1.5 mm of the tip's GT
    edge (the "short end" of `d1_terminal_headroom_20261203`) and more than 2 mm from the tip.
  - **c undrawn, covered by the map**: not found, not b, < 20% of the GT edge's 0.5 mm samples within 1.5 mm of a
    predicted curve, and fused centreline probability >= 0.5 (max over 3^3 voxels) at >= 80% of them.
  - **o other** (not plotted): every other tip.
- Image = the model input (the dataset's own normalisation: PARSE HU window -1000..700 -> 0..1; IXI legacy
  median + 4 MAD clip -> 0..1), divided by the volume's vessel level (median over all GT centreline samples of the max
  over 3^3 voxels). In IXI the normalisation clips the vessels, so the vessel level is 1.0: IXI image values are the
  model input itself, and values near 1 mean "as bright as the clip".
- Patch level, two sources:
  - **validation patches** (F4 top): the run's 1,024 validation patch caches with the adopted patch decoding at
    the run's own node threshold; GT classes from the cache (exit = cache 'boundary' flag, tip = degree 1 and not an
    exit, junction = degree >= 3); matched one-to-one within 2 mm.
  - **fusion windows** (F3 bottom, F4 bottom, F4b): every 64^3 window of the overlap grid that the fusion averages,
    read before averaging (flip-averaged window heat). A GT node inside a window is a query point; a window exit is
    where a GT edge crosses the window boundary. "Detected" = any NMS-5 peak of the window heat >= the patch threshold
    within 2 mm (not one-to-one). The validation rows store only predicted peaks and scores, not heat maps, so all
    patch-level heat values come from these windows.

## Figures: what each shows and how to read it

All curves and points: GT tips and junctions < 3 voxels from a volume face excluded. Colours: blue / orange / aqua =
group a / b / c in F1, F2, F5; junctions / real tips / window exits in F3, F4, F4b (each figure has its own legend).
Static PNGs: the values behind every mark are in the npz files and `numbers.json`.

### F1 `F1_gallery_PARSE.png`, `F1_gallery_IXI.png`: vessel-end gallery
12 tips per group (a / b / c) per dataset, drawn with `numpy.random.default_rng(20261203)` from all non-border tips of
the group (no selection by eye). Each tip shows three panels with the same colour scale across the gallery: image (model
input / volume vessel level, 0-1), fused node heat (0-0.5; white = 0.5 or more), fused centreline probability (0-1).
Each panel is a maximum over a +-3 mm slab along the voxel axis least aligned with the end tangent, 24 mm field, GT tip
at the centre. Black bands are outside the scan. Blue = GT curves in the slab and the GT tip (open ring); orange =
predicted curves and the predicted end (a: matched node; b: the short end; c: the nearest predicted node, drawn only
if inside the field). "short x mm" (group b) is the logged short-end shortfall: arc from the most tip-ward GT point within
1.5 mm of the predicted end to the tip, so a few read < 2 mm although the end is > 2 mm from the tip.
- H1 reading: the vessel thins and greys out towards the ring, the probability band narrows or stops before the ring,
  and a heat blob sits inside the vessel a few mm before the ring.
- H2 reading: the vessel stays bright and the probability band reaches the ring, yet the heat panel is dark at the ring.
- Seen here: IXI group c mostly looks like H2a (bright vessel and full probability band to the ring, no heat blob). A
  few IXI c tips sit on a vessel that visibly continues past the ring, so the annotation ends early there. PARSE b and c
  show both patterns.

### F2 `F2_profiles.png`: along-branch profiles (the key figure)
Per GT tip, the fused heat, the fused centreline probability and the image (/ vessel level) sampled along its GT branch
at 0.25 mm steps. The x-axis is the arc distance to the tip, -15 mm to 0, then 0 to +5 mm straight beyond the tip along
the end tangent. Each value is the max over the 3^3 voxels around the sample; samples within 3 mm of the branch's other
end are left out. Line = median, band = interquartile range, per group; n per group in the legend (PARSE a 1,012 / b
1,261 / c 655; IXI a 704 / b 201 / c 939; fewer tips contribute far from the tip, see `numbers.json` F2). Horizontal
references: the node threshold (heat), the tracing threshold 0.5 (probability), the volume's typical vessel (image).
Bottom row: where group b's predicted end lies (-shortfall; PARSE quartiles -4.9 / -2.9 / -1.5 mm, IXI -14.0 / -4.6 /
-1.9 mm; left bar = 15 mm or more). The heat rows have their own y-scale per dataset.
- H1 expects image and probability to slope down over the last few mm before 0, and heat to peak 2-5 mm left of 0.
- H2a expects image and probability to stay flat and high up to 0, with heat at 0 well below the threshold.
- Result. PARSE b / c: probability 0.89 / 0.85 at -3 mm, 0.61 at the tip; heat peaks around -3 to -4 mm (0.22 / 0.18) and is
  lower at the tip (0.17 / 0.15); found tips (a) peak at -1 to 0 mm (0.23). IXI c: probability 0.98 at -3 mm and 0.94 at
  the tip; heat rises to 0.22 at the tip (threshold 0.30); found tips peak at the tip (0.38). Image falls by 12-28%
  over the last 10 mm in every group, found tips included (PARSE a / b / c: -20 / -28 / -22%; IXI -14 / -20 / -12%). Group b's inward heat bump is partly by construction: group b
  is defined by a predicted end (a heat peak >= threshold) inside the branch.

### F3 `F3_heat_by_class.png`: heat strength by node class
Cumulative distributions (a curve further right = stronger heat). Top: whole volume, max fused heat within 1 mm of
each GT junction and tip; tips split by fused centreline probability at the tip (>= 0.5 orange: the vessel is seen to
its end; < 0.5 gray). Bottom: single fusion windows (the 64^3 passes before averaging), max flip-averaged window heat
within 1 mm, for junctions and tips >= 8 voxels from every face of that window, and for window exits.
- Whole volume, medians, junctions / tips seen to the end / tips faded: PARSE 0.27 / 0.20 / 0.09 (n 4,640 / 3,068 /
  2,111); IXI 0.55 / 0.26 / 0.09 (n 3,184 / 2,291 / 248). At or above the node threshold: PARSE 72% / 48% / 1%; IXI
  85% / 37% / 1%.
- Single windows, medians, junctions / tips / exits: PARSE 0.27 / 0.16 / 0.41 (>= patch threshold 0.30: 40% / 0.8% /
  67%); IXI 0.55 / 0.24 / 0.68 (>= 0.35: 81% / 21% / 87%).
- H2a reading: the orange curve sits well left of the blue one although those tips are seen to their end. True on
  both datasets, much more on IXI. Window exits get the strongest heat of all three classes in single windows.
- Also measured (`numbers.json` extra): tips with fused heat >= the node threshold within 1 mm are found in only
  55% (PARSE) / 69% (IXI) of cases. A heat value above threshold at the tip is not enough when the local maximum lies
  elsewhere: the NMS peak is further inside (PARSE).

### F4 `F4_recall_vs_face_distance.png`: cropping test
Recall vs the GT node's distance to the nearest face of the patch / window, in voxel bins, with Wilson 95% intervals;
counts of tips and junctions under each bin. Top: the run's validation patches (one-to-one matching within 2 mm, patch
decoding at the run's own threshold; nodes < 3 voxels from a volume face excluded via the patch origins). Bottom: the
fusion's overlap-grid windows ("detected" = any NMS-5 window peak >= the patch threshold within 2 mm). Exits lie on
the face by definition, so they appear only in the first bin.
- H2b expects the orange tip curve to rise from left to right (more context = more tips found).
- Result: it falls, then stays flat. PARSE patches 0.28 (0-1 voxels, n 106), 0.16 (1-2), 0.07 (2-4), then 0.007-0.024
  from 4 voxels on (n 42-616 per bin). IXI patches 0.56 (0-1, n 369), 0.44 (1-2), then 0.20-0.29 from 2 voxels on.
  Windows show the same pattern. Near-face tips are likely found because they look like exits to the model (a
  vessel reaching the face), and in the window version an exit peak within 2 mm also counts. The informative part is
  the flat region beyond 4 voxels. Junction recall at patch level rises with distance on both datasets (PARSE 0.31 at 2-4
  voxels -> 0.39-0.58 beyond, IXI 0.61 -> 0.77-0.79), so a context effect exists for junctions but not for tips. (Window
  detection of PARSE junctions instead falls from 0.76 near the face to ~0.43, probably because exit peaks within 2 mm
  count there.)

### F4b `F4b_window_heat_vs_face_distance.png`: same tips, different windows
Every (fusion window, GT node) pair: window heat within 1 mm vs the node's distance to that window's face (median and
interquartile range per bin). Text below each panel: for each node seen by windows whose face distances differ by >= 8
voxels, its most central minus its most peripheral window heat (median, 95% bootstrap over volumes). This holds the tip
fixed and varies only the crop, the most direct test of H2b.
- Result: tips +0.003 [+0.000, +0.005] (PARSE, 3,963 tips, median gap 14 voxels) and -0.000 [-0.003, +0.003] (IXI,
  1,612 tips). Moving a tip from near the face to the centre of the window does not change its heat. Junctions: PARSE
  -0.001 [-0.004, +0.003], IXI +0.025 [+0.020, +0.029].

### F5 `F5_error_geometry.png`: error geometry of missed ends
For missed tips, the nearest predicted node (any degree), projected on the tip's GT branch extended 20 mm beyond the
tip. x = signed arc coordinate (< 0 = inside the vessel), y = distance from the branch. The semicircle is the 2 mm
match radius (exact for a straight branch). Top: group b; bottom: group c. Points beyond the axes are drawn on the
edge (share in each panel).
- Group b: PARSE along median -4.0 mm (IQR -6.0 to -2.7), lateral 0.28 mm, 99% inside, the nearest node is the short
  end in 98%; IXI along -4.2 mm, lateral 0.36 mm, 91% inside. The error is along the vessel, inward, but the lateral
  part is small **by construction** (group b requires an end within 1.5 mm of the branch and > 2 mm from the tip; the
  sharp left edge of the cloud near -2 mm is that selection). So F5 shows the size of the inward shortfall more than it
  tests H1 against H2.
- Group c: no node near the end at all; nearest predicted node 11.2 mm (PARSE) / 11.1 mm (IXI) away, lateral median
  5.6 / 7.1 mm. Not a localisation error.

## Files and jobs

- Scripts (new, 3 Dec): `scripts/tip_maps_20261203.py` (GPU maps + single-window records),
  `scripts/tip_viz_extract_20261203.py` (CPU, small arrays), `scripts/tip_viz_plots_20261203.py` (figures,
  `numbers.json`); launchers `cluster/jean_zay/tip_maps_gpu.slurm` (environment block of `direction1_gpu.slurm`),
  `cluster/jean_zay/tip_viz_extract_cpu.sh`.
- Jobs: GPU smoke 1175633 (PARSE 000239, 190 s per volume) and 1175632 (IXI 000001, 10 s); GPU production 1175928
  (PARSE, 7 volumes, 17 min 56 s) and 1175925 (IXI, 25 volumes, 4 min); CPU extraction 1176561 (PARSE, 1 min 13 s) and
  1176182 (IXI, 2 min 20 s). All job logs merged in `logs/jobs_20261203.log`.
- Check: re-fused centreline map == stored `<patient>-centreline.npz` (`prob_u8`), max |difference| 0, on all 8 + 26
  volumes. The PARSE tip / group counts reproduce the logged ones (terminal recall 0.195, 1,261 short ends, short-end
  quartiles 1.5 / 2.9 / 4.9 mm, patch tip / exit / junction recall 0.041 / 0.707 / 0.417).

## Caveats

- Validation volumes only, one trained model per dataset, single seed. Intervals are cluster bootstraps over
  volumes (8 PARSE, 26 IXI) where stated, Wilson intervals over nodes in F4. The nodes of one volume, and the windows
  of one node, are not independent, so the Wilson intervals are too narrow.
- Group c uses a lenient coverage rule (max over 3^3 voxels, probability >= 0.5 at >= 80% of samples). Group b is
  selected for having a predicted end within 1.5 mm of the GT branch, so its lateral error is small by construction
  (F5).
- Profiles take the max over 3^3 voxels around each GT sample (robust to a ~1 voxel offset of the GT centreline);
  this also lifts the image baseline beyond the tip slightly (max of 27 noisy voxels).
- Branches shorter than ~3 mm have no inward samples (masked near their other end); the median curves at -15 mm rest
  on fewer, longer branches (n per position in `numbers.json`, F2 entries).
- "GT tip" is the annotation's end, which need not be where the vessel ends in the image (IXI's GT comes from a
  segmentation-derived graph; PARSE's from an artery mask). A model that follows the visible vessel past the annotated
  end is penalised the same way as one that stops early.
- Arrays behind every figure: `tip_viz_{PARSE,IXI}_20261203.npz`; numbers: `numbers.json`.
