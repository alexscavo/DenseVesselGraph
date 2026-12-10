# Scale normalisation and a context stream (9 Dec 2026)

Status: PROPOSED (design + tests). Decided by the user (9 Dec): the four points below. Nothing trained yet.
Related: thick-vessel findings and pilot in `parse_dvg_20261128.md` ("Thick vessels"); anisotropy review items in
`radius_20261208.md` ("Review fixes ..."); option B (isotropic resampling) decision in project memory.

## The four points (user: "I like the 4 points")

1. **Fine stream at a vessel-normalised isotropic spacing.** Per dataset, s_fine = max(finest native axis,
   r_ref / k), with r_ref a fixed percentile of the dataset's own TRAINING GT radius and k voxels per radius. Never finer
   than the native data. The same computation applies to any new dataset. r_ref and k are fixed before any training
   (input: `radius_distribution_20261209.py`, below).
2. **Context stream at s_coarse = 4 x s_fine,** same 64^3 voxels, same centre: four times the extent (a window of the
   same number of vessel widths in every dataset).
3. **Scale augmentation** (about +-20-30%) so leftover scale differences between datasets are tolerated.
4. **Evaluation tolerances in units of r_ref** (mm values still reported next to them for the clinical datasets).

## How the two streams work together (v1, proposed)

- **Inputs.** Fine crop: 64^3 at s_fine (as today). Context crop: 64^3 at 4 x s_fine, centred on the fine crop's centre,
  taken from the same volume downsampled by 4 with block averaging (anti-aliased), padded with the background value
  outside the volume. The fine window is exactly the central 16^3 of the context grid.
- **Context network.** A lighter BasicUNet (half the widths of `unet_wide`) on the context crop, output C feature
  channels at context resolution, plus an auxiliary centreline head (BCE on the centreline rasterised at that grid,
  weight 0.5) so the stream is forced to learn vessels at that scale (deep supervision).
- **Fusion: late, DeepMedic-style.** Crop the central 16^3 of the context features, upsample x4 (trilinear) to 64^3,
  concatenate with the fine U-Net's last decoder features (56 channels), then the existing final convolution produces
  the same outputs as today (node heat, offsets, centreline, F feature channels). Every head and the whole stage 2
  (traced candidates, corridor features, edge / geometry / radius heads) are unchanged; they simply read features that
  now carry context. v2 (only if v1 helps): also inject context at the fine bottleneck (the central 4^3 of the
  context stream's 16^3 level aligns exactly with the fine 4^3 bottleneck).
- **Augmentation.** Quarter turns and flips about the shared centre apply identically to both crops (both are centred).
- **Volume inference (fuse-and-decode).** The context network runs per `64^3` coarse crop alongside each fine window
  (implemented in `scripts/context_stream_20261210.py`), avoiding `InstanceNorm3d` distribution shifts between `64^3`
  training crops and whole-volume passes and avoiding `div-16` shape-divisibility mismatches. Averaging, peaks, tracing,
  and scoring are unchanged. Extra cost: ~+25% U-Net FLOPs per window (half-width 3D U-Net).
- **Training data.** Fine patches as today (after resampling, point 1); context crops cached per patch from the
  downsampled source volume (no GT needed except the auxiliary centreline, rasterised from the full GT graph).
- **Scale augmentation (point 3), proposed implementation:** generate the fine cache at s_fine x {0.71, 1, 1.41}
  (`1/sqrt(2), 1, sqrt(2)`, widened from `{0.8, 1, 1.25}` after the T0 rerun showed a 1.413x native-clamp gap between
  IXI/TopBrain CTA [1.41-1.55 vox/r_ref] and PARSE/TopBrain MRA [2.00 vox/r_ref]) with the existing generator (graph
  crops stay exact, boundary rules unchanged) and sample the three scales uniformly. On-the-fly zoom of cached patches
  would require re-clipping the GT graph at the patch faces, which the cache generator already does correctly.

## Tests: does this make sense? (PROPOSED, each with a matched control and a rule fixed before running)

| Test | Question | Training? | Readout (held-out TRAINING volumes unless stated) |
|---|---|---|---|
| T0 radius distributions | what spacing would the rule give per dataset; do the clinical datasets end up ~0.5 mm anyway? | no | `experiments/scale_norm_20261209/radius_distribution*.json` (RUNNING) |
| T4 cross-dataset scale | does matching the vessel scale help a model trained on another dataset? frozen PARSE model decoded on IXI training volumes at native spacing vs resampled to the rule spacing | no | node / edge F1, centreline recall vs the IXI GT; paired over volumes |
| T1 resampling only (point 1) | does isotropic rule-spacing training change performance? | yes: IXI, single stream, native vs resampled (same recipe and seed) | edge F1 margin -0.01 (the user's "hope it doesn't change"), node F1, centreline recall |
| T2 context stream (point 2) | does the context stream recover thick vessels without hurting the rest? | yes: PARSE, single vs two-stream (same data, recipe, seed) | primary: GT-node recall and map on >= 5 mm vessels (thick-pilot gate volumes); safety edge F1 margin -0.01 |
| T3 scale augmentation (point 3) | does it buy robustness to scale shifts at no nominal cost? | yes: PARSE, 1 vs 3 scales | nominal edge F1 margin -0.01; edge F1 on the same volumes resampled x0.8 / x1.25 (robustness) |
| T5 tolerances (point 4) | do conclusions change when tolerances are in r_ref units? | no | re-score existing comparisons; report rank changes |

Order: T0 -> T4 (cheap, no training) -> T1 and T2 in parallel -> T3. T2 is the expensive architecture change and should
only follow if T0 / T4 support the normalisation idea; T1 is needed anyway for the anisotropic datasets (option B).
## T0 result (DONE 9 Dec, job 1556674, `experiments/scale_norm_20261209/radius_distribution_20261209.json`)

The rule (k = 2 voxels per radius) gives s_fine = the finest native axis for every dataset measured: PARSE 0.5,
IXI 0.469, TopBrain CTA 0.484, BRAVA 0.619 (native SWC radii; its `seg` is a brain hull), SyntheticMRI 1.0 mm. The
mask EDT has a one-voxel floor: IXI / TopBrain CTA p10-p25 = one voxel. Several subjects could not be read (purged
sources); IXI and TopBrain were restored afterwards.

## T4, corrected design (PRE-REGISTERED 9 Dec; user: "Yes do it run t4")

The first design (frozen PARSE model on IXI) confounds modality (CT vs MRA) with scale; replaced by: the frozen IXI
model (r1111, fuse-and-decode at 0.30 / 0.80) on the 15 TopBrain MRA TRAINING volumes (restored from
`$STORE/datasets-derived-20261105/TopBrain_tight_20261105.tar.zst`), same normalisation as IXI (legacy MAD clip), at
three voxel sizes: native (0.30 x 0.30 x 0.6), IXI's own spacing (0.469 x 0.469 x 0.8) and 0.469 isotropic
(`scripts/t4_resample_20261209.py`; graphs unchanged, world coordinates). Readout `scripts/t4_score_20261209.py`:
pooled node / edge F1 and centreline P / R per arm, paired differences over volumes. Expected if the scale premise
holds: ixi_spacing > native on edge F1 and centreline recall. Descriptive; it informs whether T1-T3 are worth their
cost, nothing is selected from it.

**T4 result (DONE 9 Dec, jobs 1575440-1575447, `experiments/scale_norm_20261209/t4_20261209.json`).** Frozen IXI model on 15
TopBrain MRA training volumes: edge F1 native 0.046 / IXI spacing 0.055 / iso 0.469 0.044; centreline recall 0.036 /
0.070 / 0.037 (IXI validation: edge F1 0.469). IXI spacing - native: centreline recall +0.033 [+0.005, +0.067] (14/15),
edge F1 +0.009 n.s.; iso - native ~0; IXI spacing - iso: node F1 +0.028 [+0.015, +0.041], centreline recall +0.033
[+0.012, +0.058]. Reading: the model hardly transfers at any spacing (a domain gap -- scanner / contrast, skull
stripping or label convention, not separated here -- dominates); matching the exact training spacing helps a little and
consistently; isotropic alone does not help an anisotropically trained model. Weak support for the scale premise;
consistent with training and testing in the same frame (option B), which T1 measures directly.

## External review (9 Dec), checked

- T4 confounders CONFIRMED: (1) normalisation: TopBrain MRA is skull-stripped (58-83% zeros), the legacy MAD rule
  collapses and the P99.5 fallback was used on every volume (log), while IXI decoding never used it (0 fallback lines in
  1413126); (2) orientation: `resample_to_output` turned the native LPS volumes into RAS (x / y mirrored) on a larger box,
  so native vs the resampled arms was confounded. The ixi_spacing vs iso comparison stays clean (both RAS, same rule).
  Fixed in T4 v2: axis-preserving resampling (same box, checked: LPS kept, box within 0.15 mm) and an opt-in
  `legacy_mad_clip_v1_nonzero` normalisation (legacy rule, statistics over voxels > 0) for every arm.
- Not confirmed: "0.264 mm IXI scans": our 149 IXI volumes are 0.469 (101), 0.46 (44), 0.488 (4) mm in-plane.
- r_ref percentile: the EDT has a one-voxel floor, so p25 tracks the voxel size more than anatomy; p50 is proposed for
  r_ref (both are reported; to be fixed before T1-T3).
- T2 implication ACCEPTED: thicksig showed that the fixed 1.5-voxel node target inside a wide lumen drives much of the
  thick-vessel failure, so T2 (context stream) must be tested with the radius-scaled target in both arms (or as a 2 x 2:
  context x sigma); with sigma fixed it would confound the two.
- T0 is re-run on the restored IXI and TopBrain (CTA + MRA) sources.

**T4 v2 result (DONE 9 Dec, jobs 1583510-1583518, `experiments/scale_norm_20261209/t4v2_20261209.json`).** Frozen IXI model,
15 TopBrain MRA training volumes, all arms with nonzero-voxel normalisation and axis-preserving resampling (+ v1 native
with the P99.5 fallback as reference). Edge F1 / node F1 / centreline recall: native-v1 (P99.5) 0.046 / 0.065 / 0.036;
native 0.120 / 0.192 / 0.125; IXI spacing 0.246 / 0.342 / 0.361; iso 0.469 mm 0.149 / 0.232 / 0.187. Paired:
normalisation alone (native - native-v1) edge F1 +0.074 [+0.008, +0.126]; IXI spacing - native edge F1 +0.126 [+0.094,
+0.167] (15/15), centreline recall +0.236 [+0.204, +0.275] (15/15); iso - native +0.029 [+0.001, +0.059]; IXI spacing -
iso +0.097 [+0.058, +0.141] (14/15). Reading: once the two confounders are removed, matching the training voxel size
roughly doubles edge F1 and triples centreline recall on a dataset the model never saw; isotropic resampling helps far
less for a model trained on anisotropic data (it expects its own z spacing). Supports the scale premise; still about
half of IXI's own 0.469, so a domain gap remains.

**T0 rerun on restored sources (DONE 9 Dec, job 1583507, `experiments/scale_norm_20261209/radius_distribution_restored_20261209.json`).**
Direct EDT radius p25 / p50 (mm) and the rule's s_fine (k = 2) at r_ref = p50: PARSE 0.50 / 1.00 -> 0.5; IXI (16/16)
0.47 / 0.66 -> 0.469; TopBrain CTA (15/15) 0.53 / 0.75 -> 0.484; **TopBrain MRA (15/15, first measurement) 0.50 / 0.66 ->
0.332 mm** (native 0.297 x 0.297 x 0.6; the only dataset where the rule coarsens; 64^3 window 21 mm, context 85 mm);
SyntheticMRI 1.41 / 1.73 -> 1.0. BRAVA still 3/16 subjects (its prepared sources are purged; rebuild from the
Brava / BraVa originals pending) -> 0.619 from native SWC radii. Every other dataset stays at its finest native axis.

## Protocol & pipeline hardening (DONE 10 Dec 2026)

- **Locked rule `(r_ref = direct p50, k = 2)`:** IXI (16/16) and TopBrain MRA (15/15) yield identical physical `direct
  p50` (0.663 vs 0.664 mm) across a 1.58x voxel-size difference, confirming `direct p50` tracks anatomy rather than the
  1-voxel EDT floor. Keeping `k = 2` preserves thin-vessel resolution on PARSE (0.500 mm) and TopBrain MRA (0.332 mm);
  the residual 1.413x native-clamp spread between IXI (1.41 vox/r_ref) and PARSE/TopBrain MRA (2.00 vox/r_ref) is
  covered by widening T3 to `{0.71, 1.0, 1.41}`.
- **T5 tolerance / simplification rule:** When evaluating at `tau = 2 * r_ref`, simplify GT and predicted graphs at the
  matching `tau` and floor `tau >= 3 * s_fine` so `< 2.0 mm` tolerances (1.16-1.33 mm on BRAVA / IXI / TopBrain MRA) are
  never scored against `2.0 mm`-simplified graphs.
- **Code fixes (verified by `scripts/checks/check_scale_norm_fixes_20261210.py`):**
  1. Shared float32 `normalize_vessel_image_nonzero` (`--nonzero-mad`) added to `scripts/generate_synthetic_mri_dataset.py`
     and reused by `scripts/predict_volume_grid_20261112.py` (fixes skull-stripped zero collapse and float `[0, 1]` int32
     truncation identically in training patches and whole-volume decoding).
  2. `scripts/t4_resample_20261209.py` records `native_voxel_radius_scale_mm` (or `radius in mm`) in `OUT_ROOT/provenance.json`
     and asserts preserved axis orientation; `scripts/vessel_graph_tool.py` reads it before resolving symlinks so
     `--radius-unit voxel` never rescales native-voxel VVG radii by the resampled voxel size.
  3. `scripts/fuse_decode_export_20261207.py` carries `--save-radius` predictions into `densevesselgraph/2` (`edge.extra.radius_mm`
     + `node.radius`), and `vessel_graph_tool.VesselGraph.curve_radii` interpolates B-spline edge radii for VTP/SWC/tube export.
  4. `scripts/dense_graph_traced_20261030.py` moves the `guide_radius_mm` assertion to dataset startup (safe for mixed batches)
     and records opt-in `--r-ref-mm` in `final.json` for zero-shot deployment resampling.

## T2 + thick-vessel follow-up: 2 x 2 pilot (PRE-REGISTERED 10 Dec 2026, before any training)

User (10 Dec): "run the thick vessel follow up. Implement T2 ... Yes build and run that experiment as you proposed".
Shorthand: **T2** = the context stream of this doc (v1 above); **sig** = the radius-scaled node-heat target
(`--sigma-radius-scale 0.5`: per node sigma = max(1.5 voxels, 0.5 x GT radius / voxel), peak voxel unchanged; the thick
pilot of 7 Dec, `parse_dvg_20261128.md` "Thick vessels"); **gate volumes** = the 15 held-out PARSE training patients of
`experiments/thick_pilot_20261207/select.json` (every 5th training patient, in no arm's training data).

**Question.** Does the context stream recover thick vessels (radius >= 5 mm) at full training budget, does the radius-scaled
target do so when trained from scratch (the 7 Dec pilot was a fine-tune), do the two add up, and does either cost edge F1?
A 2 x 2 because the review of 9 Dec showed sigma alone explains much of the thick-vessel failure: T2 tested with sigma
fixed would confound the two.

**Arms** (status PROPOSED until the smoke passes). All four from scratch with the frozen PARSE recipe, same seed 364505,
same data; stage 1 as `spline6_unet_wide_long_r1128` (unet_wide, 60k updates, batch 8, lr 1e-3, warm-up GT 2,000, sigma
1.5, NMS 3), stage 2 as `traced_unet_wide_long_r1128` (7.5k updates, lr 3e-4, warm-up GT 0, then the adopted patch
decoding) with the joint radius head (`--radius-controls 6 --radius-weight 1.0`, adopted 10 Dec) in every arm.

| Arm | Context stream | Node target | Runs (`PARSE-t2pilot/`) |
|---|---|---|---|
| ctl | no | fixed sigma 1.5 | `spline6_unet_wide_t2_ctl_r1210`, `traced_unet_wide_t2_ctl_r1210` |
| sig | no | `--sigma-radius-scale 0.5`, both stages | `..._t2_sig_r1210` |
| ctx | `--context-stream` | fixed | `..._t2_ctx_r1210` |
| ctxsig | `--context-stream` | `--sigma-radius-scale 0.5`, both stages | `..._t2_ctxsig_r1210` |

**Data.** Plan entry `PARSE-t2pilot`, new cache `PARSE2022_dvg_20261123/t2pilot_cache_20261210`
(`scripts/context_stream_20261210.py`; no existing cache modified): the 3,226 PARSE-simp2 training patches of the 57
non-gate patients (= `PARSE-thickpilot-ctl`), monitor_train 205 (non-gate), the 1,024 PARSE-simp2 validation patches.
Every spline npz carries `guide_radius_mm` (radius-head labels, = `radius_cache_20261208`) and `node_radius_mm` (as the
thick pilot cache; checked equal to it); `context/<id>.npz` holds the context crop and its target. Arms without context or
sigma do not read those keys.

**Context stream v1 as implemented** (`--context-stream`, opt-in; defaults unchanged, checked below):
- Input: the cached 64^3 context crop = the 256^3 fine-voxel block centred on the fine window, padded with the normalised
  background 0 (-1000 HU), block-averaged 4^3 (PARSE: 2 mm voxels, 128 mm field), stored float16; the fine window is its
  central 16^3. Patch starts are not multiples of 4, so the block phase follows each window; the decoder computes every
  window's crop with the same function (identical values). It enters the model as input channel 1; quarter turns and flips
  apply to both channels (shared centre); no image noise on the context crop.
- Network: a BasicUNet with half the `unet_wide` widths (28, 28, 52, 104, 212, 28) on the context crop; the central 18^3 of
  its last decoder features (the fine window plus one context voxel each side) upsampled x4 trilinear and cropped to the
  fine 64^3 (exact interpolation up to the window faces), concatenated with the fine U-Net's last decoder features (56
  channels), widened final 1x1 conv (84 -> 37 channels): same outputs as before; heads and the whole stage 2 unchanged.
- Auxiliary loss: BCE (pos_weight 5, as the fine centreline) of the context U-Net's own 1-channel output against the raw
  GT centreline rasterised on the context grid (a context voxel is positive when a GT sample falls in its 4^3 cell; no
  dilation), weight 0.5, both stages.
- Fuse-and-decode: each window gets its context crop (same rule); averaging, peaks, tracing, scoring unchanged.

**Readout** (`scripts/t2pilot_gate_20261210.py`; written before training):
1. Operating point per arm on the 8 PARSE VALIDATION volumes only (selection rule since 10 Dec): fuse-and-decode at node
   0.10-0.30 x edge 0.50-0.90 (grid of `stitch_select_20261202.py`), traced-only, 2 mm cleaning, highest pooled edge F1,
   ties by node F1. Test volumes never used.
2. Each arm at its own point on the 15 gate volumes. PRIMARY: recall of GT nodes on vessels of radius >= 5 mm (decoded
   node within max(2 mm, r)). Secondary (descriptive): the same for >= 8 mm; decoded nodes inside >= 5 mm vessels per
   100 mm; drawn length (scored graph within max(1.5 mm, r)) and centreline-map coverage (averaged map >= 0.5) on >= 5 mm
   and >= 8 mm vessels; node F1, centreline recall, edge precision / recall; radius MAE of the joint head (kept edges vs
   GT samples within max(1.5 mm, r), pooled, by radius bin) and, on the validation patches, `radius_head_20261208.py
   --joint` (the 0.225 mm reference of `radius_20261208.md`). SAFETY: pooled edge F1.
3. Contrasts paired over the 15 gate volumes (bootstrap 2000, seed 261210): sig - ctl, ctx - ctl, ctxsig - sig, ctxsig -
   ctl, interaction (ctxsig - ctx) - (sig - ctl). **Pass rule per contrast** (fixed now): primary CI lower bound > 0 AND edge
   F1 CI lower bound > -0.01. Output `experiments/t2pilot_20261210/gate_t2pilot.json`.
- Reading fixed in advance: ctx - ctl PASS and ctxsig - sig PASS = context helps on top of either target (T2 supported);
  ctx - ctl PASS but ctxsig - sig FAIL = context only substitutes for the wider target; sig - ctl PASS = the 7 Dec pilot's
  effect holds from scratch at the full budget. A failed safety margin is reported as a failure even when the primary
  passes (as the 7 Dec pilot).
- Limits known in advance: one seed per arm; 15 gate volumes (the 7 Dec pilot read them already, nothing was selected on
  them); thresholds chosen on 8 volumes; the context stream adds parameters (count in the check report), so ctx vs ctl is
  not capacity-matched.

**Process.** CPU checks first (`scripts/checks/check_context_stream_20261210.py`, `cluster/jean_zay/check_context_stream_cpu.slurm`):
old vs new code bit-identical on the default path (model init, forward, flip-averaged decoding, a trained model's patch
predictions, loader items with and without the new cache keys); BasicUNet forward reproduced; context-to-fine alignment;
loader: block average of the fine channel = centre of the context channel after quarter turns / flips, GT nodes on the
coarse GT line as often as unaugmented; decoder window input = loader input. Then a GPU smoke of ctxsig (200 updates per
stage, one validation volume decoded with `--check`), then the four arms in parallel (one GPU each,
`cluster/jean_zay/t2pilot_20261210.sh`), walltimes 1.3 x the smoke-scaled estimate (stage 1 of r1128: 3 h 27 min).
