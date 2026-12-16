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

### T2 2 x 2 pilot result (DONE 11 Dec 2026)

Jobs: `ctl`/`sig` `1638490-1638495`, `ctx`/`ctxsig` `1685582-1685587`, gate `1685647` (`experiments/t2pilot_20261210/gate_t2pilot.json`).

| Arm | Val thr (n/e) | Val Edge F1 | Thick node R (`>=5`) | Thick node R (`>=8`) | Drawn `>=5` / `>=8` | Map `>=5` / `>=8` | Edge F1 | Node F1 | Cl R | Radius MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctl` | 0.20 / 0.55 | 0.3061 | 0.197 | 0.016 | 0.145 / 0.009 | 0.440 / 0.255 | 0.3564 | 0.5446 | 0.741 | 0.218 |
| `sig` | 0.20 / 0.50 | 0.3218 | 0.650 | 0.274 | 0.383 / 0.063 | 0.409 / 0.195 | 0.3644 | 0.5542 | 0.777 | 0.226 |
| `ctx` | 0.20 / 0.50 | 0.3068 | 0.022 | 0.000 | 0.020 / 0.000 | 0.610 / 0.516 | 0.3549 | 0.5392 | 0.751 | 0.216 |
| `ctxsig` | 0.20 / 0.55 | 0.3132 | 0.683 | 0.500 | 0.360 / 0.073 | 0.549 / 0.391 | 0.3556 | 0.5446 | 0.774 | 0.224 |

Paired bootstrap contrasts over the 15 held-out gate volumes (2,000 resamples, seed `261210`; pass rule: `thick_node_recall` CI lower > 0 AND `edge_f1` CI lower > -0.01):

| Contrast | Gate | `thick_node_recall` (95% CI, vols > 0) | `thick_node_recall_ge8` | `drawn_ge5` | `edge_f1` (safety) | `centreline_recall` |
|---|---|---|---|---|---|---|
| `sig - ctl` | **PASS** | +0.454 [+0.365, +0.525] (15/15) | +0.258 [+0.115, +0.380] (7/15) | +0.238 [+0.167, +0.304] (14/15) | +0.0080 [+0.0013, +0.0152] (12/15) | +0.0360 [+0.0275, +0.0453] (15/15) |
| `ctx - ctl` | **FAIL** | -0.175 [-0.274, -0.092] (1/15) | -0.016 [-0.053, +0.000] (0/15) | -0.125 [-0.185, -0.072] (1/15) | -0.0014 [-0.0102, +0.0064] (8/15) | +0.0094 [-0.0010, +0.0196] (9/15) |
| `ctxsig - sig` | **FAIL** | +0.033 [-0.072, +0.121] (10/15) | +0.226 [+0.000, +0.434] (13/15) | -0.023 [-0.087, +0.056] (6/15) | -0.0088 [-0.0188, +0.0026] (6/15) | -0.0031 [-0.0108, +0.0060] (7/15) |
| `ctxsig - ctl` | **FAIL** | +0.486 [+0.391, +0.578] (15/15) | +0.484 [+0.355, +0.596] (14/15) | +0.215 [+0.147, +0.283] (15/15) | -0.0008 [-0.0108, +0.0107] (6/15) | +0.0329 [+0.0199, +0.0462] (14/15) |
| `interaction` | — | +0.208 [+0.086, +0.359] (11/15) | +0.242 [+0.000, +0.464] (13/15) | +0.103 [+0.022, +0.195] (9/15) | -0.0074 [-0.0147, +0.0015] (4/15) | -0.0125 [-0.0232, -0.0023] (3/15) |

- **Diagnosis of `ctxsig` `>= 8 mm` drawn gap (`drawn_ge8 = 0.073` vs `map_ge8 = 0.391`, `thick_node_recall_ge8 = 0.500`):** On the 15 gate volumes (`1,604.5 mm` of `r >= 8 mm` GT), `ctxsig` actually traces `628.5 mm` (`0.392`, matching `map_ge8`), while `976.0 mm` (`0.608`, `0.656` of undrawn) has no traced candidate; the edge classifier then rejects `512.0 mm` (`0.319` of total, `0.344` of undrawn; median score `0.283`, IQR `[0.170, 0.362]`), leaving only `116.5 mm` (`0.073`) kept. In `sig`, tracing itself is the bottleneck (`149.5 mm` / `0.093` traced; `49.0 mm` / `0.031` rejected; `1,455.0 mm` / `0.907` untraced).
- **Decision (user, 11 Dec 2026):** **ADOPT `--sigma-radius-scale 0.5`** into the base recipe (from-scratch `sig - ctl` passes both primary and safety, improving thick-node recall +0.454, drawn `>=5 mm` +0.238, and overall Edge F1 +0.0080). **CLOSE T2 context stream v1** (not adopted: `ctx - ctl`, `ctxsig - sig`, and `ctxsig - ctl` all fail the gate; context raises coarse centreline maps but hurts or fails to improve drawn thick vessels and risks Edge F1).

### T1 IXI isotropic-resampling result (DONE 12 Dec 2026)

Jobs: `1724545-1724552` (`native_sig` `1724545-1724547`, `iso_sig` `1724548-1724550`, `r1209` decode `1724551`, eval `1724552`; smoke `1723766-1723768`, cache `1722502`, `1723012`; `experiments/t1_ixi_20261211/t1_ixi_eval_20261211.json`, `logs/t1-eval-1724552.out`).
Setup: `native_sig` (`0.469 x 0.469 x 0.8 mm`) vs `iso_sig` (`0.46875^3 mm` isotropic, 149 train+val volumes, `inside_mask_share = 0.9756`, 7,057 patches), both trained from scratch with `--sigma-radius-scale 0.5` + joint radius head (`--radius-controls 6 --radius-weight 1.0`, `unet_wide`, seed `364505`, 60k + 7.5k updates), plus frozen `r1209` (`traced_unet_wide_long_radius_r1209`, native IXI without `--sigma-radius-scale 0.5`). Thresholds selected on 16 train volumes; evaluated on 26 IXI val volumes (GT mean `beta0 = 14.42`, `beta1 = 39.19`; `r = 1.4 mm = 3 x 0.469 mm` where `--sigma-radius-scale 0.5` activates).

| Arm | Train16 thr (n/e) | Train16 Edge F1 | Edge F1 | Node F1 | Cl P / R | Radius MAE (mm) | `r>=1.4` nodeR / drawn | `r<1.4` nodeR / drawn | `beta0` (mean / `|err|`) | `beta1` (mean / `|err|`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_sig` | 0.30 / 0.80 | 0.4814 | 0.4687 | 0.6523 | 0.965 / 0.621 | 0.097 | 0.768 / 0.809 | 0.594 / 0.611 | 14.35 / 6.54 | 22.27 / 16.92 |
| `iso_sig` | 0.30 / 0.75 | 0.4821 | 0.4713 | 0.6445 | 0.969 / 0.624 | 0.094 | 0.759 / 0.774 | 0.546 / 0.614 | 9.04 / 7.15 | 24.85 / 14.58 |
| `r1209` | 0.30 / 0.80 | 0.4822 | 0.4739 | 0.6563 | 0.967 / 0.629 | 0.095 | 0.752 / 0.736 | 0.595 / 0.625 | 13.50 / 5.77 | 23.65 / 15.54 |

Paired bootstrap contrasts over the 26 IXI val volumes (2,000 resamples, seed `261211`; T1 pass rule: `iso_sig - native_sig` `edge_f1` CI lower bound > -0.01):

| Contrast | T1 | `edge_f1` (95% CI, vols > 0) | `node_f1` | `centreline_recall` | `thick_node_recall` (`r>=1.4`) | `thin_node_recall` (`r<1.4`) | `drawn_ge1p4` | `radius_mae_mm` |
|---|---|---|---|---|---|---|---|---|
| `iso_sig - native_sig` | **PASS** | +0.0026 [-0.0091, +0.0138] (15/26) | -0.0078 [-0.0153, -0.0008] (10/26) | +0.0032 [-0.0154, +0.0216] (11/26) | -0.0089 [-0.0394, +0.0191] (10/26) | -0.0480 [-0.0593, -0.0361] (1/26) | -0.0351 [-0.0821, +0.0111] (10/26) | -0.0031 [-0.0058, -0.0007] (11/26) |
| `native_sig - r1209` | — | -0.0052 [-0.0122, +0.0017] (10/26) | -0.0040 [-0.0103, +0.0017] (13/26) | -0.0079 [-0.0184, +0.0029] (10/26) | +0.0153 [-0.0012, +0.0317] (11/26) | -0.0005 [-0.0088, +0.0067] (14/26) | +0.0729 [+0.0280, +0.1205] (16/26) | +0.0027 [+0.0010, +0.0045] (19/26) |
| `iso_sig - r1209` | — | -0.0026 [-0.0135, +0.0074] (10/26) | -0.0119 [-0.0194, -0.0043] (8/26) | -0.0047 [-0.0226, +0.0128] (12/26) | +0.0064 [-0.0261, +0.0378] (11/26) | -0.0485 [-0.0587, -0.0375] (1/26) | +0.0379 [-0.0048, +0.0806] (17/26) | -0.0003 [-0.0024, +0.0016] (14/26) |

- **Reading:** T1 **PASSES** (`iso_sig - native_sig` Edge F1 `+0.0026 [-0.0091, +0.0138]`, lower bound `-0.0091 > -0.01`), with slightly better Radius MAE (`-0.0031 mm`, `0.094` vs `0.097 mm`, improving `r >= 2 mm` from `0.219` to `0.194 mm`), slightly lower Node F1 (`-0.0078`, driven by `thin_node_recall -0.0480` offset by node precision `0.773` vs `0.752`), lower predicted `beta0` (`9.04` vs `14.35`, GT `14.42`; `|Δβ₀|` `7.15` vs `6.54`), and reduced `beta1` error (`24.85` vs `22.27`, GT `39.19`; `|Δβ₁|` `14.58` vs `16.92`). Comparing `native_sig - r1209` confirms `--sigma-radius-scale 0.5` is safe on IXI: Edge F1, Node F1, and centreline recall CIs all include 0 (at most `-0.0052` Edge F1, while `drawn_lt1p4` is `-0.0134 [-0.0249, -0.0019]`), while `r >= 1.4 mm` drawn coverage increases by `+0.0729 [+0.0280, +0.1205]` (16/26).
- **Bonus zero-shot `iso_sig` TopBrain MRA readout** (15 TopBrain MRA training volumes, `legacy_mad_clip_v1_nonzero` normalisation, scored at IXI `iso_sig` threshold `0.30 / 0.75`):
  - `tb_native`: Edge F1 `0.1460` (P `0.340` / R `0.093`), Node F1 `0.2221`, Cl P/R `0.685 / 0.188`.
  - `tb_iso0469` (resampled to IXI's `0.46875^3 mm` rule grid): Edge F1 `0.2152` (P `0.369` / R `0.152`), Node F1 `0.3111`, Cl P/R `0.727 / 0.340`.
  - Paired `tb_iso0469 - tb_native`: Edge F1 `+0.0692 [+0.0427, +0.0947]` (13/15), Node F1 `+0.0890 [+0.0611, +0.1148]` (14/15), Cl R `+0.1518 [+0.1066, +0.1996]` (14/15), Cl P `+0.0426 [-0.0000, +0.0977]` (12/15). Isotropic `0.469 mm` training bridges most of the `t4v2` scale gap (`0.215` vs `0.246` Edge F1, `0.340` vs `0.361` Cl R of anisotropic `r1111` at matched IXI spacing, vs `0.149` / `0.187` for `r1111` at `iso 0.469 mm`).

## Decoder & operating-point refinements (DONE 12 Dec 2026)

### Refinement #4: Topology-aware threshold tie-breaker (NOT ADOPTED, 12 Dec 2026)

Checked on the bidirectional decodes in `experiments/t1_ixi_20261211/` (`bidir_compare_20261212.json`, jobs `1766009` PARSE `sig`, `1766010` IXI `iso_sig`) to test whether picking an operating point with lower topology error (`|Δβ₀|`, `|Δβ₁|`) inside `0.005` or `0.010` Edge F1 near-tie bands on the selection split improves topology without sacrificing Edge F1:

- **Selection near-tie bands (`bidir`):**
  - PARSE `sig` (8 val vols): `argmax Edge F1` selects `0.20 / 0.50` (`0.3223`); the `0.005` band (`>= 0.3173`) spans 6 grid points (`0.15/0.65`, `0.20/0.50..0.70`) and the `0.010` band (`>= 0.3123`) spans 11 points (`0.15/0.50..0.70`, `0.20/0.50..0.75`).
  - IXI `iso_sig` (16 train vols): `argmax Edge F1` selects `0.25 / 0.85` (`0.4844`); the `0.005` band (`>= 0.4794`) spans 9 points (`0.25/0.75..0.90`, `0.30/0.65..0.85`) and the `0.010` band (`>= 0.4744`) spans 15 points (`0.25/0.60..0.90`, `0.30/0.55..0.90`).
- **Outcome:** Across the `0.005` / `0.010` bands, minimising topology error cuts PARSE `|Δβ₁|` only at the cost of `+14.6` additional broken-component error (`|Δβ₀|`), and hurts IXI validation Edge F1 by `-0.0093`.
- **Decision (NOT ADOPTED):** Keep plain `argmax Edge F1` (breaking exact ties by `Node F1`).

### Refinement #1: Bidirectional edge scoring (`--bidirectional-edges`, ADOPTED 12 Dec 2026)

Implementation: opt-in `--bidirectional-edges` in `scripts/direction1_volume_decode_20261202.py` (`score_pairs`), averaging `(a -> b, b -> a)` edge logits before `sigmoid` (`0.5 * (edge_head(x) + edge_head(x_rev))`) and log-radius predictions before `exp` (`0.5 * (path_radius(x) + path_radius(x_rev).flip(1))`); predicted curves are unchanged. Gives exact `(a -> b)` / `(b -> a)` edge-score and radius symmetry at zero retraining cost.
Jobs: decode `1766009` (PARSE `sig`), `1766010` (IXI `iso_sig`), eval `1770375` (`scripts/bidir_compare_20261212.py`, `experiments/t1_ixi_20261211/bidir_compare_20261212.json`, `logs/bidir-eval-1770375.out`; 2,000-resample paired bootstrap, seeds `261210` / `261211`).

**PARSE `sig` (`PARSE-simp2` / `traced_unet_wide_t2_sig_r1210`, 15 held-out gate vols; 8-val chosen `0.20 / 0.50` for both, so matched == reselected):**

| Variant (thr n/e) | Edge F1 (P / R) | Node F1 | Cl P / R | `|Δβ₀|` | `|Δβ₁|` | Thick node R (`>=5` / `>=8`) | Drawn `>=5` / `>=8` | Radius MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single` (0.20 / 0.50) | 0.3644 (0.3710 / 0.3580) | 0.5542 | 0.9075 / 0.7773 | 33.20 | 10.93 | 0.6503 / 0.2742 | 0.3829 / 0.0626 | 0.2257 |
| `bidir` (0.20 / 0.50) | 0.3656 (0.3705 / 0.3609) | 0.5543 | 0.9068 / 0.7821 | 31.87 | 12.13 | 0.6503 / 0.2742 | 0.3981 / 0.0633 | 0.2216 |

- Paired `bidir - single` (15 gate vols): Edge F1 `+0.0012 [-0.0001, +0.0024]` (9/15), Edge R `+0.0028 [+0.0014, +0.0042]` (9/15), Node F1 `+0.0001 [-0.0012, +0.0012]` (6/15), Cl Recall `+0.0049 [+0.0028, +0.0068]` (13/15), `|Δβ₀|` `-1.33 [-2.33, -0.27]` (12/15 lower), `|Δβ₁|` `+1.20 [+0.47, +2.00]` (10/15 higher), drawn `>=5` `+0.0153 [+0.0000, +0.0358]` (3/15), **Radius MAE `-0.0041 mm [-0.0051, -0.0032]` (15/15 better)**.

**IXI `iso_sig` (`IXI-t1-iso0469` / `traced_unet_wide_t1_iso_sig_r1211`, 26 val vols; 16-train chosen `single = 0.30 / 0.75`, `bidir = 0.25 / 0.85`; matched = `0.30 / 0.75`):**

| Variant (thr n/e) | Edge F1 (P / R) | Node F1 | Cl P / R | `|Δβ₀|` | `|Δβ₁|` | `r>=1.4` nodeR / drawn | `r<1.4` nodeR / drawn | Radius MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single` (0.30 / 0.75) | 0.4713 (0.5689 / 0.4023) | 0.6445 | 0.9691 / 0.6242 | 7.15 | 14.58 | 0.7586 / 0.7737 | 0.5462 / 0.6141 | 0.0943 |
| `bidir_matched` (0.30 / 0.75) | 0.4729 (0.5671 / 0.4055) | 0.6464 | 0.9696 / 0.6300 | 7.19 | 13.23 | 0.7586 / 0.7776 | 0.5462 / 0.6202 | 0.0921 |
| `bidir_reselected` (0.25 / 0.85) | 0.4685 (0.5401 / 0.4137) | 0.6479 | 0.9692 / 0.6424 | 5.92 | 18.42 | 0.8225 / 0.8263 | 0.6424 / 0.6310 | 0.0921 |

- Paired `bidir_matched - single` (26 val vols): Edge F1 `+0.0016 [-0.0006, +0.0039]` (16/26), Node F1 `+0.0019 [-0.0000, +0.0039]` (14/26), Cl Recall `+0.0058 [+0.0010, +0.0109]` (16/26), `|Δβ₀|` `+0.04 [-0.42, +0.65]` (6/26), `|Δβ₁|` `-1.35 [-2.00, -0.69]` (20/26 lower), `drawn_lt1p4` `+0.0061 [+0.0013, +0.0114]` (16/26), **Radius MAE `-0.0023 mm [-0.0030, -0.0016]` (23/26 better)**.
- Paired `bidir_reselected - single` (26 val vols): Edge F1 `-0.0028 [-0.0095, +0.0039]` (13/26), Node F1 `+0.0035 [-0.0025, +0.0097]` (14/26), Cl Recall `+0.0183 [+0.0069, +0.0304]` (17/26), `|Δβ₀|` `-1.23 [-3.00, +0.62]` (15/26 lower), `|Δβ₁|` `+3.85 [+2.46, +5.23]` (23/26 higher), `thick_node_recall` `+0.0639 [+0.0435, +0.0867]` (19/26), `thin_node_recall` `+0.0963 [+0.0847, +0.1077]` (26/26), `drawn_ge1p4` `+0.0526 [+0.0177, +0.0876]` (21/26), `drawn_lt1p4` `+0.0169 [+0.0050, +0.0297]` (17/26), **Radius MAE `-0.0022 mm [-0.0033, -0.0009]` (21/26 better)**.
- **Decision (ADOPTED):** Adopt `--bidirectional-edges` into fuse-and-decode. Exact symmetry is free of extra retraining, Edge F1 is neutral-to-positive (`+0.0012` / `+0.0016` matched), Cl Recall improves (`+0.0049` / `+0.0058`), and Radius MAE improves significantly across almost every volume (`15/15` PARSE `-0.0041 mm`; `23/26` IXI `-0.0023 mm`).

## Track A: T3 scale augmentation `{0.71, 1.0, 1.41}` + `--flip` + `--intensity-aug` (DONE 12 Dec 2026)

Jobs & artifacts: caches `1772239` (`PARSE-t3-aug`: `9,678` train = `3,226` x `{0.355, 0.500, 0.705}` mm over 57 non-gate pts, `1,024` `1.0x` val over 8 pts, `max_target_nodes = 72`), `1772241` (`IXI-t3-aug`: `12,288` train = `4,096` x `{0.3328, 0.46875, 0.6609}` mm over 123 pts, `2,961` `1.0x` val over 26 pts, `max_target_nodes = 92`, plus `TopBrainMRA_t4v2_iso0332_20261212`); unit check `1772121`, smoke `1774263-1774265`, `0.355 mm` `--cpu-feat --check` `1774807`; full PARSE `1775567-1775571`, IXI/TopBrain `1775572-1775575`, eval `1775576` (`scripts/t3_aug_eval_20261212.py`, `experiments/t3_aug_20261212/t3_aug_eval_20261212.json`, `logs/t3-eval-1775576.out`, `launch_summary_20261212.md`).

Setup: both `t3_aug` arms trained from scratch (`unet_wide`, seed `364505`, 60k + 7.5k updates, `--sigma-radius-scale 0.5 --flip --intensity-aug`, Stage 2 `--radius-controls 6 --radius-weight 1.0`), decoded with `--save-radius --bidirectional-edges` (and `--cpu-feat` on `0.355 mm` PARSE), and compared against the single-scale `bidir` baselines (`PARSE sig`, `IXI iso_sig`). `--intensity-aug` (`data/loaders/synthetic_mri.py`: clamp `[0, 1]`, random gamma `[0.85, 1.15]` p=0.5, contrast `[0.90, 1.10]` p=0.5 before `foreground_mean` shift) activates only when `input_modality == 'raw_mra'`. **Correction (16 Dec 2026, audit, verified in the code):** it was *not* inert on PARSE CT. `node_heatmap_probe_20261030.make_dataset` never passes `input_modality`, so `SyntheticMRIDataset` uses its default `raw_mra` for every dataset, and the PARSE `t3_aug` run trained with the gamma / contrast jitter on the HU-windowed CT. The PARSE T3 result is therefore confounded by intensity augmentation as well as by `--flip`.
Chosen `1.0x` operating points: PARSE (8 val) `sig = 0.20 / 0.50` (`0.3223`), `t3_aug = 0.20 / 0.65` (`0.3256`); IXI (train16) `iso_sig = 0.25 / 0.85` (`0.4844`), `t3_aug = 0.25 / 0.80` (`0.4702`).

**PARSE multi-scale evaluation (15 held-out gate vols, `bidir`, 2,000-resample paired bootstrap, seed `261210`):**

| Scale (voxel size) | Arm (thr n/e) | Edge F1 (P / R) | Node F1 | Cl P / R | `|Δβ₀|` / `|Δβ₁|` | Thick node R (`>=5` / `>=8`) | Drawn `>=5` / `>=8` | Map `>=5` / `>=8` | Radius MAE (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0x` (0.500 mm) | `sig` (0.20 / 0.50) | 0.3656 (0.3705 / 0.3609) | 0.5543 | 0.9068 / 0.7821 | 31.87 / 12.13 | 0.6503 / 0.2742 | 0.3981 / 0.0633 | 0.4087 / 0.1948 | 0.2216 |
| `1.0x` (0.500 mm) | `t3_aug` (0.20 / 0.65) | 0.3280 (0.3562 / 0.3040) | 0.5145 | 0.9078 / 0.7120 | 36.93 / 4.40 | 0.3060 / 0.0000 | 0.1414 / 0.0003 | 0.3492 / 0.0782 | 0.2175 |
| `0.71x` (0.355 mm) | `sig` (0.20 / 0.50) | 0.1867 (0.3617 / 0.1258) | 0.3543 | 0.8916 / 0.3425 | 48.60 / 1.87 | 0.3115 / 0.0000 | 0.1469 / 0.0006 | 0.1862 / 0.0125 | 0.2596 |
| `0.71x` (0.355 mm) | `t3_aug` (0.20 / 0.65) | 0.1919 (0.4334 / 0.1232) | 0.3543 | 0.9590 / 0.3377 | 51.27 / 0.20 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.1447 / 0.0009 | 0.2204 |
| `1.41x` (0.705 mm) | `sig` (0.20 / 0.50) | 0.2039 (0.3208 / 0.1494) | 0.3715 | 0.9415 / 0.5324 | 20.27 / 7.80 | 0.5355 / 0.3871 | 0.4155 / 0.1798 | 0.4338 / 0.2630 | 0.2662 |
| `1.41x` (0.705 mm) | `t3_aug` (0.20 / 0.65) | 0.3401 (0.3442 / 0.3362) | 0.5326 | 0.8858 / 0.7888 | 27.13 / 9.20 | 0.6612 / 0.2903 | 0.2859 / 0.0340 | 0.4943 / 0.1885 | 0.2205 |

Paired `t3_aug - sig` contrasts (15 PARSE gate vols; scale drops compare within-arm `0.71x` / `1.41x` against `1.0x`):

| Contrast | Edge F1 (95% CI, vols > 0) | Node F1 | Cl Recall | `thick_node_recall` (`>=5`) | `drawn_ge5` | Radius MAE (mm) |
|---|---|---|---|---|---|---|
| `1.0x`: `t3_aug - sig` | -0.0376 [-0.0480, -0.0276] (1/15) | -0.0398 [-0.0496, -0.0301] (1/15) | -0.0702 [-0.0870, -0.0499] (0/15) | -0.3443 [-0.4433, -0.2514] (0/15) | -0.2568 [-0.3114, -0.2016] (0/15) | -0.0042 [-0.0095, +0.0018] (8/15 higher) |
| `0.71x`: `t3_aug - sig` | +0.0051 [-0.0309, +0.0372] (12/15) | +0.0000 [-0.0390, +0.0358] (10/15) | -0.0048 [-0.0443, +0.0316] (7/15) | -0.3115 [-0.3802, -0.2320] (0/15) | -0.1469 [-0.1989, -0.0961] (0/15) | -0.0392 [-0.0595, -0.0236] (1/15 higher) |
| `1.41x`: `t3_aug - sig` | +0.1362 [+0.1004, +0.1638] (14/15) | +0.1610 [+0.1221, +0.1906] (14/15) | +0.2564 [+0.2341, +0.2807] (15/15) | +0.1257 [+0.0549, +0.2011] (11/15) | -0.1297 [-0.2185, -0.0353] (2/15) | -0.0458 [-0.0540, -0.0356] (1/15 higher) |
| Scale drop (`sig`): `0.71x` / `1.41x` vs `1.0x` | -0.1789 [-0.2177, -0.1383] (0/15) / -0.1617 [-0.1935, -0.1232] (1/15) | — | — | — | — | — |
| Scale drop (`t3_aug`): `0.71x` / `1.41x` vs `1.0x` | -0.1362 [-0.1600, -0.1080] (1/15) / +0.0121 [+0.0009, +0.0221] (11/15) | — | — | — | — | — |

- Patch-level joint radius validation MAE on PARSE `t3_aug` (8 val vols, `logs/t3p-dec-1775569.out`): `0.2201 mm` on GT edges, `0.1825 mm` on predicted edges.

**IXI in-domain validation (26 vols, `1.0x`, `bidir`, 2,000-resample paired bootstrap, seed `261211`):**

| Arm (thr n/e) | Edge F1 (P / R) | Node F1 (P / R) | Cl P / R | `|Δβ₀|` / `|Δβ₁|` | `r>=1.4` nodeR / drawn | `r<1.4` nodeR / drawn | Radius MAE (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `iso_sig` (0.25 / 0.85) | 0.4685 (0.5401 / 0.4137) | 0.6479 (0.7212 / 0.5882) | 0.9692 / 0.6424 | 5.92 / 18.42 | 0.8225 / 0.8263 | 0.6424 / 0.6310 | 0.0921 |
| `t3_aug` (0.25 / 0.80) | 0.4714 (0.5403 / 0.4180) | 0.6427 (0.7203 / 0.5802) | 0.9610 / 0.6429 | 6.69 / 15.08 | 0.7791 / 0.8122 | 0.6039 / 0.6323 | 0.0966 |

- Paired `t3_aug - iso_sig` (26 IXI val vols): Edge F1 `+0.0029 [-0.0056, +0.0115]` (15/26), Node F1 `-0.0053 [-0.0136, +0.0033]` (9/26), Cl Recall `+0.0005 [-0.0098, +0.0110]` (12/26), Cl Precision `-0.0082 [-0.0127, -0.0042]` (6/26), `|Δβ₀|` `+0.77 [-0.58, +2.00]` (16/26 higher), `|Δβ₁|` `-3.35 [-4.62, -2.04]` (5/26 higher), `thick_node_recall` `-0.0434 [-0.0736, -0.0133]` (5/26), `thin_node_recall` `-0.0385 [-0.0502, -0.0270]` (4/26), `drawn_ge1p4` `-0.0141 [-0.0570, +0.0248]` (14/26), `drawn_lt1p4` `+0.0013 [-0.0092, +0.0117]` (12/26), Radius MAE `+0.0045 mm [+0.0026, +0.0063]` (22/26 worse; patch joint-radius val MAE `t3_aug` GT `0.1036` / pred `0.1021 mm` vs `iso_sig` GT `0.0994` / pred `0.0990 mm`).

**Zero-shot TopBrain MRA transfer (15 train vols, `legacy_mad_clip_v1_nonzero`, `bidir`, IXI thresholds `0.25 / 0.85` vs `0.25 / 0.80`):**

| Spacing | Arm | Edge F1 (P / R) | Node F1 (P / R) | Cl P / R | `|Δβ₀|` / `|Δβ₁|` | Contrast `t3_aug - iso_sig` (Edge F1 / Node F1 / Cl P / Cl R) |
|---|---|---:|---:|---:|---:|---|
| `tb_native` | `iso_sig` | 0.1686 (0.3588 / 0.1102) | 0.2478 (0.4645 / 0.1690) | 0.6616 / 0.1839 | 7.53 / 17.20 | — |
| `tb_native` | `t3_aug` | 0.2211 (0.3997 / 0.1528) | 0.3211 (0.5206 / 0.2321) | 0.6976 / 0.3081 | 6.60 / 16.93 | `+0.0525 [+0.0257, +0.0819]` (13/15) / `+0.0733 [+0.0501, +0.0996]` (14/15) / `+0.0360 [-0.0033, +0.0742]` (11/15) / `+0.1242 [+0.1003, +0.1476]` (15/15) |
| `tb_iso0332` | `iso_sig` | 0.2278 (0.3576 / 0.1671) | 0.3388 (0.4971 / 0.2570) | 0.7675 / 0.3201 | 7.00 / 14.60 | — |
| `tb_iso0332` | `t3_aug` | 0.2707 (0.4379 / 0.1959) | 0.3601 (0.5471 / 0.2684) | 0.7564 / 0.3656 | 7.53 / 15.07 | `+0.0429 [+0.0258, +0.0583]` (13/15) / `+0.0213 [+0.0027, +0.0397]` (10/15) / `-0.0111 [-0.0455, +0.0169]` (4/15) / `+0.0455 [+0.0181, +0.0730]` (13/15) |
| `tb_iso0469` | `iso_sig` | 0.2366 (0.3597 / 0.1762) | 0.3280 (0.4786 / 0.2495) | 0.7059 / 0.3658 | 7.93 / 13.53 | — |
| `tb_iso0469` | `t3_aug` | 0.3007 (0.3949 / 0.2428) | 0.3826 (0.4929 / 0.3126) | 0.7164 / 0.4657 | 7.73 / 12.00 | `+0.0641 [+0.0445, +0.0886]` (15/15) / `+0.0546 [+0.0343, +0.0815]` (15/15) / `+0.0106 [-0.0348, +0.0515]` (8/15) / `+0.0999 [+0.0702, +0.1350]` (15/15) |

- Within `t3_aug` on TopBrain MRA, `tb_iso0332` (`k = 2` rule `0.332 mm`) still trails `tb_iso0469` (IXI's `0.469 mm` grid) by `-0.0300 [-0.0470, -0.0119]` Edge F1 (`3/15`) and `-0.1001 [-0.1259, -0.0746]` Cl Recall (`0/15`), showing transfer still favours matching the source training spacing even with `{0.71, 1.0, 1.41}` augmentation.
- **Honest diagnosis of the PARSE vs IXI split:**
  1. *Wide-lumen budget dilution & calibration shift on PARSE:* PARSE arteries reach `~15.9 mm` radius (vs IXI `~3.4 mm` p100). Sampling `{0.71x, 1.0x, 1.41x}` uniformly at the fixed 60k / 7.5k update budget cuts `1.0x` updates to one third, while `0.71x` (`0.355 mm`, `22.7 mm` window) truncates wide lumens (leaving `t3_aug` with `0.0000` thick-node recall and `0.0000` `drawn_ge5` at `0.71x`) and `1.41x` (`0.705 mm`, `45.1 mm` window) sees thick vessels much more cleanly (`0.3401` Edge F1 > `1.0x`'s `0.3280`; `thick_node_recall 0.6612`). Training across all three shifts PARSE val selection upward (`edge_t` `0.50 -> 0.65`), driving the `1.0x` recall drop (`0.3609 -> 0.3040` edge R, `0.7821 -> 0.7120` Cl R), collapsing thick vessels (`thick_node_recall -0.3443`, `drawn_ge5 -0.2568`, `0/15`), and cutting Edge F1 by `-0.0376 [-0.0480, -0.0276]`. IXI's narrower vessel range (`0.46-3.4 mm`) stays well inside all three windows (`21.3-42.3 mm`), so Edge F1 holds (`+0.0029`), though node recall (`thick -0.0434`, `thin -0.0385`), Cl precision (`-0.0082`), and Radius MAE (`+0.0045 mm`, `22/26` worse) still dip slightly.
  2. *Modality asymmetry & bundled flags:* `--intensity-aug` was also active on PARSE CT (correction 16 Dec 2026: `input_modality` defaults to `raw_mra` for every dataset; see the T3 setup above), and `--flip` was bundled into both `t3_aug` runs rather than ablated separately (`§4.18` earlier found flips neutral-to-negative in-domain).
  3. *Clear cross-domain benefit:* Zero-shot TopBrain MRA improves strongly at every spacing (`+0.0429` to `+0.0641` Edge F1, `+0.0213` to `+0.0733` Node F1, `+0.0455` to `+0.1242` Cl Recall, 13–15/15 vols).
- **Decision (Option A):** **Lock single-scale `1.0x`** (no `T3`, no `--flip`, no `--intensity-aug`) for **within-dataset supervised training**, and **reserve `T3 {0.71, 1.0, 1.41} + --flip + --intensity-aug` for cross-domain / pretraining transfer**.

## Track B: Newly onboarded journal datasets (DONE 12 Dec 2026)

Jobs: `1772845` (`TopBrainCTA-iso0484`), `1772147` (`TopBrainMRA-iso0332`), `1772856` (`BRAVA-simp2-radius`), `1772758` (`SyntheticMRI-simp2-radius`), verification `1773427` (`experiments/onboard_20261212/onboard_summary.json`, `logs/onboard-verify-1773427.out`). All four entries were merged into `experiments/multidataset_continuous/plan.json` (backup `experiments/onboard_20261212/plan.before-onboard-merge.json`; test splits untouched). Verification passed across all caches (`crop_mismatches = 0`, `guide_fallback_count = 0`, `node_fallback_count = 0`, `all_files_ok = True`, `all_finite = True`, `zero_share = 0.0`, loader/aug/target `[8, 1, 64, 64, 64]` batch smoke OK).

| Plan entry | Patients (tr / val) | Grid / patch / pad (mm or vox) | Normalisation | Patches (tr / val, total) | Max nodes | Loops (tr / val) | Guide radius tr `p50 / p90 / p100` (mm) | Source notes |
|---|---:|---|---|---:|---:|---:|---:|---|
| `TopBrainCTA-iso0484` | 20 (15 / 5) | `0.484375^3 mm`, `64^3`, `pad 0` | `window_-100_400_v1` | 2,727 / 940 (3,667) | 40 | 394 / 111 | 0.938 / 1.514 / 3.082 | Native CT EDT ridge; `inside_mask_share = 0.966368` (min pt `000028` `0.9557`) |
| `TopBrainMRA-iso0332` | 20 (15 / 5) | `0.332^3 mm`, `64^3`, `pad 0` | `legacy_mad_clip_v1_nonzero` | 4,383 / 1,309 (5,692) | 31 | 250 / 40 | 0.844 / 1.395 / 2.935 | Native MRA EDT ridge; `inside_mask_share = 0.981709` (min pt `000005` `0.9740`) |
| `BRAVA-simp2-radius` | 47 (39 / 8) | `0.619 mm` native, `64^3`, `pad 0` | `legacy_mad_clip_v1_nonzero` | 8,768 / 1,796 (10,564) | 60 | 0 / 0 | 0.545 / 0.830 / 3.608 | Restored from `$STORE`; exact `BRAVA-simp2` patch IDs; SWC radii |
| `SyntheticMRI-simp2-radius` | 77 (64 / 13) | `1.000^3 mm`, `64^3`, `pad 5` (`crop 54`) | `legacy_mad_clip_v1` | 4,096 / 480 (4,576; `full_train = 25,000`) | 52 | 116 / 8 | 1.732 / 3.000 / 6.633 | Exact `SyntheticMRI-simp2` IDs; `guide_voxel_inside_mask = 0.997488` |

- **`TopBrainCTA-iso0484` `inside_mask_share = 0.966368`:** Resampling native `0.398-0.461 mm` CT scans to `0.484375 mm` (`order = 0` NN on seg) on 10/20 volumes slightly clips 1-voxel distal branches (vs `0.99832` native); `99.983%` of curve points fall within 1 isotropic voxel (`3x3x3 = 0.99983`, outside `p50 = 0.353 mm`, `p95 = 0.464 mm`). Spline targets use world-mm GT graphs directly and radii come from native CT mask EDT ridge.
- **BRAVA `47/47` P99.5 fallback fix (`brava_norm_audit.json`, `brava_radius_distribution.json`):** Auditing all 47 skull-stripped train+val BRAVA volumes showed **47/47 (100%)** triggered the P99.5 fallback under `legacy_mad_clip_v1` (`thr_ratio_nz_over_leg` median `1.263`, legacy nonzero median `0.658` vs nonzero-MAD median `0.525`, clipping `1.47%` vs `0.30%` of brain voxels). Regenerated `BRAVA-simp2-radius` with `--nonzero-mad` (`legacy_mad_clip_v1_nonzero`) and native SWC physical radii (`guide_to_swc_mm` p50 `0.122`, p90 `0.221`, p100 `0.498 mm`; refreshed 39-train-pt `native` p50 = `0.619 mm` -> `s_fine = 0.619 mm`).

## Locked Unified Within-Dataset Recipe (ADOPTED 12 Dec 2026)

| Component | Locked setting (within-dataset supervised) | Basis / status |
|---|---|---|
| Resampling & scale | Isotropic `s_fine = max(finest native axis, direct_p50 / 2)`, axis-preserving; single-scale `1.0x` | T0 / T1 / Track A **Option A** (`SyntheticMRI` 1.0, `BRAVA` 0.619, `PARSE` 0.500, `TopBrainCTA` 0.484375, `IXI` 0.46875, `TopBrainMRA` 0.332 mm) |
| Normalisation | CT fixed HU (`window_-1000_700_v1` PARSE, `window_-100_400_v1` TopBrainCTA); `--nonzero-mad` (`legacy_mad_clip_v1_nonzero`) on skull-stripped MRA (BRAVA, TopBrainMRA); `legacy_mad_clip_v1` on SyntheticMRI & native IXI; loader shifts `-0.33335` | T4 v2 + Track B BRAVA audit |
| Patches & targets | `64^3` patches (SyntheticMRI `pad 5 / crop 54`), stride `<= 40`, K8 loop-subdivided splines simplified at `2.0 mm`, `guide_radius_mm` & `node_radius_mm` in mm | `radius_20261208.md` + Track B verified |
| Augmentation | Random quarter turns + Gaussian noise (`p 0.35`, `std <= 0.015`); `--flip` OFF, `--intensity-aug` OFF, `T3` OFF | `§4.18` + Track A **Option A** |
| Architecture | Single-stream `BasicUNet` `unet_wide` `(56, 56, 104, 208, 424, 56)`, `F = 32` (T2 `--context-stream` closed / OFF) | `§4.15` + T2 2x2 closed (11 Dec) |
| Stage 1 (`dense_graph_20261030.py`) | `60,000` updates, batch `8`, `AdamW` (`lr 1e-3`, `wd 1e-4`), `OneCycleLR` (`pct_start 0.05`), `--warmup-gt 2000`, `--sigma 1.5 --nms 3`, `--sigma-radius-scale 0.5`, seed `364505` | T2 2x2 (`--sigma-radius-scale 0.5` adopted) + T1 IXI |
| Stage 2 (`dense_graph_traced_20261030.py`) | `7,500` updates, batch `8`, `AdamW` (`lr 3e-4`, `wd 1e-4`), `OneCycleLR` (`pct_start 0.05`), `--warmup-gt 0`, `--offset-radius 1.75`, `fixed24` (`K24`) + `0.5` vox compress + arc penalty (`lambda 0.1`), `--sigma-radius-scale 0.5`, `--radius-controls 6 --radius-weight 1.0` | `radius_20261208.md` + T2 2x2 + T1 IXI |
| Fuse-and-decode (`direction1_volume_decode_20261202.py`) | Overlap grid (Gaussian `sigma 8`), 8-flip node avg, `NMS 5`, `TAU 0.5`, `SEED_RADIUS 2`, `traced_only=True`, `--save-radius`, **`--bidirectional-edges` ON**, `2 mm` cleaning (`protect=True`) | `frozen_model_20261203.md` + Refinement #1 **ADOPTED** |
| Operating-point rule | Plain `argmax Edge F1` on validation / held-out training volumes (exact ties broken by `Node F1`, no topology tie-breaker) | Refinement #4 **NOT ADOPTED** |
| Transfer / pretraining exception | Enable `T3 {0.71, 1.0, 1.41} + --flip + --intensity-aug` **only** for cross-domain transfer / multi-dataset pretraining runs | Track A **Option A** (zero-shot TopBrain MRA `+0.043..+0.064` Edge F1)

