# Audit of the frozen method: verification and code fixes (16 Dec 2026)

Status: **DONE** (code fixes and checks); trainer-side items **DEFERRED** (see below). No dataset was touched; nothing
was re-scored for the paper. User request (16 Dec): verify the Antigravity audit
(`~/.gemini/antigravity-cli/brain/9aae5997-.../frozen_method_audit_20261216.md`, 22 items), then "fix what can be
fixed right now that doesn't involve datasets. I expect to reimport and re-prepare all the datasets before running
anything else". Copies of every edited file before the edits: `experiments/audit_fixes_20261216/code_before/`
(SHA256SUMS). Jobs: `experiments/audit_fixes_20261216/jobs.txt`.

## Verdicts (checked in the code; measured where size matters)

| # | Audit claim | Verdict | Evidence |
|---|---|---|---|
| 8 | Centreline P/R weighted by vertex density | **Confirmed, FIXED** | `stitch_volume_20261112.densify` kept every polyline vertex; 64-sample predicted edges: a 3 mm edge counted ~22 points/mm vs ~4/mm for a 30 mm edge (unit check) |
| 7 | Radius MAE: coverage bias, raw curves, 64-point lookup | **Confirmed, FIXED** (shared metric + coverage) | six copies of one block in five readouts; only matched GT samples counted; coverage not reported except in `option_a_eval` |
| 2a | `simplify` with every predicted node protected moves a junction onto a < 2 mm spur tip | **Confirmed, FIXED**; rare | the lower vertex id was kept; 4 Dec counts: 17 such moves in 26 IXI volumes, 41 in 8 PARSE volumes (`frozen_model_20261203.md`) |
| 2b | Degree-2 convention inflates node / edge F1 vs competitors | **Known** (measured 4 Dec, user decided to keep every predicted node) | open: which convention the competitor tables use (decision) |
| 9 | Decoder scores 16-NN pairs that the scorer discards | **Confirmed, FIXED** (opt-in `--traced-only`) | ~90% of scored pairs; speed only, no effect on results |
| 9 | 8 flip passes "thrown away" | **By design** | flip-averaged node heat adopted 13 Nov; averaging the centreline map tested 13 Nov, not helping |
| 9 | `/ 64` length features out of range on volume edges | Real, small | kept edges > 96 voxels (the longest path inside a 64^3 patch): IXI 1.7%, PARSE 0.2% (4 val volumes each) |
| 11 | Thresholds chosen on training volumes | **Known** (P3 of `hyperparameters_inventory_20261210.md` section 7) | |
| 6 | `--intensity-aug` inert on PARSE CT | **Wrong claim in our doc, CORRECTED** | `input_modality` defaults to `raw_mra` for every dataset; T3 PARSE arm (not adopted) was augmented |
| 12 | "No Hungarian matching" | **Wording error, CORRECTED** (`dense_traced_model_20261102.md`) | stage-2 labels use `linear_sum_assignment` |
| 12 | Stage-2 edge head half-loaded from stage 1 | **Known** (`stage1_ablations_20261214.md`, 14 Dec) | |
| 13 | Only TopBrain MRA activates the r_p50 / 2 term | **Already documented** (`scale_normalisation_20261209.md`, T0 rerun) | BRAVA anisotropic subjects and the mixed radius definitions: re-import list below |
| 1 | 2 mm stage-2 label matching marks thick-vessel edges negative and explains the 81.5% thick-vessel rejection | Mechanism partly real; **causal claim wrong** | the 81.5% is the `ctxsig` arm (not adopted); in the locked `sig` model the edge head rejects 49 of 1,605 mm of r >= 8 mm GT, tracing misses 91%. PARSE GT nodes with r >= 3 mm: recall 0.59 within r vs 0.35 within 2 mm (215 of ~9,800 nodes); the trunk oracle caps all >= 5 mm vessels at +0.006 Edge F1 |
| 4 | `frames()` flips | Real, negligible | kept edges with a 180-degree flip: IXI 0.2%, PARSE 0.3%; > 60-degree jump ~1% |
| 5 | `descend()` padding kink | Real, negligible | one extra point < 1 voxel from the node, then smoothed |
| 3 | InstanceNorm "critical bug" | **Not a bug** | checkpoint has affine norm weights and no running statistics = InstanceNorm, MONAI / nnU-Net default (CT included); the SyntheticMRI pad issue is handled by decoding with the pad |
| 20 | Data-loader workers share RNG states | Likely wrong (not run) | PyTorch seeds Python `random` and numpy per worker from the seeded base seed |
| 14-19, 21-22 | Tier 3 | not checked one by one, except 22 (below) | |

## Fixes (code only; DONE)

1. **Centreline P/R** (`stitch_volume_20261112.sample`): uniform arc-length samples (new `arc_samples`, step 0.5 mm);
   the polyline's own vertices are no longer added. `densify` is unchanged (stitching geometry and the many
   nearest-point lookups, where extra vertices do not bias anything).
2. **Radius MAE** (`scripts/radius_metric_20261216.py`, used by `t1_ixi_eval_20261211`, `t2pilot_gate_20261210`,
   `bidir_compare_20261212` (both datasets), `t3_aug_eval_20261212`, `option_a_eval_20261213`): kept curves sampled
   every 0.25 mm with the radius by arc-length fraction, self-pairs excluded, and per bin the number of all GT samples,
   so `radius_coverage` (pooled) and per-bin `coverage` are reported next to the error. Per-bin output of t1 / t2pilot
   now as option_a: `mae_mm, covered_mm, gt_mm (all GT length; before 16 Dec it held the scored length), coverage`.
   Unchanged: the GT samples and radii (raw GT; the 2 mm GT carries no radii).
3. **`simplify`** (`simplify_graph_caches_20261110.py`): when both ends of a < 2 mm branch are protected, the node
   with more branches is kept (ties: as before). One-sided boundaries (GT patch exits) are unchanged.
4. **Decoder** (`direction1_volume_decode_20261202.py --traced-only`, opt-in): the run's 16-NN fallback candidates
   are not added; traced pairs, their tracing batches and paths are the same; recorded as `doc['traced_only']`.
   Use it in every decode whose graph is scored traced-only (all of them since 2 Dec).

## Checks (DONE 16 Dec)

- **Unit** (`scripts/checks/check_audit_fixes_20261216.py unit`): all passed. Uniform samples 2.3 / 2.0 points per mm
  on a 3 mm / 30 mm edge (before: 22.3 / 4.0); radius by arc fraction exact on a non-uniformly sampled curve (an
  artificial worst case: index pairing gave 0.33 mm there); self-pairs excluded; a < 2 mm spur next to a protected
  junction keeps the junction in place whichever vertex id is lower.
- **Old vs new readout on existing validation decodes** (CPU job 2031983; 2031783 failed in the check script itself:
  its old mode imported the new modules, fixed with an import hook). IXI control (8 val volumes, 0.25 / 0.85), PARSE sig
  (val8, 0.20 / 0.50; old mode reproduces the documented val8 Edge F1 0.3223). `experiments/audit_fixes_20261216/compare_{old,new}.json`.

  | | IXI old | IXI new | PARSE old | PARSE new |
  |---|---|---|---|---|
  | Edge F1 (simplify fix) | 0.4964 | 0.4970 | 0.3223 | 0.3232 |
  | Node F1 | 0.6542 | 0.6542 | 0.4913 | 0.4916 |
  | centreline precision / recall | 0.9709 / 0.6794 | 0.9758 / 0.6822 | 0.9223 / 0.7166 | 0.9268 / 0.7160 |
  | radius MAE (mm) | 0.0898 | 0.0899 | 0.2008 | 0.2009 |
  | radius coverage (new) | - | 0.676 | - | 0.722 |

  Every fix moves the existing numbers by < 0.005; no earlier conclusion changes. What the fixes add is a correct
  definition for comparisons with other methods (centreline P/R) and the coverage that has to accompany radius MAE.
- **Decoder `--traced-only`** (GPU job 2031801, IXI 000019, node threshold 0.25): identical nodes, the same 293 saved
  pairs, max differences score 8e-5, curve 1.2e-4 mm, radius 6e-5 mm (float noise); candidates scored 2,677 -> 319,
  scoring 0.44 -> 0.17 s. `experiments/audit_fixes_20261216/decoder_traced_only_check.json`.

## Deferred (trainer code; not changed today)

Another session is building the tuning harness (`hparam_search_20261216.py`) and its running check compares both
trainers bit-for-bit against its own snapshot (`experiments/hparam_search_20261216/code_before`). Editing the
trainers now would break that check. These items change training and need a decision before round 1 of the search:
- **Stage-2 label matching within max(2 mm, r)** instead of 2 mm (audit #1): one line in `dense_graph_20261030.match`
  callers; affects ~2% of PARSE nodes; gain bounded by ~+0.006 Edge F1. A recipe change (user decision).
- **`descend` padding** (audit #5): replace the padded copies of the rounded node voxel by the exact endpoint, in both
  `dense_graph_traced_20261030.build_paths` and the decoder's copy; makes paths independent of the batch.
- **`frames` flips** (audit #4): rotation-minimising frame. Changes the corridor orientation of every edge, so old
  checkpoints would need the old frame (a mode key in `final.json`). Effect measured at 0.2-0.3% of edges.
- **Jittered GT nodes outside the patch** (audit #14): clamp to [-0.5, 63.5] in the GT warm-up (stage 1 first 2k
  updates; stage 2 has no warm-up in the recipe).

## For the dataset re-import (not changed; dataset preparation)

- `t4_resample_20261209.py`: `resample_from_to` fills outside the field of view with 0 (= water on CT, not air), drops
  `xyzt_units`, no anti-aliasing when coarsening (only TopBrain MRA coarsens, 0.297 -> 0.332 mm).
- `generate_synthetic_mri_dataset.py` / `audit_synthetic_mri_grid.normalize_like_legacy`: casts intensities to int32
  before the MAD threshold (truncates fractions of resampled float images; negligible on IXI's integer scale).
- BRAVA: some subjects have 0.5625 / 0.625 mm in-plane spacing (BG0006, `BRAVA_preparation.md`); the entry is not
  resampled to one isotropic grid (audit #13, not re-checked).
- GT radius definitions differ by dataset: PARSE (VVG), BRAVA (SWC), the others the 3^3 max-filtered mask EDT
  ("ridge", reported +23-39% over the direct EDT by the audit; the ~+0.1 mm IXI inflation was measured 9 Dec). A
  re-import is the moment to choose one definition or state the difference.
- VVG `native` radius estimator dropping interior samples (audit #18; not re-checked).

## Deferred items: user decision and implementation (18 Dec 2026)

User (18 Dec): keep a fix unless it is wrong, nonsense or proven worse; agreed with this table.

| Item | Verdict | Status |
|---|---|---|
| #1 label matching within max(2 mm, r) | the audit's causal claim is wrong (see above); ceiling +0.006 | **dropped** |
| #4 `frames` flips | real, 0.2-0.3% of edges; the fix changes every edge's corridor convention | **dropped** (more risk than gain) |
| #5 `descend` end kink | real; the padded copies themselves are zero-length, the kink is the step from the exact node to its rounded voxel (<= 0.87 voxel) | **applied, opt-in** `--exact-path-ends` (stage 2; `MODE['exact_ends']` in final.json, the decoder follows the run) |
| #14 jittered GT nodes outside the patch | **larger than the audit said**: ~60% of GT nodes are exit nodes within 1 voxel of a face, so 23% (IXI), 22% (PARSE), 33% (BRAVA) of the jittered GT candidates fall outside the patch (exact expectation over 1,000 training patches each, 18 Dec). Stage 2 uses jittered GT candidates at every update (not only a warm-up), so the edge head trains on endpoints outside the patch that never occur at test time | **applied, opt-in** `--clamp-jitter` (both trainers; clamp to [-0.5, 63.5]) |

Both switches are off by default (every earlier run and the reference runs unchanged) and on in the tuning search
(`hparam_search_20261216.FIXES1 / FIXES2`) and every later run. The search decode also gets `--traced-only`.
Pre-edit copies: `experiments/trainer_fixes_20261218/code_before/` (SHA256SUMS). Check: **DONE, ALL PASSED** (job 2128660, 18 Dec, `experiments/trainer_fixes_20261218/check_trainer_fixes_20261218.json`;
`scripts/checks/check_trainer_fixes_20261218.py`: defaults bit-identical in both stages, switches recorded and acting,
`exact_ends` unit test, decoder follows final.json). It supersedes the 16 Dec tuning-flag check for the default path
(stage-2 final.json now records `exact_ends: false`).
