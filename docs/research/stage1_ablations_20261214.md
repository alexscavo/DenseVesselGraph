# Stage-1 architecture ablations on IXI (14 Dec 2026)

Status: **DONE** (15 Dec 00:56, eval job 1849771). Verdict under the pre-registered rule: **no detectable difference
for A1-A4** (results below; the rule was written before any of them).
Single seed (364505), validation only. Test splits are not read anywhere.

Shorthand used below:
- **stage 1** = `scripts/dense_graph_20261030.py` (U-Net `unet_wide` -> node heat, offsets, centreline, 32 feature
  channels; edge head + B-spline geometry head on the 16 nearest nodes (in mm), corridor along the straight chord;
  first 2,000 updates on jittered GT nodes ("warm-up"), then GT + predicted peaks).
- **stage 2** = `scripts/dense_graph_traced_20261030.py` warm-started from stage 1 (`--init-from`): candidates = geodesic
  tracing on the predicted centreline ("traced") plus the 16 nearest neighbours ("16-NN fallback"); corridor along the
  traced path; one 24-control geometry head ("K24", `heads.22`, rule `fixed24`) with output compression at 0.5 voxel;
  joint radius head (`--radius-controls 6`). 7.5k updates, lr 3e-4.
- **decode** = whole-volume fuse-and-decode (`scripts/direction1_volume_decode_20261202.py --save-radius
  --bidirectional-edges`, node thresholds 0.15-0.50).
- **control** = the T1 `iso_sig` runs on `IXI-t1-iso0469` (`spline6_unet_wide_t1_iso_sig_r1211` ->
  `traced_unet_wide_t1_iso_sig_r1211`, `scale_normalisation_20261209.md`, "T1 IXI isotropic-resampling result").
- **train16** = the 16 IXI training volumes used to choose thresholds in the T1 protocol; **val26** = the 26 IXI
  validation volumes.

## Motivation (user questions, 14 Dec)

1. Does tracing help already in stage 1 (A1)?
2. Does a K24 geometry head learned in stage 1 and kept in stage 2 help (A2)?
3. Does stage 1 need a geometry head at all (A3)?
4. Should stage 2 train traced-only, like the evaluated graph (A4)?
5. Does the predicted node-peak width follow the vessel radius (A5, a measurement)?

## What the code did before (verified)

- **Stage-2 warm-up without `--init-from`.** During the `--warmup-gt` updates the trainer uses GT-node candidates only,
  but it still traces them on the predicted centreline and adds the 16-NN fallback (`dense_graph_traced_20261030.py`,
  main loop: `traced_pairs` is called for every source). From scratch, the early centreline is noise, so the warm-up
  pairs would follow random geodesics. The CPU check confirms it: with the flag off, the warm-up updates have
  `traced_pair_fraction` > 0 (table below). Hence the new opt-in `--warmup-knn-only`.
- **Why stage 2 starts the geometry head and `edge_head.0.weight` fresh.** Two causes. (1) Name: stage 1 calls its
  geometry head `geometry_head`, stage 2 deletes it and builds `heads.<M>` (`TracedDenseGraph.__init__`). (2) Shape:
  stage-2 `path_features` appends the path arc length as one extra, last input (`width = stage-1 width + 1`), so
  `edge_head.0.weight` and `heads.22.0.weight` are (256, W+1) against (256, W) in stage 1. `warm_start` loads only
  equal name and shape, so the control's stage 2 starts `heads.22.*` and `edge_head.0.weight` fresh, while
  `edge_head.0.bias` and `edge_head.2.*` are loaded (control `warm-start.json`: 93 loaded, 12 fresh). The control's
  stage-1 head is also K8 (`--interior 6`), so it could not fill a K24 head anyway.
- **The decoder's candidates.** `direction1_volume_decode_20261202.py` scores the traced pairs plus the run's 16-NN
  fallback when the run's `MODE['knn_fallback']` is on (its log: "696 traced + 6174 16-NN"). The evaluated graph is
  traced-only, because the frozen scorer (`stitch_select_20261202.graph_d1(..., traced_only=True)`) drops untraced pairs.
  So the volume output is traced-only, but the decoder itself is not.

## Code changes (all opt-in; defaults unchanged)

| Flag | File | What it does |
|---|---|---|
| `--warmup-knn-only` (A1) | `scripts/dense_graph_traced_20261030.py` (`WARMUP_KNN_ONLY`, main loop) | warm-up updates use the 16-NN pairs only, along straight chords, with no tracing; afterwards traced + 16-NN fallback |
| `--warm-start-carry-heads` (A2) | same file (`carry_stage1_heads`, `warm_start`) | with `--init-from` a stage-1 checkpoint trained with `--interior M`: `geometry_head.*` fills `heads.<M>.*`, the stage-1 edge head fills `edge_head.0`; the arc-length column starts at 0, so each carried head starts as its stage-1 function. `warm-start.json` then also lists `carried` and `loaded_names` |
| (existing) `--mode chord` (A3) | `scripts/dense_graph_20261030.py` | no geometry loss (`patch_terms`: `model.mode != 'chord'`); the head exists but is never trained, and stage 2 does not load it |
| (existing) `--no-knn-fallback` (A4) | `scripts/dense_graph_traced_20261030.py` | candidates = traced contacts only; recorded in `final.json`, so the decoder also scores traced pairs only |

Copy of the trainer before the edits: `experiments/stage1_ablations_20261214/code_before/` (SHA256SUMS).

CPU check (`scripts/checks/check_stage1_ablations_20261214.py`, `cluster/jean_zay/check_stage1_ablations_cpu.slurm`), job
1848830, **ALL CHECKS PASSED** (`experiments/stage1_ablations_20261214/check_stage1_ablations_20261214.json`):
- Default path, old trainer vs current trainer: the real `main()` on CPU (IXI-t1-iso0469 `--smoke`, 4 updates with a 2-update
  warm-up, batch 2, stage-2 recipe from the control's stage-1 model): every logged training value, all 105 `model.pt`
  tensors, `warm-start.json` and `final.json` are bit-identical.
- `--warmup-knn-only`: `traced_pair_fraction` per update 0, 0, 0.30, 0.51 (warm-up untraced, then traced); the default run
  gives 0.60, 0.21, 0.30, 0.51, i.e. today's warm-up does trace.
- `--warm-start-carry-heads` (random K24 stage-1 model): `heads.22.*` and `edge_head.0.weight` are loaded, first-layer
  columns equal the stage-1 weights plus a zero column, and the carried heads reproduce the stage-1 outputs on random
  features (W = 6,982 -> 6,983 inputs; max abs difference 8.9e-8 geometry, 1.2e-7 edge: float rounding). It refuses the control's K8 checkpoint with an error.
- Default warm start on the control's stage-1 model reproduces the control's recorded `warm-start.json` (93 loaded, same
  12 fresh).
- Warm-up candidates with no contacts = `D.candidate_pairs` (16-NN) exactly, all chords, none traced.
Smoke stage 2 of A2 (job 1848880) `warm-start.json`: `heads.22.0/2.{weight,bias}` and `edge_head.0.weight` in `loaded_names`
and in `carried`; fresh = the radius head and unused buffers only (`anchor`, `basis`, `basis22`, `greville22`, which are
recomputed at construction or unused by stage 2). A1's stage 2 loads everything except the radius head (100 tensors).

Evaluation script self-test (job 1848891): the Dec-12 control decode against itself selects 0.25 / 0.85 on train16 and
reproduces the documented control numbers (Edge F1 0.4685, Node F1 0.6479, Cl P / R 0.9692 / 0.6424, thick / thin node
recall 0.8225 / 0.6424, radius MAE 0.0921 mm; `scale_normalisation_20261209.md`, `bidir_reselected`), all contrasts 0.

## Smoke tests and walltimes (DONE)

Smoke = 200 updates per stage (A1 stage 1: 300 with a 100-update warm-up), `--smoke` data (8 training patches), plus a
1-volume `--check` decode. All 12 smoke jobs COMPLETED (jobs.txt); every decode `--check` passed (same pairs, max path diff 0).

| Stage | Smoke s/update (median) | Peak GPU memory | Full-run estimate | Walltime |
|---|---|---|---|---|
| control stage 1 (T1 smoke / full, for scale) | 0.145 / 0.237 | 14.0 GB (full) | 4 h 00 (job 1724548) | - |
| control stage 2 (T1 smoke / full) | 0.50 / 0.75 (0.78 with curve points) | 12.9 GB (full) | 1 h 49 (job 1724549) | - |
| A1 stage 1, warm-up (16-NN only) | 0.162 | | 2,000 x 0.26 s | |
| A1 stage 1, traced phase (from scratch) | 0.48 (steps 151-300) | 9.9 GB | 58,000 x 0.78 s + evaluations = 13.0 h | **17:00:00** |
| A2 stage 1 (K24) | 0.149 | 6.7 GB | 4 h 07 | 05:30:00 |
| A3 stage 1 (chord) | 0.124 | 6.5 GB | 3 h 25 | 04:30:00 |
| A4 stage 2 (traced-only) | 0.549 | 6.2 GB | 1 h 57 | 02:40:00 |
| stage 2 (A1-A3) | as control | | 1 h 49 | 02:40:00 |
| decode (val26 + train16) | 1 volume: 63-85 s | 5-6.5 GB | 14 min (job 1766010) | 00:30:00 |

A1 uses the control's full stage-2 rate (0.78 s/update incl. curve points), not its smoke rate: smoke rates
underestimate the full data by 1.45-1.6x for the control. Neither trainer has checkpoint / resume, so A1 runs as one
job; 17 h is 1.3x the estimate and below the 20 h cap. A1 is ~3.2x the control's stage-1 time per update.

## Arms

All arms: `IXI-t1-iso0469`, seed 364505, `unet_wide`, `--sigma 1.5 --nms 3 --sigma-radius-scale 0.5`, batch 8. Stage 1 = 60k
updates, lr 1e-3, `--warmup-gt 2000`, curve point every 10k. Stage 2 = `cluster/jean_zay/stage1_ablations_stage2_gpu.slurm`
(the `pu_stage2_20261126.slurm` recipe: 7.5k updates, lr 3e-4, `--warmup-gt 0`, `--radius-controls 6 --radius-weight 1.0`).
Decode = `cluster/jean_zay/stage1_ablations_decode_gpu.slurm` (settings of the control's decode, job 1766010).
Training runs: `$SCRATCH/experiments/gnbm/dense_graph_20261030/IXI-t1-iso0469/<run>`; decodes:
`$SCRATCH/experiments/gnbm/stage1_ablations_20261214/decode/<arm>/{train16,val}`.

| Arm | Stage 1 | Stage 2 | Differs from control in |
|---|---|---|---|
| control | `spline6_unet_wide_t1_iso_sig_r1211` (existing) | `traced_unet_wide_t1_iso_sig_r1211` (existing) | re-decoded with today's decoder, same settings |
| A1 traced stage 1 | `traced_s1_unet_wide_A1_r1214`: the stage-2 trainer from scratch, `--warmup-knn-only` (fixed24 + compression 0.5, arc penalty 0.1, offsets supervised within 1.75 voxels: the stage-2 trainer defaults), no radius head | `traced_unet_wide_A1_r1214` (loads every stage-1 tensor; only the radius head is fresh) | stage-1 candidates, geometry head (K24) and corridor, **plus** the stage-2 trainer's other defaults (arc penalty, offset radius) |
| A2 K24 carried | `spline22_unet_wide_A2_r1214`: control + `--interior 22` | `traced_unet_wide_A2_r1214` + `--warm-start-carry-heads` | stage-1 head K24 instead of K8, **and** the geometry head and `edge_head.0` carried into stage 2 |
| A3 no geometry head | `chord_unet_wide_A3_r1214`: control + `--mode chord` | `traced_unet_wide_A3_r1214` | no geometry loss in stage 1 |
| A4 stage 2 traced-only | control's stage 1 | `traced_unet_wide_A4_r1214` + `--no-knn-fallback` (also at its evaluate-only pass) | no 16-NN fallback in stage-2 training and decoding |

A1 and A2 each change more than one thing (column 4); a difference would show the package, not one cause.

## Pre-registered evaluation (written before any result)

Script: `scripts/stage1_ablations_eval_20261214.py` (one CPU job, afterok on all decodes).
1. Operating point (node, edge) per arm: argmax pooled Edge F1 on the train16 decodes, ties by Node F1; node grid
   0.15-0.50, edge grid of `stitch_select_20261202` (the T1 control protocol, `bidir_compare_20261212.select_thresholds`).
2. Each arm at its own operating point on val26: Edge F1 (primary), Node F1, Curve F1 (whole volume, degree-2 contracted
   branches, 0.25 mm samples, 1.0 mm tolerance; `option_a_eval_20261213._curve_counts`), centreline P / R (1.5 mm),
   thick (GT r >= 1.4 mm) and thin node recall, radius MAE, |Δβ0|, |Δβ1| (`bidir_compare_20261212._ixi_eval_one`).
3. Paired bootstrap over the 26 subjects, 2,000 resamples, seed 261214: arm minus control, 95% CI, subject wins.
4. **Better** = Edge F1 CI lower bound > 0, or Curve F1 CI lower bound > 0 with Edge F1 CI lower bound > -0.01.
   **Worse** = Edge F1 CI upper bound < 0. Otherwise: no detectable difference.
5. Also reported: training s/update (median of 100-update gaps) and wall time per stage, total GPU time (sacct).
6. Single seed, validation only: a "better" here is a candidate for a locked evaluation, not a result.

## Results (DONE, eval job 1849771, 15 Dec 2026)

Output: `experiments/stage1_ablations_20261214/stage1_ablations_eval_20261214.json`. Control re-decode reproduces the
documented numbers exactly (Edge F1 0.4685 at 0.25 / 0.85). val26, each arm at its train16 operating point; arm minus
control, paired bootstrap 95% CI, subjects where the arm is higher out of 26.

| Arm | (node, edge) | Edge F1 | Curve F1 | Thin node recall | β1 error | Verdict |
|---|---|---|---|---|---|---|
| control | 0.25 / 0.85 | 0.4685 | 0.7556 | 0.6424 | 18.4 | - |
| A1 traced stage 1 | 0.30 / 0.75 | +0.006 [-0.003, +0.016] (16) | -0.014 [-0.023, -0.004] (8) | -0.091 [-0.108, -0.076] (0) | -3.6 [-4.9, -2.3] | no detectable difference |
| A2 K24 carried | 0.30 / 0.80 | +0.005 [-0.005, +0.013] (14) | -0.025 [-0.035, -0.015] (6) | -0.090 [-0.105, -0.077] (0) | -2.4 [-4.1, -0.7] | no detectable difference |
| A3 no geometry head | 0.25 / 0.85 | +0.001 [-0.009, +0.011] (13) | -0.002 [-0.012, +0.008] (12) | -0.002 [-0.013, +0.008] (11) | +0.6 [-0.7, +1.9] | no detectable difference |
| A4 stage 2 traced-only | 0.25 / 0.50 | -0.003 [-0.011, +0.005] (13) | -0.034 [-0.044, -0.025] (1) | +0.001 [-0.004, +0.005] (12) | +4.6 [+3.0, +6.2] | no detectable difference |

Stage-1 wall time: control 3.9 h, A1 11.9 h (0.73 s/update, 3.1x), A2 3.9 h, A3 3.2 h (0.19 s/update, -18%).
Stage 2: 1.5-1.6 h for all arms.

Reading (single seed, validation only; none of these is a result for the paper):
- **A1 / A2** move to node threshold 0.30 on train16 and trade recall for precision (edge precision +0.033 / +0.043,
  node precision +0.06; thin / thick node recall -0.09 / -0.06; fewer spurious cycles, β1 error -3.6 / -2.4). On
  train16 at the control's own thresholds (0.25 / 0.85) their centreline recall is 0.620 / 0.646 vs 0.635, so most of
  the val recall drop is likely the operating-point shift, not the model (inferred from train16; val at 0.25 not
  evaluated). A1 costs 3x the stage-1 time for no detectable Edge F1 change.
- **A3**: no metric moves except centreline precision (-0.004) and radius MAE (+0.002 mm). The stage-1 geometry head
  is not needed for this pipeline at this resolution of evidence (CI +-0.01 Edge F1), and dropping it saves 18% of
  stage-1 time.
- **A4**: Edge F1 unchanged, but Curve F1 (-0.034, 1/26 higher), centreline recall (-0.045) and β1 (+4.6, 23/26 worse)
  are worse, and the edge scores shift (its train16 optimum is edge 0.50; at 0.25 / 0.85 its train16 Edge F1 is 0.318).
  The 16-NN fallback in stage-2 training helps the traced-only graph's coverage; keep it.

## A5: node-peak width vs radius (measurement)

Script: `scripts/peak_width_vs_radius_20261214.py` (`cluster/jean_zay/peak_width_gpu_20261214.slurm`). Models: PARSE T2
pilot `ctl` (no radius scale) vs `sig` (`--sigma-radius-scale 0.5`), same data (`PARSE-t2pilot`), stage 2 and stage 1;
IXI control (scale 0.5). All validation patches of each entry (PARSE-t2pilot 1,024; IXI 2,961), single network pass
(no flip averaging). Width per GT node = local Gaussian width at 2 voxels around the peak voxel ("shell sigma": mean heat
on a 2-voxel sphere / peak = exp(-4 / 2 sigma^2)); the same measurement on the run's own training target is the
reference (it reads 1.46 for the 1.5-voxel base target). Nodes within 4 voxels of a patch face are skipped (each node is
in several overlapping patches). The half-max equivalent radius was the first measure, but in the 64-patch smoke its
component was cut by the window or merged with neighbours for most nodes (blobs join the heat along the vessel), so the
shell sigma was added before the full run; half-max values stay in the JSON. Job 1849254 (DONE).
Output: `experiments/stage1_ablations_20261214/peak_width_vs_radius_20261214.json` and `.png`.

![A5](../../experiments/stage1_ablations_20261214/peak_width_vs_radius_20261214.png)

Median shell sigma (voxels) of the predicted blob, stage-2 models; target in brackets; n = nodes measured:

| GT radius (voxels) | PARSE ctl | PARSE sig | IXI control (sig) |
|---|---|---|---|
| 1-1.5 | 1.27 (1.46), n 1447 | 1.27 (1.46), n 1471 | 1.05 (1.46), n 2665 |
| 2-3 | 1.30 (1.46), n 636 | 1.30 (1.46), n 632 | 1.14 (1.46), n 2837 |
| 4-6 | 1.33 (1.46), n 111 | 1.34 (2.03), n 104 | 1.31 (2.22), n 318 |
| 6-8 | 1.55 (1.46), n 22 | 1.60 (3.15), n 23 | 1.52 (3.02), n 16 |
| 8-12 | 1.80 (1.46), n 10 | 1.98 (4.46), n 13 | - |
| >= 12 | 1.94 (1.46), n 7 | 2.17 (7.11), n 13 | - |

Spearman rank correlation of GT radius with predicted width: PARSE ctl 0.22, PARSE sig 0.26, IXI 0.27. Stage-1 models
give the same picture (JSON).

Reading (measured, single seed, validation patches): the predicted blob widens a little with the radius in every model
(about 1.3 -> 2 voxels from thin to the thickest PARSE vessels), but **almost the same with and without
`--sigma-radius-scale 0.5`**: at 4-6 voxels the sig model is at 0.63x its own target, at >= 12 voxels at 0.31x, and its
width differs from ctl by at most ~0.2 voxel (thick bins hold 10-30 nodes). So the radius-scaled target does not make
the network draw radius-sized peaks; the predicted width does not follow the target. Untested explanation (hypothesis):
the CenterNet focal loss only down-weights negatives near a peak by (1 - target)^4, so a wider target relaxes the
penalty around thick-vessel peaks but never asks for a wide prediction.

## Jobs

Ledger with every id and dependency: `experiments/stage1_ablations_20261214/jobs.txt`; logs in `.../logs/`.
Launcher: `cluster/jean_zay/stage1_ablations_20261214.sh` (`smoke`, `full`, `eval`).

Checks / measurements (DONE): CPU check 1848830 (1848528 failed on an import-order bug in the check script itself);
eval self-test 1848891; A5 smoke 1848578, 1848873; A5 full 1849254. Smoke DAG (DONE): A1 1848876 -> 1848877 -> 1848878;
A2 1848879 -> 1848880 -> 1848881; A3 1848882 -> 1848883 -> 1848884; A4 1848885 -> 1848886; control decode 1848887.

Full DAG (DONE, submitted 14 Dec 10:50; all COMPLETED, last 15 Dec 00:56; every arrow = afterok):

| Arm | Stage 1 | Stage 2 | Decode |
|---|---|---|---|
| A1 | 1849748 (17:00:00) | 1849749 (02:40:00) | 1849750 (00:30:00) |
| A2 | 1849751 (05:30:00) | 1849752 (02:40:00) | 1849754 (00:30:00) |
| A3 | 1849755 (04:30:00) | 1849756 (02:40:00) | 1849758 (00:30:00) |
| A4 | control's | 1849759 (02:40:00) | 1849760 (00:30:00) |
| control | existing | existing | 1849761 (00:30:00) |

Eval: CPU job **1849771** (01:00:00), afterok:1849750:1849754:1849758:1849760:1849761, writes
`experiments/stage1_ablations_20261214/stage1_ablations_eval_20261214.json` (log `logs/s1abl-eval-1849771.out`).
Expected finish: about 20-22 h after the A1 stage 1 starts (A1 is the critical path).
