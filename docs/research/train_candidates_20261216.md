# Low-threshold training candidates for the edge head (16 Dec 2026)

Status: **DONE 16 Dec: no detectable difference on IXI or PARSE; not adopted.** Originally pre-registered. Single seed, stage 2 only, within the frozen architecture
(a training setting, not an architecture change). Ledger: `experiments/train_candidates_20261216/jobs.txt`.

## Question (user, 16 Dec)

The candidate-ceiling check (`node_recall_step0_20261215.md`, last section) lowered the node threshold on the frozen
models: many more thin ends get a candidate (IXI 0.47 -> 0.72, PARSE 0.30 -> 0.53), but the edge head keeps no edge to
most of them, so they are cleaned away. That check changed the operating point of a model whose edge head was trained on
candidates >= 0.2 only. If stage 2 is trained with candidates down to 0.10, the edge head sees the low-score true and
false candidates and the pairs between them that are absent at 0.2, and can learn to keep edges to the real ones and to
reject edges to the false ones. Since a node survives only with a kept edge, this is also a learned node filter.

What stage 2 already sees (`dense_graph_traced_20261030.py`): in every update (warmup-gt 0) the jittered GT nodes, with
GT edges as positives, plus the predicted peaks >= --train-peak-threshold (default 0.2, never changed in any launcher),
labelled by matching; at most 200 peaks per patch (`MAX_PEAKS`, highest first). Candidate pairs come from the geodesic
tracing on the predicted centreline mask (frozen in stage 1), so this arm cannot add proposals the tracer does not make
(the larger share of the lost ends in the ceiling check: 0.29 IXI, 0.22 PARSE).

## Arms

- **ctl**: IXI `traced_unet_wide_t1_iso_sig_r1211`, PARSE `traced_unet_wide_t2_sig_r1210` (existing decodes).
- **C**: stage 2 from ctl's stage 1 (`spline6_unet_wide_t1_iso_sig_r1211`, `spline6_unet_wide_t2_sig_r1210`) with
  `--train-peak-threshold 0.10`; every other argument as ctl. Runs `traced_unet_wide_C_r1216`.
  Launcher `cluster/jean_zay/train_candidates_20261216.sh`.

## Readout (pre-registered; `scripts/candidate_train_eval_20261216.py`, the end_fixes_20261215 protocol unchanged)

- Operating point per arm chosen on IXI train16 / PARSE val8 (node grid IXI 0.15-0.50, PARSE 0.10-0.50; the edge grid of
  stitch_select), scored on IXI val26 / PARSE gate15, paired bootstrap over subjects.
- Verdict: better = Edge F1 CI lower bound > 0, or thin_node_recall_g2 CI lower bound > 0 with Edge F1 CI lower bound >
  -0.01; worse = Edge F1 CI upper bound < 0; else no detectable difference.
- Reported alongside: node precision / recall, beta0 / beta1 error, chosen thresholds (and whether at a grid edge; IXI's
  grid starts at 0.15, so a choice of 0.15 for C is flagged), training time.
- Expectation written before the run: gains, if any, more likely in precision (node oracle ceiling +0.08 IXI / +0.12
  PARSE Edge F1) than in thin ends (ceiling for the edge head at most +0.18 IXI / +0.08 PARSE thin-end recall).

## Results

### IXI (DONE 16 Dec; stage 2 2017256 1h44, decode 2017257, readout 2017264; `experiments/train_candidates_20261216/readout_ixi.json`)

Operating points chosen on train16: ctl 0.25 / 0.85, C 0.25 / 0.90 (C's edge threshold at the top of the edge grid;
node threshold interior, so the 0.15 grid-edge caveat does not apply). Scored on val26, C - ctl, paired 95% CI:

| | ctl | C | C - ctl |
|---|---|---|---|
| Edge F1 | 0.4685 | 0.4694 | +0.0009 [-0.0046, +0.0065] |
| edge precision / recall | 0.540 / 0.414 | 0.535 / 0.418 | -0.005 [-0.011, +0.001] / +0.004 [-0.002, +0.010] |
| Node F1 | 0.6479 | 0.6518 | +0.0038 [-0.0003, +0.0081] |
| node precision / recall | 0.721 / 0.588 | 0.716 / 0.598 | -0.006 [-0.011, -0.000] / **+0.010 [+0.006, +0.015]** |
| thin node recall (2 mm GT) | 0.7045 | 0.7049 | +0.0004 [-0.0025, +0.0031] |
| \|beta0\| / \|beta1\| error | 5.92 / 18.42 | 7.04 / 18.04 | +1.12 [+0.19, +2.08] / -0.38 [-1.54, +0.69] |
| Curve F1 | | | -0.0025 [-0.0083, +0.0038] |

**Verdict (pre-registered): no detectable difference.** Best train16 Edge F1 per node threshold, ctl / C: 0.15 0.411 /
0.413, 0.20 0.454 / 0.452, 0.25 0.484 / 0.484, 0.30 0.483 / 0.480, 0.40 0.403 / 0.398: the two curves coincide at every
node threshold, so retraining the edge head on candidates >= 0.10 did not make the low thresholds usable either (both
arms choose the top edge threshold 0.90 at node 0.15-0.20). Single seed.

### PARSE (DONE 16 Dec; stage 2 2017258 1h09, decode 2017259 1h37, readout 2017266; `experiments/train_candidates_20261216/readout_parse.json`)

Operating points chosen on val8: ctl 0.20 / 0.50 (edge threshold at the bottom of the edge grid, as before), C 0.20 /
0.65 (interior). Scored on gate15, C - ctl, paired 95% CI:

| | ctl | C | C - ctl |
|---|---|---|---|
| Edge F1 | 0.3656 | 0.3671 | +0.0015 [-0.0014, +0.0045] |
| edge precision / recall | 0.371 / 0.361 | 0.377 / 0.358 | **+0.006 [+0.003, +0.009]** / -0.003 [-0.006, +0.000] |
| Node F1 | 0.5543 | 0.5561 | +0.0018 [-0.0005, +0.0041] |
| node precision / recall | 0.554 / 0.555 | 0.560 / 0.553 | **+0.006 [+0.003, +0.008]** / -0.002 [-0.004, +0.000] |
| thin node recall (2 mm GT) | 0.6080 | 0.6090 | +0.0009 [-0.0017, +0.0034] |
| \|beta0\| / \|beta1\| error | 31.9 / 12.1 | 36.5 / 10.0 | +4.6 [+2.2, +6.9] / **-2.1 [-3.2, -0.9]** |

**Verdict (pre-registered): no detectable difference.** Best val8 Edge F1 per node threshold, ctl / C: 0.10 0.265 /
**0.294**, 0.15 0.317 / 0.324, 0.20 0.322 / 0.324, 0.25 0.264 / 0.265, >= 0.30 equal. Training on the low candidates
repairs part of the low-threshold loss on PARSE (+0.03 at 0.10), but 0.10 stays below the 0.20 optimum, so the chosen
operating point and the result do not move. Single seed.

## Reading (both datasets)

- Training the edge head (and, through stage 2, the whole network) on candidates down to 0.10 changes nothing that the
  pre-registered rule detects: Edge F1 +0.001 / +0.002, thin node recall +0.000 / +0.001. The effects that do reach
  significance are small and opposite in sign between the datasets (IXI node recall +1 point at -0.5 precision; PARSE
  precision +0.6 point at -0.3 recall).
- The user's point about the frozen-model ceiling check was right in principle: on PARSE the low threshold was partly
  penalised by the train / inference mismatch (+0.03 Edge F1 at 0.10 once trained on it). But the repair does not reach
  the operating point, and on IXI there was no mismatch effect at all.
- Together with the candidate ceiling, this closes the threshold / candidate route for the ends: the low band does hold
  many ends, but neither a different decision on the candidates nor a head trained on them turns them into graph ends.
  The remaining causes are upstream: weak end heat (likely inconsistent end annotation, D3; partly faint vessel on
  PARSE) and the tracer's proposals at thin ends (centreline map). Architecture stays frozen; ends stay a documented
  limitation.
