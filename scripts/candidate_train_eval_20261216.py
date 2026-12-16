#!/usr/bin/env python3
"""Low-threshold training candidates (16 Dec 2026, docs/research/train_candidates_20261216.md): pre-registered paired
readout of arm C vs ctl, with the end_fixes_20261215 protocol unchanged (end_fixes_eval_20261215.py: operating point
per arm on IXI train16 / PARSE val8 over the same grids, scored on IXI val26 / PARSE gate15, paired bootstrap over
subjects). Arm C = stage 2 retrained from ctl's stage 1 with --train-peak-threshold 0.10 (ctl: 0.2), single seed.
Verdict (pre-registered): better = Edge F1 CI lower bound > 0, or thin_node_recall_g2 CI lower bound > 0 with Edge F1 CI
lower bound > -0.01; worse = Edge F1 CI upper bound < 0; else no detectable difference.
usage: candidate_train_eval_20261216.py ixi|parse --out JSON [--workers 20]
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import end_fixes_eval_20261215 as E  # noqa: E402

SCRATCH = Path(os.environ.get('SCRATCH', '/tmp'))
DEC = SCRATCH / 'experiments/gnbm/train_candidates_20261216/decode'
E.IXI_ARMS = dict(ctl=E.IXI_ARMS['ctl'], C=(DEC / 'ixi' / 'C', E.IXI_ARMS['ctl'][1], E.O / 'IXI-t1-iso0469/traced_unet_wide_C_r1216'))
E.PARSE_ARMS = dict(ctl=E.PARSE_ARMS['ctl'], C=(DEC / 'parse' / 'C', E.PARSE_ARMS['ctl'][1], E.O / 'PARSE-t2pilot/traced_unet_wide_C_r1216'))
E.__doc__ = __doc__

if __name__ == '__main__':
    E.main()
