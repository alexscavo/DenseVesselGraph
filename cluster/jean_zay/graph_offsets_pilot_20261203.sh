#!/usr/bin/env bash
# Graph-partitioned long-range offsets pilot, one dataset (3 Dec 2026; docs/research/parse_dvg_20261128.md "Vessel ends").
#   0 smoke    goff, 200 updates per stage (submit_graph_offsets_20261203.sh smoke). Checks: both stages logged the
#              offset terms in every batch (peaks > 0, finite), the stage-2 evaluation exists and traced with
#              MODE['bridge']. Then one validation volume decoded whole with --check (bridged volume functions ==
#              patch functions on real data). Walltimes of the full runs = 1.3 x the control job's measured time x
#              (smoke time per update / the window-exit smoke's time per update), per stage.
#   1 full     goff submitted (6000 + 7500 updates), waited on with a 1-CPU afterany --wait job (Slurm event).
#   2-4        patch node classes (own thresholds, and at the control's if the rows allow); fuse-and-decode on the
#              validation + 24 training volumes; operating point on the training volumes, validation once vs the
#              adopted fuse-and-decode (--vs); errors by kind + placement ceilings at the chosen point.
#   5          goff - ctl paired on validation (ctl = traced_unet_wide_ft_ctl_r1203, the window-exit pilot's control).
# 3 Dec evening: env ARM (goff default; goffh = + --offset-head). Full runs are now stage 1, then a LEARNING GATE on
# training patches (scripts/checks/goff_learning_check_20261203.py: at 3-6 voxel targets L1 <= 0.8 x the zero-offset L1,
# mean |offset| >= 1.5 voxels, cosine at peaks with targets > 2 voxels >= 0.5; fixed before the run), then stage 2.
# usage: [ARM=goffh] graph_offsets_pilot_20261203.sh PARSE-simp2|IXI-simp2 [<stage2 job id of the full run>] (re-launch
# after a restart with the job id; later steps skip outputs that exist). Do not edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
ENTRY=$1
O=$SCRATCH/experiments/gnbm/dense_graph_20261030/$ENTRY
ST=$SCRATCH/experiments/gnbm/stitching_20261112
case $ENTRY in
  PARSE-simp2)
    k=parse; REF=$ST/rows/PARSE-simp2-traced_unet_wide_long_r1128-nms5-flipavg-edges
    VS=experiments/parse_dvg_20261123/select_d1_traced_20261202.json; CTL=experiments/exit_finetune_20261203/select_fd_ctl_20261203.json
    CTLCLS=experiments/exit_finetune_20261203/patch_node_classes_ctl_20261203.json
    TRAIN="000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 000074 000078 000080 000082 000090 000091 000092 000096"
    GRID="0.1 0.15 0.2 0.25 0.3 0.35"; CUR="0.30 0.80"; NV=8; CH=12; TDEC=00:55:00; TSEL=01:30:00
    REF1=22.1; REF2=68.4 ;;  # minutes, window-exit ctl jobs 1164343 / 1164344
  IXI-simp2)
    k=ixi; REF=$ST/rows/IXI-simp2-traced_unet_wide_long_r1111-nms5-flipavg-edges
    VS=experiments/ixi_fuse_decode_20261203/select_fd_ixi_20261203.json; CTL=experiments/exit_finetune_20261203/ixi/select_fd_ctl_ixi_20261203.json
    CTLCLS=experiments/exit_finetune_20261203/ixi/patch_node_classes_ctl_ixi_20261203.json
    TRAIN="000000 000002 000004 000005 000007 000008 000009 000011 000013 000014 000015 000017 000018 000020 000021 000022 000024 000025 000026 000027 000029 000030 000032 000033"
    GRID="0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5"; CUR="0.35 0.85"; NV=26; CH=24; TDEC=00:25:00; TSEL=01:45:00
    REF1=34.1; REF2=110 ;;  # minutes, window-exit ctl stage 1 1168717; stage 2 = 26 Nov IXI ctl 827103 (1 h 50)
  *) echo "unknown entry $ENTRY"; exit 2 ;;
esac
E=experiments/graph_offsets_20261203/$k
L=$E/logs
OUT=$ST/graph_offsets_20261203/$k
mkdir -p "$L"
VALP=$(python3 -c "import json; print(' '.join(json.load(open('$VS'))['val_patients']))")
W="--wait --output=$L/%x-%j.out --error=$L/%x-%j.err"
CPU="--account=vnc@cpu --partition=prepost,cpu_p1"
D="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SLURM_CPUS_PER_TASK=8; module purge; module load arch/h100 pytorch-gpu/py3/2.3.1; PY=\$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
ARM=${ARM:-goff}
RUN=traced_unet_wide_ft_${ARM}_r1203
SMK=$OUT/smoke${ARM#goff}
PYN() { ( module purge >/dev/null 2>&1; module load arch/h100 pytorch-gpu/py3/2.3.1 >/dev/null 2>&1; PYTHONNOUSERSITE=1 "$(python -c 'import sys; print(sys.base_prefix)')/bin/python" "$@" ); }  # python with numpy (login python3 has none)
waitjobs() { sbatch $W $CPU --deadline=now+$2minutes --ntasks=1 --cpus-per-task=1 --time=00:05:00 --job-name=go-wait-$k --dependency=afterany:$1 --wrap=true >/dev/null; sacct -X -n -j ${1//:/,} -o JobID,JobName%22,State,Elapsed; }
smoke_ok() {  # prints "<stage-1 walltime> <stage-2 walltime>" on success
  python3 - "$O/spline6_unet_wide_ft_${ARM}_smoke_r1203" "$O/traced_unet_wide_ft_${ARM}_smoke_r1203" \
    "$O/spline6_unet_wide_ft_noexit_smoke_r1203" "$O/traced_unet_wide_ft_noexit_smoke_r1203" "$REF1" "$REF2" <<'PYEOF'
import json, math, os, statistics, sys
new1, new2, ref1, ref2, m1, m2 = sys.argv[1:]
def rows(r):
    return [json.loads(l) for l in open(os.path.join(r, 'training.jsonl'))]
def per_update(rs):
    return statistics.median((b['seconds'] - a['seconds']) / (b['step'] - a['step']) for a, b in zip(rs, rs[1:]))
out = []
for new, ref, m in ((new1, ref1, m1), (new2, ref2, m2)):
    rs = rows(new)
    bad = [x['step'] for x in rs if not (x.get('offset_peaks', 0) > 0 and math.isfinite(x.get('offset_peak_l1', float('nan')))
                                         and math.isfinite(x.get('offset_dense_l1', float('nan'))))]
    assert rs and not bad, (new, 'batches without offset terms', bad[:10])
    ratio = per_update(rs) / per_update(rows(ref))
    minutes = 5 * math.ceil(1.3 * float(m) * ratio / 5)
    tail = rs[-1]
    print(f'{os.path.basename(new)}: {len(rs)} batches, last: peaks {tail["offset_peaks"]}, peak target {tail["offset_peak_target_vox"]:.2f} vox, '
          f'peak L1 {tail["offset_peak_l1"]:.3f}, dense L1 {tail["offset_dense_l1"]:.3f}; time per update x{ratio:.2f} -> walltime {minutes} min',
          file=sys.stderr)
    out.append(f'{minutes // 60:02d}:{minutes % 60:02d}:00')
fin = json.load(open(os.path.join(new2, 'final-v2-nms5-flipavg-edges.json')))
assert fin.get('mode', {}).get('bridge') is True, ('stage-2 evaluation without bridge', fin.get('mode'))
print(' '.join(out))
PYEOF
}
if [ $# -ge 2 ]; then
  J2=$2
else
  echo "=== $(date -Is) step 0: smoke"
  if ! WT=$(smoke_ok 2>/dev/null); then
    s=$(ENTRY=$ENTRY ARM=$ARM bash cluster/jean_zay/submit_graph_offsets_20261203.sh smoke) || { echo "STOP: smoke submission failed: $s"; exit 1; }
    echo "$s"
    waitjobs "$(echo "$s" | sed -n 's/.*stage1 \([0-9]*\) .*stage2 \([0-9]*\) .*/\1:\2/p')" 240
    WT=$(smoke_ok) || { echo "STOP: smoke failed"; exit 1; }
  fi
  smoke_ok >/dev/null  # print the smoke summary to the log
  read TF1 TF2 <<< "$WT"
  echo "full walltimes: stage 1 $TF1, stage 2 $TF2"
  P1=$(python3 -c "print('$VALP'.split()[0])")
  if [ ! -f $SMK/$P1.pkl ]; then
    sbatch $W --time=00:30:00 --job-name=go-chk-$k-$ARM cluster/jean_zay/direction1_gpu.slurm $ENTRY traced_unet_wide_ft_${ARM}_smoke_r1203 \
      --split val --patients $P1 --check --node-thresholds 0.3 --out $SMK >/dev/null
  fi
  grep -h "CHECK" $L/go-chk-$k-$ARM-*.out | tail -1
  [ -f $SMK/$P1.pkl ] || { echo "STOP: whole-volume check failed"; exit 1; }
  PYN -c "
import pickle, numpy as np
d = pickle.load(open('$SMK/$P1.pkl', 'rb')); r = d['per_threshold'][0.3]
m = r.get('moved_mm'); assert m is not None and d['mode'].get('bridge'), 'decode without bridge'
print('smoke volume $P1: %d nodes, node - peak moved median %.2f mm, p90 %.2f, max %.2f; %d traced pairs' % (len(m), np.median(m), np.percentile(m, 90), m.max(), r['traced_pairs']))
" || { echo "STOP: smoke volume decode not bridged"; exit 1; }
  S1=$O/spline6_unet_wide_ft_${ARM}_r1203
  if [ ! -f $S1/model.pt ]; then
    echo "=== $(date -Is) step 1a: full stage 1"
    s=$(ENTRY=$ENTRY ARM=$ARM STAGE=1 TF1=$TF1 TF2=$TF2 bash cluster/jean_zay/submit_graph_offsets_20261203.sh full) || { echo "STOP: stage-1 submission failed: $s"; exit 1; }
    echo "$s"
    waitjobs "$(echo "$s" | sed -n 's/.*stage1 \([0-9]*\) .*/\1/p')" 600
  fi
  [ -f $S1/model.pt ] || { echo "STOP: stage 1 failed"; exit 1; }
  echo "=== $(date -Is) step 1b: learning gate (training patches)"
  jg=$(ENTRIES=$ENTRY sbatch --parsable --wait --job-name=go-gate-$k-$ARM cluster/jean_zay/goff_learning_check_cpu.slurm spline6_unet_wide_ft_${ARM}_r1203)
  R=$(grep "^RESULT" experiments/graph_offsets_20261203/logs/go-gate-$k-$ARM-$jg.out | tail -1 | cut -c8-)
  echo "learning check: $R"
  python3 -c "import json, sys; r = json.loads(sys.argv[1]); ok = r['l1_3_6'] <= 0.8 * r['zero_3_6'] and r['pred_3_6'] >= 1.5 and r['peak_far_cos'] >= 0.5; print('GATE', 'PASS' if ok else 'FAIL', 'L1/zero %.2f, mean move %.2f vox, peak cosine %.2f' % (r['l1_3_6'] / r['zero_3_6'], r['pred_3_6'], r['peak_far_cos'])); sys.exit(0 if ok else 1)" "$R" || { echo "STOP: the offsets did not learn (gate), no stage 2"; exit 1; }
  echo "=== $(date -Is) step 1c: full stage 2"
  s=$(ENTRY=$ENTRY ARM=$ARM STAGE=2 TF1=$TF1 TF2=$TF2 bash cluster/jean_zay/submit_graph_offsets_20261203.sh full) || { echo "STOP: stage-2 submission failed: $s"; exit 1; }
  echo "$s"
  J2=$(echo "$s" | sed -n 's/.*stage2 \([0-9]*\) .*/\1/p')
fi
echo "=== $(date -Is) waiting for stage 2 job $J2"
waitjobs "$J2" 1440
[ -f "$O/$RUN/final-v2-nms5-flipavg-edges-validation-rows.pkl" ] || { echo "STOP: no evaluation rows"; exit 1; }
echo "=== $(date -Is) step 2: patch classes, fuse-and-decode val + train"
pids=()
read CNT CET < <(python3 -c "import json; t = json.load(open('$CTLCLS'))['summary']['thresholds']; print(t['node'], t['edge'])" 2>/dev/null) || true
MATCHED=""; [ -n "${CNT:-}" ] && MATCHED="; PYTHONNOUSERSITE=1 \$PY -u scripts/patch_node_classes_20261203.py --entry $ENTRY --run $RUN --node-t $CNT --edge-t $CET --out $E/patch_node_classes_${ARM}_at_ctl_$k.json || echo 'no matched-threshold classes (rows cut above the control threshold)'"
[ -f $E/patch_node_classes_${ARM}_$k.json ] || { sbatch $W $CPU --ntasks=1 --cpus-per-task=16 --hint=nomultithread --time=00:40:00 --job-name=go-classes-$k --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/patch_node_classes_20261203.py --entry $ENTRY --run $RUN --out $E/patch_node_classes_${ARM}_$k.json$MATCHED" & pids+=($!); }
[ "$(ls $OUT/$ARM/val/*.pkl 2>/dev/null | wc -l)" -eq $NV ] || { sbatch $W --time=$TDEC --job-name=go-fd-val-$k cluster/jean_zay/direction1_gpu.slurm $ENTRY $RUN --split val --node-thresholds $GRID --out $OUT/$ARM/val & pids+=($!); }
set -- $TRAIN
for ((i = 1; i <= 24; i += CH)); do
  ch="${@:$i:$CH}"
  sbatch $W --time=$TDEC --job-name=go-fd-train$i-$k cluster/jean_zay/direction1_gpu.slurm $ENTRY $RUN --split train --patients $ch --node-thresholds $GRID --out $OUT/$ARM/train & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
nv=$(ls $OUT/$ARM/val/*.pkl 2>/dev/null | wc -l); nt=$(ls $OUT/$ARM/train/*.pkl 2>/dev/null | wc -l)
echo "=== $(date -Is) step 3: operating point (decoded val $nv / $NV, train $nt / 24)"
[ "$nv" -eq $NV ] && [ "$nt" -eq 24 ] || { echo "STOP: decode incomplete"; exit 1; }
[ -f $E/select_fd_${ARM}_$k.json ] || sbatch $W $CPU --ntasks=1 --cpus-per-task=40 --hint=nomultithread --time=$TSEL --job-name=go-select-$k cluster/jean_zay/stitch_select_cpu.slurm \
  --arm d1_traced --name fd_ft_$ARM --entry $ENTRY --train $OUT/$ARM/train --val $OUT/$ARM/val --ref-rows $REF --train-patients $TRAIN \
  --current $CUR --node-grid $GRID --vs $VS --out $E/select_fd_${ARM}_$k.json
[ -f $E/select_fd_${ARM}_$k.json ] || { echo "STOP: no selection"; exit 1; }
read NT ET < <(python3 -c "import json; c = json.load(open('$E/select_fd_${ARM}_$k.json'))['chosen']; print(c[0], c[1])")
echo "=== $(date -Is) step 4: diagnostics at the chosen point node $NT edge $ET"
A="--entry $ENTRY --patients $VALP --node-t $NT --edge-t $ET --d1 $OUT/$ARM/val"
pids=()
[ -f $E/d1_node_errors_${ARM}_$k.json ] || { sbatch $W $CPU --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=00:40:00 --job-name=go-errors-$k --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/d1_node_errors_20261203.py $A --out $E/d1_node_errors_${ARM}_$k.json" & pids+=($!); }
[ -f $E/d1_terminal_headroom_${ARM}_$k.json ] || { sbatch $W $CPU --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=00:40:00 --job-name=go-headroom-$k --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/d1_terminal_headroom_20261203.py $A --out $E/d1_terminal_headroom_${ARM}_$k.json" & pids+=($!); }
for p in "${pids[@]}"; do wait $p; done
echo "=== $(date -Is) step 5: goff - ctl, paired"
[ -f $CTL ] || { echo "STOP: control selection $CTL not there yet (re-launch with the job id when it is)"; exit 1; }
sbatch $W $CPU --ntasks=1 --cpus-per-task=2 --time=00:15:00 --job-name=go-paired-$k --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY - <<'PYEOF'
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'scripts']
import stitch_select_20261202 as M
a, b = json.load(open('$E/select_fd_${ARM}_$k.json')), json.load(open('$CTL'))
assert sorted(a['per_volume']) == sorted(b['per_volume'])
per = {p: dict(goff=a['per_volume'][p]['arm'], ctl=b['per_volume'][p]['arm']) for p in a['per_volume']}
n = len(per)
moved = np.concatenate([pickle.loads(f.read_bytes())['per_threshold'][a['chosen'][0]]['moved_mm'] for f in sorted(Path('$OUT/$ARM/val').glob('*.pkl'))])
out = dict(chosen=dict(goff=a['chosen'], ctl=b['chosen']), pooled={x: M.summary(per, x, range(n)) for x in ('goff', 'ctl')},
           paired=M.paired(per, 'goff', 'ctl'), moved_mm=dict(n=int(len(moved)), median=float(np.median(moved)), p75=float(np.percentile(moved, 75)),
           p90=float(np.percentile(moved, 90)), share_over_1mm=float((moved > 1).mean()), share_over_2mm=float((moved > 2).mean())))
json.dump(out, open('$E/paired_${ARM}_ctl_$k.json', 'w'), indent=1, default=float)
print('moved', out['moved_mm'])
for x, d in out['paired'].items():
    print(x, round(d['point'], 4), [round(v, 4) for v in d['ci95']], d['higher'])
PYEOF"
echo "=== $(date -Is) done"
ls -la $E/*.json 2>/dev/null
