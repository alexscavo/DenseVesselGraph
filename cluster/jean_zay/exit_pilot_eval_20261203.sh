#!/usr/bin/env bash
# Window-exit pilot, evaluation (3 Dec 2026; docs/research/parse_dvg_20261128.md). Waits for the two stage-2 jobs
# (Slurm event: a 1-CPU job with --dependency=afterany), then for each arm (ctl, noexit; runs *_ft_<arm>_r1203):
#   patch level  scripts/patch_node_classes_20261203.py on the run's adopted-decoding validation rows;
#   volume level fuse-and-decode on the 8 validation + 24 training volumes (node grid 0.10-0.35), operating point on
#                the training volumes, validation once, paired against the adopted fuse-and-decode (--vs);
#                errors by kind and placement ceilings at the chosen point;
# then noexit - ctl paired on validation (stitch_select_20261202.paired on both arms' per-volume results).
# usage: exit_pilot_eval_20261203.sh <stage2 job ctl> <stage2 job noexit>. Do not edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
J_CTL=$1; J_NOEXIT=$2
O=$SCRATCH/experiments/gnbm/dense_graph_20261030/PARSE-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
OUT=$ST/exit_pilot_20261203
VROWS=$ST/rows/PARSE-simp2-traced_unet_wide_long_r1128-nms5-flipavg-edges
E=experiments/exit_finetune_20261203
L=$E/logs
mkdir -p "$L"
FIT24="000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 000074 000078 000080 000082 000090 000091 000092 000096"
GRID="0.1 0.15 0.2 0.25 0.3 0.35"
W="--wait --deadline=now+600minutes --output=$L/%x-%j.out --error=$L/%x-%j.err"
CPU="--account=vnc@cpu --partition=prepost,cpu_p1"
D="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SLURM_CPUS_PER_TASK=8; module purge; module load arch/h100 pytorch-gpu/py3/2.3.1; PY=\$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
echo "=== $(date -Is) waiting for stage 2 jobs $J_CTL $J_NOEXIT"
sbatch $W $CPU --ntasks=1 --cpus-per-task=1 --time=00:05:00 --deadline=now+1440minutes --job-name=ex-wait-full --dependency=afterany:$J_CTL:$J_NOEXIT --wrap=true
sacct -X -n -j $J_CTL,$J_NOEXIT -o JobID,JobName%22,State,Elapsed
ARMS=""
for arm in ctl noexit; do
  if [ -f "$O/traced_unet_wide_ft_${arm}_r1203/final-v2-nms5-flipavg-edges-validation-rows.pkl" ]; then ARMS="$ARMS $arm"; else echo "STOP arm $arm: no evaluation rows"; fi
done
[ -n "$ARMS" ] || exit 1
echo "=== $(date -Is) step 1 for arms:$ARMS (patch classes, fuse-and-decode val + train)"
pids=()
for arm in $ARMS; do
  run=traced_unet_wide_ft_${arm}_r1203
  sbatch $W $CPU --ntasks=1 --cpus-per-task=16 --hint=nomultithread --time=00:40:00 --job-name=ex-classes-$arm --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/patch_node_classes_20261203.py --entry PARSE-simp2 --run $run --out $E/patch_node_classes_${arm}_20261203.json" & pids+=($!)
  sbatch $W --time=00:50:00 --job-name=ex-fd-val-$arm cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $run --split val --node-thresholds $GRID --out $OUT/$arm/val & pids+=($!)
  set -- $FIT24
  for k in 0 1 2; do
    ch="${@:$((k*8+1)):8}"
    sbatch $W --time=00:50:00 --job-name=ex-fd-train$k-$arm cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $run --split train --patients $ch --node-thresholds $GRID --out $OUT/$arm/train & pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p; done
echo "=== $(date -Is) step 2: operating points"
pids=()
for arm in $ARMS; do
  nv=$(ls $OUT/$arm/val/*.pkl 2>/dev/null | wc -l); nt=$(ls $OUT/$arm/train/*.pkl 2>/dev/null | wc -l)
  echo "$arm decoded: val $nv / 8, train $nt / 24"
  if [ "$nv" -ne 8 ] || [ "$nt" -ne 24 ]; then echo "STOP arm $arm: decode incomplete"; continue; fi
  sbatch $W $CPU --ntasks=1 --cpus-per-task=40 --hint=nomultithread --time=01:30:00 --job-name=ex-select-$arm cluster/jean_zay/stitch_select_cpu.slurm \
    --arm d1_traced --name fd_ft_$arm --entry PARSE-simp2 --train $OUT/$arm/train --val $OUT/$arm/val --ref-rows $VROWS --train-patients $FIT24 \
    --current 0.30 0.80 --node-grid $GRID --vs experiments/parse_dvg_20261123/select_d1_traced_20261202.json --out $E/select_fd_${arm}_20261203.json & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "=== $(date -Is) step 3: diagnostics at the chosen points"
pids=()
for arm in $ARMS; do
  J=$E/select_fd_${arm}_20261203.json
  [ -f $J ] || { echo "STOP arm $arm: no selection"; continue; }
  read NT ET < <(python3 -c "import json; c = json.load(open('$J'))['chosen']; print(c[0], c[1])")
  A="--entry PARSE-simp2 --node-t $NT --edge-t $ET --d1 $OUT/$arm/val"
  sbatch $W $CPU --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=00:40:00 --job-name=ex-errors-$arm --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/d1_node_errors_20261203.py $A --out $E/d1_node_errors_${arm}_20261203.json" & pids+=($!)
  sbatch $W $CPU --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=00:40:00 --job-name=ex-headroom-$arm --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/d1_terminal_headroom_20261203.py $A --out $E/d1_terminal_headroom_${arm}_20261203.json" & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
if [ -f $E/select_fd_ctl_20261203.json ] && [ -f $E/select_fd_noexit_20261203.json ]; then
  echo "=== $(date -Is) step 4: noexit - ctl, paired"
  sbatch $W $CPU --ntasks=1 --cpus-per-task=2 --time=00:15:00 --job-name=ex-paired --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY - <<'PYEOF'
import json, sys
sys.path[:0] = ['.', 'scripts']
import stitch_select_20261202 as M
E = '$E'
a, b = (json.load(open(f'{E}/select_fd_{x}_20261203.json')) for x in ('noexit', 'ctl'))
assert sorted(a['per_volume']) == sorted(b['per_volume'])
per = {p: dict(noexit=a['per_volume'][p]['arm'], ctl=b['per_volume'][p]['arm']) for p in a['per_volume']}
n = len(per)
out = dict(chosen=dict(noexit=a['chosen'], ctl=b['chosen']), pooled={k: M.summary(per, k, range(n)) for k in ('noexit', 'ctl')}, paired=M.paired(per, 'noexit', 'ctl'))
json.dump(out, open(f'{E}/paired_noexit_ctl_20261203.json', 'w'), indent=1, default=float)
for k, d in out['paired'].items():
    print(k, round(d['point'], 4), [round(x, 4) for x in d['ci95']], d['higher'])
PYEOF"
fi
echo "=== $(date -Is) done"
ls -la $E/*.json 2>/dev/null
