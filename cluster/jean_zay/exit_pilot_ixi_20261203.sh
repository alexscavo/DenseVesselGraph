#!/usr/bin/env bash
# Window-exit pilot on IXI (3 Dec 2026; user: "launch a training of the fuse and decode whole volume approach we are
# using now on PARSE, but indeed on IXI"; docs/research/parse_dvg_20261128.md). Same recipe as the PARSE pilot
# (submit_exit_finetune_20261203.sh, ENTRY=IXI-simp2: 6000 + 7500 updates from IXI's adopted stage 1
# spline6_unet_wide_long_r1111; arms ctl / noexit, same seed), same readout as exit_pilot_eval_20261203.sh, at IXI's
# sizes (26 validation volumes, the first 24 training volumes, node grid 0.10-0.50, current = the adopted IXI model's
# pipeline at 0.35 / 0.85, --vs = adopted IXI fuse-and-decode). Extra arm ctl1126 = the 26 Nov IXI control fine-tune
# (traced_unet_wide_ft_ctl_r1126, same recipe, older code): evaluated only, as a run-to-run noise reference.
#   0 smoke   noexit, 200 updates per stage; checks: both jobs COMPLETED, exits ignored in every logged batch of both
#             stages, the stage-2 evaluation written. Skipped when the smoke runs exist and pass the checks.
#   1 full    ctl + noexit submitted (or, given job ids, waited on); a 1-CPU afterany --wait job is the event.
#   2-4       per arm: patch node classes; fuse-and-decode val + train; operating point on training volumes, validation
#             once vs the adopted IXI fuse-and-decode; errors by kind + placement ceilings at the chosen point.
#   5         paired on validation: noexit - ctl, ctl - ctl1126 (noise), noexit - ctl1126.
# Outputs experiments/exit_finetune_20261203/ixi/; maps in $SCRATCH/.../stitching_20261112/exit_pilot_ixi_20261203/.
# usage: exit_pilot_ixi_20261203.sh [<stage2 job ctl> <stage2 job noexit>]   (job ids: re-launch after the full
# submission; steps 2-4 skip outputs that already exist). Do not edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
O=$SCRATCH/experiments/gnbm/dense_graph_20261030/IXI-simp2
ST=$SCRATCH/experiments/gnbm/stitching_20261112
OUT=$ST/exit_pilot_ixi_20261203
REF=$ST/rows/IXI-simp2-traced_unet_wide_long_r1111-nms5-flipavg-edges
VS=experiments/ixi_fuse_decode_20261203/select_fd_ixi_20261203.json
E=experiments/exit_finetune_20261203/ixi
L=$E/logs
mkdir -p "$L"
TRAIN="000000 000002 000004 000005 000007 000008 000009 000011 000013 000014 000015 000017 000018 000020 000021 000022 000024 000025 000026 000027 000029 000030 000032 000033"
VALP=$(python3 -c "import json; print(' '.join(json.load(open('$VS'))['val_patients']))")
GRID="0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5"
W="--wait --output=$L/%x-%j.out --error=$L/%x-%j.err"
CPU="--account=vnc@cpu --partition=prepost,cpu_p1"
D="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SLURM_CPUS_PER_TASK=8; module purge; module load arch/h100 pytorch-gpu/py3/2.3.1; PY=\$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
run_of() { case $1 in ctl1126) echo traced_unet_wide_ft_ctl_r1126 ;; *) echo traced_unet_wide_ft_${1}_r1203 ;; esac; }
waitjobs() { sbatch $W $CPU --deadline=now+$2minutes --ntasks=1 --cpus-per-task=1 --time=00:05:00 --job-name=exi-wait --dependency=afterany:$1 --wrap=true >/dev/null; sacct -X -n -j ${1//:/,} -o JobID,JobName%22,State,Elapsed; }
smoke_ok() {
  python3 - "$O/spline6_unet_wide_ft_noexit_smoke_r1203" "$O/traced_unet_wide_ft_noexit_smoke_r1203" <<'PYEOF'
import json, os, sys
for r in sys.argv[1:]:
    rows = [json.loads(l) for l in open(os.path.join(r, 'training.jsonl'))]
    n = [x.get('exit_nodes_ignored') for x in rows]
    assert rows and all(v is not None and v > 0 for v in n), (r, n)
    print(os.path.basename(r), len(rows), 'logged batches, exits ignored per batch', min(n), '-', max(n))
assert os.path.exists(os.path.join(sys.argv[2], 'final-v2-nms5-flipavg-edges.json')), 'no stage-2 evaluation'
PYEOF
}
if [ $# -ge 2 ]; then
  J_CTL=$1; J_NOEXIT=$2
else
  echo "=== $(date -Is) step 0: smoke (noexit, 200 updates per stage)"
  if ! smoke_ok 2>/dev/null; then
    s=$(ENTRY=IXI-simp2 ARMS=noexit bash cluster/jean_zay/submit_exit_finetune_20261203.sh smoke) || { echo "STOP: smoke submission failed: $s"; exit 1; }
    echo "$s"
    js=$(echo "$s" | sed -n 's/.*stage1 \([0-9]*\) .*stage2 \([0-9]*\) .*/\1:\2/p')
    waitjobs "$js" 240
  fi
  smoke_ok || { echo "STOP: smoke failed"; exit 1; }
  echo "=== $(date -Is) step 1: full fine-tunes ctl + noexit"
  s=$(ENTRY=IXI-simp2 bash cluster/jean_zay/submit_exit_finetune_20261203.sh full) || { echo "STOP: full submission failed: $s"; exit 1; }
  echo "$s"
  J_CTL=$(echo "$s" | sed -n 's/^IXI-simp2 ctl: .*stage2 \([0-9]*\) .*/\1/p'); J_NOEXIT=$(echo "$s" | sed -n 's/^IXI-simp2 noexit: .*stage2 \([0-9]*\) .*/\1/p')
  echo "stage 2 jobs: ctl $J_CTL, noexit $J_NOEXIT"
fi
echo "=== $(date -Is) waiting for stage 2 jobs $J_CTL $J_NOEXIT"
waitjobs "$J_CTL:$J_NOEXIT" 1440
ARMS=""
for arm in ctl noexit ctl1126; do
  if [ -f "$O/$(run_of $arm)/final-v2-nms5-flipavg-edges-validation-rows.pkl" ]; then ARMS="$ARMS $arm"; else echo "STOP arm $arm: no evaluation rows"; fi
done
echo "=== $(date -Is) step 2 for arms:$ARMS (patch classes, fuse-and-decode val + train)"
pids=()
for arm in $ARMS; do
  run=$(run_of $arm)
  [ -f $E/patch_node_classes_${arm}_ixi_20261203.json ] || { sbatch $W $CPU --ntasks=1 --cpus-per-task=16 --hint=nomultithread --time=00:40:00 --job-name=exi-classes-$arm --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/patch_node_classes_20261203.py --entry IXI-simp2 --run $run --out $E/patch_node_classes_${arm}_ixi_20261203.json" & pids+=($!); }
  [ "$(ls $OUT/$arm/val/*.pkl 2>/dev/null | wc -l)" -eq 26 ] || { sbatch $W --time=00:25:00 --job-name=exi-fd-val-$arm cluster/jean_zay/direction1_gpu.slurm IXI-simp2 $run --split val --node-thresholds $GRID --out $OUT/$arm/val & pids+=($!); }
  [ "$(ls $OUT/$arm/train/*.pkl 2>/dev/null | wc -l)" -eq 24 ] || { sbatch $W --time=00:25:00 --job-name=exi-fd-train-$arm cluster/jean_zay/direction1_gpu.slurm IXI-simp2 $run --split train --patients $TRAIN --node-thresholds $GRID --out $OUT/$arm/train & pids+=($!); }
done
for p in "${pids[@]}"; do wait $p; done
echo "=== $(date -Is) step 3: operating points"
pids=()
for arm in $ARMS; do
  nv=$(ls $OUT/$arm/val/*.pkl 2>/dev/null | wc -l); nt=$(ls $OUT/$arm/train/*.pkl 2>/dev/null | wc -l)
  echo "$arm decoded: val $nv / 26, train $nt / 24"
  if [ "$nv" -ne 26 ] || [ "$nt" -ne 24 ]; then echo "STOP arm $arm: decode incomplete"; continue; fi
  [ -f $E/select_fd_${arm}_ixi_20261203.json ] && continue
  sbatch $W $CPU --ntasks=1 --cpus-per-task=40 --hint=nomultithread --time=01:45:00 --job-name=exi-select-$arm cluster/jean_zay/stitch_select_cpu.slurm \
    --arm d1_traced --name fd_ft_$arm --entry IXI-simp2 --train $OUT/$arm/train --val $OUT/$arm/val --ref-rows $REF --train-patients $TRAIN \
    --current 0.35 0.85 --node-grid $GRID --vs $VS --out $E/select_fd_${arm}_ixi_20261203.json & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
echo "=== $(date -Is) step 4: diagnostics at the chosen points"
pids=()
for arm in $ARMS; do
  J=$E/select_fd_${arm}_ixi_20261203.json
  [ -f $J ] || { echo "STOP arm $arm: no selection"; continue; }
  read NT ET < <(python3 -c "import json; c = json.load(open('$J'))['chosen']; print(c[0], c[1])")
  echo "$arm chosen node $NT edge $ET"
  A="--entry IXI-simp2 --patients $VALP --node-t $NT --edge-t $ET --d1 $OUT/$arm/val"
  [ -f $E/d1_node_errors_${arm}_ixi_20261203.json ] || { sbatch $W $CPU --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=00:30:00 --job-name=exi-errors-$arm --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/d1_node_errors_20261203.py $A --out $E/d1_node_errors_${arm}_ixi_20261203.json" & pids+=($!); }
  [ -f $E/d1_terminal_headroom_${arm}_ixi_20261203.json ] || { sbatch $W $CPU --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=00:30:00 --job-name=exi-headroom-$arm --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/d1_terminal_headroom_20261203.py $A --out $E/d1_terminal_headroom_${arm}_ixi_20261203.json" & pids+=($!); }
done
for p in "${pids[@]}"; do wait $p; done
echo "=== $(date -Is) step 5: paired comparisons"
sbatch $W $CPU --ntasks=1 --cpus-per-task=2 --time=00:15:00 --job-name=exi-paired --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY - <<'PYEOF'
import json, os, sys
sys.path[:0] = ['.', 'scripts']
import stitch_select_20261202 as M
E = '$E'
sel = {x: json.load(open(f'{E}/select_fd_{x}_ixi_20261203.json')) for x in ('ctl', 'noexit', 'ctl1126') if os.path.exists(f'{E}/select_fd_{x}_ixi_20261203.json')}
out = dict(chosen={k: v['chosen'] for k, v in sel.items()}, comparisons={})
for a, b in (('noexit', 'ctl'), ('ctl', 'ctl1126'), ('noexit', 'ctl1126')):
    if a in sel and b in sel:
        assert sorted(sel[a]['per_volume']) == sorted(sel[b]['per_volume'])
        per = {p: {a: sel[a]['per_volume'][p]['arm'], b: sel[b]['per_volume'][p]['arm']} for p in sel[a]['per_volume']}
        n = len(per)
        out['comparisons'][f'{a}-{b}'] = dict(pooled={k: M.summary(per, k, range(n)) for k in (a, b)}, paired=M.paired(per, a, b))
        print(f'== {a} - {b}')
        for k, d in out['comparisons'][f'{a}-{b}']['paired'].items():
            print(' ', k, round(d['point'], 4), [round(x, 4) for x in d['ci95']], d['higher'])
json.dump(out, open(f'{E}/paired_arms_ixi_20261203.json', 'w'), indent=1, default=float)
PYEOF"
echo "=== $(date -Is) done"
ls -la $E/*.json 2>/dev/null
