#!/usr/bin/env bash
# Thick-vessel pilot (7 Dec 2026; docs/research/parse_dvg_20261128.md "Thick vessels", pre-registered). Fine-tunes of the
# frozen PARSE model with the established recipe (as submit_graph_offsets_20261203.sh): stage 1 from
# spline6_unet_wide_long_r1128 (6,000 updates, lr 3e-4, sigma 1.5, nms 3) -> stage 2 (pu_stage2_20261126.slurm, 7,500
# updates) -> fuse-and-decode of the 15 gate volumes (held-out training patients, node threshold 0.20) -> gate readout.
# usage: thick_pilot_train_20261207.sh smoke   (arm thicksig only, 200 updates per stage, no decode)
#        thick_pilot_train_20261207.sh full    (arms ctl, thick, thicksig; then decode + gate; ends with sbatch --wait)
set -euo pipefail
cd "$(dirname "$0")/../.."
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
DEC="$SCRATCH/experiments/gnbm/stitching_20261112/thick_pilot_20261207"
W=experiments/thick_pilot_20261207; L=$W/logs; mkdir -p "$L"
init="$O/PARSE-simp2/spline6_unet_wide_long_r1128/model.pt"
[ -f "$init" ] || { echo "missing $init" >&2; exit 3; }
GATE=$(python3 -c "import json; print(' '.join(json.load(open('$W/select.json'))['gate_patients']))")
case "$1" in
  smoke) arms="thicksig"; u=200; e=100; t1=00:30:00; t2=00:50:00; tag=_smoke; sm=(--smoke); s2x=(--updates 200 --eval-every 100) ;;
  full)  arms="ctl thick thicksig"; u=6000; e=1500; t1=00:35:00; t2=01:30:00; tag=; sm=(); s2x=() ;;
  *) echo "unknown: $1" >&2; exit 2 ;;
esac
dec_jobs=()
for arm in $arms; do
  case "$arm" in
    ctl) entry=PARSE-thickpilot-ctl; fl=() ;;
    thick) entry=PARSE-thickpilot-thick; fl=() ;;
    thicksig) entry=PARSE-thickpilot-thick; fl=(--sigma-radius-scale 0.5) ;;
  esac
  s1="spline6_unet_wide_tp_${arm}${tag}_r1207"; s2="traced_unet_wide_tp_${arm}${tag}_r1207"
  for r in "$O/$entry/$s1" "$O/$entry/$s2" "$O/PARSE-simp2/$s2"; do [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }; done
  j1=$(sbatch --parsable --job-name="tp1-$arm$tag" --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/dense_graph.slurm "$entry" --init-from "$init" --sigma 1.5 --nms 3 \
        --updates "$u" --batch 8 --lr 3e-4 --warmup-gt 0 --run-name "$s1" --eval-every "$e" --eval-at-start "${sm[@]}" "${fl[@]}")
  j2=$(sbatch --parsable --job-name="tp2-$arm$tag" --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/pu_stage2_20261126.slurm "$entry" "$s1" "$s2" "${sm[@]}" "${fl[@]}" "${s2x[@]}")
  echo "$arm ($entry): stage1 $j1 -> $O/$entry/$s1 | stage2 $j2 -> $O/$entry/$s2"
  if [ "$1" = full ]; then
    # the decoder lists patients from PARSE-simp2 (gate patients are its training patients): expose the run there
    ln -s "$O/$entry/$s2" "$O/PARSE-simp2/$s2"
    j3=$(sbatch --parsable --job-name="tp3-$arm" --time=00:45:00 --dependency=afterok:$j2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 "$s2" --split train --patients $GATE --node-thresholds 0.2 --out "$DEC/$arm")
    echo "  decode $j3 -> $DEC/$arm"; dec_jobs+=($j3)
  fi
done
if [ "$1" = full ]; then
  dep=$(IFS=:; echo "${dec_jobs[*]}")
  g=$(sbatch --parsable --job-name=tp-gate --dependency=afterok:$dep --account=vnc@cpu --partition=prepost,cpu_p1 --ntasks=1 --cpus-per-task=8 \
        --hint=nomultithread --time=00:40:00 --output=$L/%x-%j.out --error=$L/%x-%j.err --wrap 'set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p $SCRATCH/tmp/tpg-$SLURM_JOB_ID; export TMPDIR=$SCRATCH/tmp/tpg-$SLURM_JOB_ID
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
D='"$DEC"'
$PY -u scripts/thick_pilot_gate_20261207.py --select experiments/thick_pilot_20261207/select.json --arm ctl=$D/ctl --arm thick=$D/thick --arm thicksig=$D/thicksig --out experiments/thick_pilot_20261207/gate_20261207.json')
  echo "gate $g"
  sbatch --wait --dependency=afterany:$g --kill-on-invalid-dep=no --account=vnc@cpu --partition=prepost --time=00:01:00 --ntasks=1 --cpus-per-task=1 \
         --job-name=tp-wait --output=/dev/null --wrap=true >/dev/null
  sacct -X --name=tp1-ctl,tp1-thick,tp1-thicksig,tp2-ctl,tp2-thick,tp2-thicksig,tp3-ctl,tp3-thick,tp3-thicksig,tp-gate -S today --format=JobID,JobName%14,Elapsed,State
  grep -E "GATE|^ctl|^thick" $L/tp-gate-$g.out || true
fi
