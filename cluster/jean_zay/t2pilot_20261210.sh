#!/usr/bin/env bash
# T2 context stream x radius-scaled node target, 2 x 2 pilot (10 Dec 2026; pre-registered in
# docs/research/scale_normalisation_20261209.md, "T2 + thick-vessel follow-up: 2 x 2 pilot"). All arms FROM SCRATCH with the
# frozen PARSE recipe on PARSE-t2pilot (non-gate training patches; scripts/context_stream_20261210.py cache), same seed:
#   stage 1 as spline6_unet_wide_long_r1128 (dense_graph.slurm: unet_wide, 60k updates, batch 8, lr 1e-3, warm-up GT 2000,
#           sigma 1.5, nms 3, eval every 10k);
#   stage 2 as traced_unet_wide_long_r1128 (pu_stage2_20261126.slurm: 7.5k updates, lr 3e-4, warm-up GT 0, then the adopted
#           patch decoding) + the joint radius head (--radius-controls 6 --radius-weight 1.0) in EVERY arm;
#   arms   ctl (no context, sigma 1.5) | sig (--sigma-radius-scale 0.5, both stages) | ctx (--context-stream) | ctxsig (both);
#   then   t2pilot_decode_gpu.slurm (fuse-and-decode of 8 validation + 15 gate volumes, joint radius head on validation patches);
#   gate   scripts/t2pilot_gate_20261210.py (thresholds per arm on validation, contrasts on the gate volumes).
# usage (repo root): t2pilot_20261210.sh smoke            ctxsig, 200 updates per stage, one validation volume decoded (--check)
#                    t2pilot_20261210.sh full             4 arms: stage 1 -> stage 2 -> decode (afterok chains of 3)
#                    t2pilot_20261210.sh gate J1 J2 J3 J4 the readout after the 4 decode jobs (afterok), waits (sbatch --wait)
# walltimes: T1 / T2 / T3 override (set from the smoke's measured time per update x 1.3).
set -euo pipefail
cd "$(dirname "$0")/../.."
E=PARSE-t2pilot
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
DEC="$SCRATCH/experiments/gnbm/t2pilot_20261210/decode"
W=experiments/t2pilot_20261210; L=$W/logs; mkdir -p "$L"
flags() { case "$1" in ctl) echo "" ;; sig) echo "--sigma-radius-scale 0.5" ;; ctx) echo "--context-stream" ;;
                       ctxsig) echo "--sigma-radius-scale 0.5 --context-stream" ;; *) echo "unknown arm $1" >&2; exit 2 ;; esac; }
case "${1:?smoke|full|gate}" in
  smoke) arms="ctxsig"; tag=_smoke; s1x=(--updates 200 --eval-every 100 --eval-at-start --smoke); s2x=(--smoke --updates 200 --eval-every 100)
         t1=${T1:-00:40:00}; t2=${T2:-00:50:00}; t3=${T3:-00:30:00}; dmode=smoke; DEC="${DEC}_smoke" ;;
  full)  arms="ctl sig ctx ctxsig"; tag=; s1x=(--updates 60000 --eval-every 10000); s2x=()
         t1=${T1:?set T1 from the smoke}; t2=${T2:?set T2 from the smoke}; t3=${T3:?set T3 from the smoke}; dmode=full ;;
  gate)  shift; [ $# -eq 4 ] || { echo "gate needs the 4 decode job ids" >&2; exit 2; }
         dep=$(IFS=:; echo "$*")
         g=$(sbatch --parsable --job-name=t2-gate --dependency=afterok:$dep --account=vnc@cpu --partition=cpu_p1 --ntasks=1 --cpus-per-task=20 \
               --hint=nomultithread --time=01:00:00 --output=$L/%x-%j.out --error=$L/%x-%j.err --wrap 'set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p $SCRATCH/tmp/t2g-$SLURM_JOB_ID; export TMPDIR=$SCRATCH/tmp/t2g-$SLURM_JOB_ID
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
$PY -u scripts/t2pilot_gate_20261210.py --dec '"$DEC"' --out experiments/t2pilot_20261210/gate_t2pilot.json')
         echo "gate $g (after decodes $dep)" | tee -a $W/jobs.txt
         sbatch --wait --dependency=afterany:$g --kill-on-invalid-dep=no --account=vnc@cpu --partition=prepost --time=00:01:00 --ntasks=1 \
                --cpus-per-task=1 --job-name=t2-wait --output=/dev/null --wrap=true >/dev/null || true
         sacct -X -j "$g" --format=JobID,JobName%14,Elapsed,State
         grep -E "CHOSEN|GATE|@ " $L/t2-gate-$g.out || true
         exit 0 ;;
  *) echo "smoke|full|gate" >&2; exit 2 ;;
esac
python3 -c "import json,sys; sys.exit(0 if '$E' in json.load(open('experiments/multidataset_continuous/plan.json'))['datasets'] else 1)" \
  || { echo "plan entry $E missing: build the cache first (t2pilot_cache_cpu.slurm full)" >&2; exit 3; }
for arm in $arms; do
  s1="spline6_unet_wide_t2_${arm}${tag}_r1210"; s2="traced_unet_wide_t2_${arm}${tag}_r1210"
  for r in "$O/$E/$s1" "$O/$E/$s2" "$O/PARSE-simp2/$s2" "$DEC/$arm"; do [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }; done
done
decs=()
for arm in $arms; do
  s1="spline6_unet_wide_t2_${arm}${tag}_r1210"; s2="traced_unet_wide_t2_${arm}${tag}_r1210"
  read -r -a fl <<< "$(flags "$arm")"
  j1=$(sbatch --parsable --job-name="t2s1-$arm$tag" --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
        --seed 364505 --run-name "$s1" "${s1x[@]}" "${fl[@]}")
  j2=$(sbatch --parsable --job-name="t2s2-$arm$tag" --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" --radius-controls 6 --radius-weight 1.0 "${s2x[@]}" "${fl[@]}")
  ln -s "$O/$E/$s2" "$O/PARSE-simp2/$s2"  # the decoder lists patients from PARSE-simp2 (gate patients are its training patients)
  j3=$(sbatch --parsable --job-name="t2dec-$arm$tag" --time=$t3 --dependency=afterok:$j2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/t2pilot_decode_gpu.slurm "$s2" "$arm" "$DEC" "$dmode")
  decs+=("$j3")
  echo "$(date -Is) $1 $arm: stage 1 $j1 ($E/$s1) -> stage 2 $j2 ($E/$s2) -> decode $j3 ($DEC/$arm)" | tee -a $W/jobs.txt
done
echo "decode jobs: ${decs[*]}"
