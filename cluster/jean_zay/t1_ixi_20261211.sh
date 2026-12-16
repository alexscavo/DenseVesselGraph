#!/usr/bin/env bash
# T1 isotropic-resampling experiment on IXI (11 Dec 2026): native_sig vs iso_sig (0.46875^3 mm),
# both with --sigma-radius-scale 0.5 + joint radius head (--radius-controls 6 --radius-weight 1.0),
# single-stream unet_wide, seed 364505, 60k + 7.5k updates. Also decodes existing IXI r1209 joint-radius
# model so we directly measure --sigma-radius-scale 0.5 on IXI (native_sig - r1209).
#
# usage (repo root):
#   t1_ixi_20261211.sh smoke             iso_sig, 200+200 updates, 1 val vol decode (--check --save-radius)
#   t1_ixi_20261211.sh full              native_sig + iso_sig (stage 1 -> stage 2 -> decode) + r1209 decode + t1-eval CPU job
#   t1_ixi_20261211.sh eval J1 J2 [J3]   submit only the t1-eval CPU job after decode job IDs
# walltimes: T1 / T2 / T3 override (set from the smoke's measured time x 1.3).
set -euo pipefail
cd "$(dirname "$0")/../.."

O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
DEC="$SCRATCH/experiments/gnbm/t1_ixi_20261211/decode"
W=experiments/t1_ixi_20261211; L=$W/logs; mkdir -p "$L"
I=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI
NAT_SRC="$I/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original_trainval_restored_20261209"
ISO_SRC="$I/sources_iso0469_20261211"

arm_entry() { case "$1" in native_sig) echo "IXI-t1-native" ;; iso_sig) echo "IXI-t1-iso0469" ;; *) echo "unknown arm $1" >&2; exit 2 ;; esac; }
arm_src()   { case "$1" in native_sig) echo "$NAT_SRC" ;; iso_sig) echo "$ISO_SRC" ;; *) echo "unknown arm $1" >&2; exit 2 ;; esac; }

submit_eval() {
  local dep="$1"
  local ev
  ev=$(sbatch --parsable --job-name=t1-eval --dependency=afterok:$dep --account=vnc@cpu --partition=cpu_p1 \
        --ntasks=1 --cpus-per-task=20 --hint=nomultithread --time=01:30:00 \
        --output=$L/%x-%j.out --error=$L/%x-%j.err --wrap 'set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p $SCRATCH/tmp/t1e-$SLURM_JOB_ID; export TMPDIR=$SCRATCH/tmp/t1e-$SLURM_JOB_ID
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
$PY -u scripts/t1_ixi_eval_20261211.py --dec '"$DEC"' --out '"$W"'/t1_ixi_eval_20261211.json --topbrain-dec '"$DEC"'/topbrain_iso_sig')
  echo "$(date -Is) eval: $ev (afterok:$dep)" | tee -a "$W/jobs.txt"
  echo "eval job: $ev"
}

case "${1:?smoke|full|eval}" in
  smoke)
    arms="iso_sig"; tag=_smoke
    s1x=(--updates 200 --eval-every 100 --eval-at-start --smoke)
    s2x=(--smoke --updates 200 --eval-every 100)
    t1=${T1:-00:30:00}; t2=${T2:-00:40:00}; t3=${T3:-00:25:00}
    dmode=smoke; DEC="${DEC}_smoke"
    ;;
  full)
    arms="native_sig iso_sig"; tag=
    s1x=(--updates 60000 --eval-every 10000)
    s2x=()
    t1=${T1:?set T1 from the smoke}; t2=${T2:?set T2 from the smoke}; t3=${T3:?set T3 from the smoke}
    dmode=full
    ;;
  eval)
    shift; [ $# -ge 2 ] || { echo "eval needs decode job ids" >&2; exit 2; }
    dep=$(IFS=:; echo "$*")
    submit_eval "$dep"
    exit 0
    ;;
  *) echo "usage: smoke|full|eval" >&2; exit 2 ;;
esac

for arm in $arms; do
  E=$(arm_entry "$arm")
  python3 -c "import json,sys; sys.exit(0 if '$E' in json.load(open('experiments/multidataset_continuous/plan.json'))['datasets'] else 1)" \
    || { echo "plan entry $E missing: run t1_ixi_cache_cpu.slurm first" >&2; exit 3; }
  s1="spline6_unet_wide_t1_${arm}${tag}_r1211"; s2="traced_unet_wide_t1_${arm}${tag}_r1211"
  for r in "$O/$E/$s1" "$O/$E/$s2" "$DEC/$arm"; do
    [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }
  done
done

decs=()
s1s=(); s2s=()
for arm in $arms; do
  E=$(arm_entry "$arm"); SRC=$(arm_src "$arm")
  s1="spline6_unet_wide_t1_${arm}${tag}_r1211"; s2="traced_unet_wide_t1_${arm}${tag}_r1211"
  j1=$(sbatch --parsable --job-name="t1s1-$arm$tag" --time=$t1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
        --seed 364505 --sigma-radius-scale 0.5 --run-name "$s1" "${s1x[@]}")
  j2=$(sbatch --parsable --job-name="t1s2-$arm$tag" --time=$t2 --dependency=afterok:$j1 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" --radius-controls 6 --radius-weight 1.0 \
        --sigma-radius-scale 0.5 "${s2x[@]}")
  j3=$(sbatch --parsable --job-name="t1dec-$arm$tag" --time=$t3 --dependency=afterok:$j2 --output=$L/%x-%j.out --error=$L/%x-%j.err \
        cluster/jean_zay/t1_ixi_decode_gpu.slurm "$E" "$s2" "$arm" "$SRC" "$DEC" "$dmode")
  s1s+=("$j1"); s2s+=("$j2"); decs+=("$j3")
  echo "$(date -Is) $1 $arm: stage1 $j1 ($E/$s1) -> stage2 $j2 ($E/$s2) -> decode $j3 ($DEC/$arm)" | tee -a "$W/jobs.txt"
done

if [ "$1" = full ]; then
  # Also decode existing IXI-simp2-radius joint-radius model r1209 for native_sig - r1209 contrast
  if [ -d "$O/IXI-simp2-radius/traced_unet_wide_long_radius_r1209" ] && [ ! -e "$DEC/r1209" ]; then
    jr=$(sbatch --parsable --job-name="t1dec-r1209" --time=$t3 --output=$L/%x-%j.out --error=$L/%x-%j.err \
          cluster/jean_zay/t1_ixi_decode_gpu.slurm "IXI-simp2-radius" "traced_unet_wide_long_radius_r1209" "r1209" "$NAT_SRC" "$DEC" "full")
    decs+=("$jr")
    echo "$(date -Is) full r1209: decode $jr ($DEC/r1209)" | tee -a "$W/jobs.txt"
  fi
  dep=$(IFS=:; echo "${decs[*]}")
  submit_eval "$dep"
fi

echo "s1: ${s1s[*]} | s2: ${s2s[*]} | dec: ${decs[*]}"
