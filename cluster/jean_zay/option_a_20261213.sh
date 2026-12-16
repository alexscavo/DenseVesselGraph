#!/usr/bin/env bash
# Option A locked within-dataset recipe across the 4 newly onboarded datasets (13 Dec 2026):
#   - TopBrainCTA-iso0484
#   - TopBrainMRA-iso0332
#   - BRAVA-simp2-radius
#   - SyntheticMRI-simp2-radius
#
# Locked recipe (matching IXI-t1-iso0469 / PARSE-t2pilot sig, single-scale 1.0x, no T3, no --intensity-aug):
#   Stage 1: dense_graph.slurm --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000
#            --sigma 1.5 --nms 3 --seed 364505 --sigma-radius-scale 0.5 --updates 60000 --eval-every 10000
#   Stage 2: pu_stage2_20261126.slurm (7.5k updates, lr 3e-4, warmup-gt 0, eval every 1500,
#            then --evaluate-only --flip-average --flip-average-edges --nms 5)
#            with --radius-controls 6 --radius-weight 1.0 --sigma-radius-scale 0.5
#   Decode:  option_a_decode_gpu.slurm (direction1_volume_decode_20261202.py --save-radius --bidirectional-edges)
#   Eval:    option_a_eval_20261213.py (argmax Edge F1 on train_sel, eval on val only)
#
# OPTIONAL, not essential (kept 15 Dec 2026, user: "keep it, but flag it as optional"):
#   --centreline-loss tversky_ds on stage 1 (stage 2 inherits it): BCE + Tversky with deep supervision on the centreline
#   channel, rescaled online by NormMatch. Single seed: IXI and PARSE "better", by +1-2 points; training time +2-9%,
#   no inference cost. Not wired into this launcher; the default (BCE) is the locked recipe.
#   See docs/research/end_fixes_20261215.md.
#
# usage (repo root):
#   option_a_20261213.sh smoke [entry ...]
#   option_a_20261213.sh full  [walltime overrides via T1_<TAG> T2_<TAG> T3_<TAG>]
#   option_a_20261213.sh eval  J1 J2 J3 J4
set -euo pipefail
cd "$(dirname "$0")/../.."

O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
W="experiments/option_a_20261213"
L="$W/logs"
mkdir -p "$L"

ALL_ENTRIES=(TopBrainCTA-iso0484 TopBrainMRA-iso0332 BRAVA-simp2-radius SyntheticMRI-simp2-radius)

short_tag() {
  case "$1" in
    TopBrainCTA-iso0484) echo "tbct" ;;
    TopBrainMRA-iso0332) echo "tbmr" ;;
    BRAVA-simp2-radius) echo "brava" ;;
    SyntheticMRI-simp2-radius) echo "syn" ;;
    *) echo "unknown entry $1" >&2; exit 2 ;;
  esac
}

submit_eval() {
  local dep="$1"
  local ev
  ev=$(sbatch --parsable --job-name=optA-eval --dependency="afterok:$dep" --account=vnc@cpu --partition=cpu_p1 \
        --ntasks=1 --cpus-per-task=20 --hint=nomultithread --time=02:00:00 \
        --output="$L/%x-%j.out" --error="$L/%x-%j.err" --wrap 'set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p "$SCRATCH/tmp/optAe-$SLURM_JOB_ID"; export TMPDIR="$SCRATCH/tmp/optAe-$SLURM_JOB_ID"
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
$PY -u scripts/option_a_eval_20261213.py --dec '"$SCRATCH"'/experiments/gnbm/option_a_20261213/decode --out '"$W"'/option_a_eval_20261213.json')
  echo "$(date -Is) eval: $ev (afterok:$dep)" | tee -a "$W/jobs.txt"
  echo "eval job: $ev"
}

cmd="${1:?smoke|full|eval}"
shift || true

if [ "$cmd" = eval ]; then
  [ $# -ge 1 ] || { echo "eval needs decode job ids" >&2; exit 2; }
  dep=$(IFS=:; echo "$*")
  submit_eval "$dep"
  exit 0
fi

entries=("$@")
if [ ${#entries[@]} -eq 0 ]; then
  entries=("${ALL_ENTRIES[@]}")
fi

case "$cmd" in
  smoke)
    tag=_smoke
    s1x=(--updates 200 --eval-every 100 --eval-at-start --smoke)
    s2x=(--smoke --updates 200 --eval-every 100)
    DEC="$SCRATCH/experiments/gnbm/option_a_20261213/decode_smoke"
    ;;
  full)
    tag=
    s1x=(--updates 60000 --eval-every 10000)
    s2x=()
    DEC="$SCRATCH/experiments/gnbm/option_a_20261213/decode"
    ;;
  *)
    echo "usage: smoke|full|eval" >&2; exit 2 ;;
esac

for E in "${entries[@]}"; do
  python3 -c "import json,sys; sys.exit(0 if '$E' in json.load(open('experiments/multidataset_continuous/plan.json'))['datasets'] else 1)" \
    || { echo "plan entry $E missing" >&2; exit 3; }
  s1="spline6_unet_wide_optA${tag}_r1213"
  s2="traced_unet_wide_optA${tag}_r1213"
  for r in "$O/$E/$s1" "$O/$E/$s2" "$DEC/$E"; do
    [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }
  done
done

# Optional SyntheticMRI staging dependency if sources_tv_20261213/READY does not yet exist
SYN_DEP="${SYN_STAGE_JOB:+--dependency=afterok:$SYN_STAGE_JOB}"
if [ -z "$SYN_DEP" ] && [ ! -f /lustre/fsn1/projects/rech/vnc/upz25mj/datasets/syntheticMRI/sources_tv_20261213/READY ]; then
  for E in "${entries[@]}"; do
    if [ "$E" = "SyntheticMRI-simp2-radius" ]; then
      sj=$(sbatch --parsable cluster/jean_zay/option_a_stage_synth_prepost.slurm)
      SYN_DEP="--dependency=afterok:$sj"
      echo "$(date -Is) stage_synth: $sj" | tee -a "$W/jobs.txt"
    fi
  done
fi

decs=()
s1s=(); s2s=()
for E in "${entries[@]}"; do
  sh=$(short_tag "$E")
  SH=$(echo "$sh" | tr 'a-z' 'A-Z')
  if [ "$cmd" = smoke ]; then
    t1=${T1:-00:30:00}; t2=${T2:-00:40:00}; t3=${T3:-00:25:00}
  else
    v1="T1_${SH}"; v2="T2_${SH}"; v3="T3_${SH}"
    t1=${!v1:?set $v1 from smoke}; t2=${!v2:?set $v2 from smoke}; t3=${!v3:?set $v3 from smoke}
  fi

  s1="spline6_unet_wide_optA${tag}_r1213"
  s2="traced_unet_wide_optA${tag}_r1213"

  j1=$(sbatch --parsable --job-name="oAs1-${sh}${tag}" --time="$t1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/dense_graph.slurm "$E" --backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 \
        --seed 364505 --sigma-radius-scale 0.5 --run-name "$s1" "${s1x[@]}")
  j2=$(sbatch --parsable --job-name="oAs2-${sh}${tag}" --time="$t2" --dependency="afterok:$j1" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/pu_stage2_20261126.slurm "$E" "$s1" "$s2" --radius-controls 6 --radius-weight 1.0 \
        --sigma-radius-scale 0.5 "${s2x[@]}")
  dec_dep="afterok:$j2"
  if [ "$E" = "SyntheticMRI-simp2-radius" ] && [ -n "${SYN_DEP:-}" ]; then
    sj_id="${SYN_DEP#--dependency=afterok:}"
    dec_dep="afterok:$j2:$sj_id"
  fi
  j3=$(sbatch --parsable --job-name="oAdec-${sh}${tag}" --time="$t3" --dependency="$dec_dep" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/option_a_decode_gpu.slurm "$E" "$s2" "$DEC" "$cmd")

  s1s+=("$j1"); s2s+=("$j2"); decs+=("$j3")
  echo "$(date -Is) $cmd $E: stage1 $j1 ($E/$s1) -> stage2 $j2 ($E/$s2) -> decode $j3 ($DEC/$E)" | tee -a "$W/jobs.txt"
done

if [ "$cmd" = full ]; then
  dep=$(IFS=:; echo "${decs[*]}")
  submit_eval "$dep"
fi

echo "s1: ${s1s[*]} | s2: ${s2s[*]} | dec: ${decs[*]}"
