#!/usr/bin/env bash
# Stage-1 architecture ablations on IXI-t1-iso0469 (14 Dec 2026; docs/research/stage1_ablations_20261214.md).
# Control = the T1 iso_sig runs (spline6_unet_wide_t1_iso_sig_r1211 -> traced_unet_wide_t1_iso_sig_r1211), same seed.
# Every arm: unet_wide, seed 364505, --sigma-radius-scale 0.5, stage 1 60k updates lr 1e-3 (warm-up 2,000 GT-node updates),
# stage 2 7.5k updates lr 3e-4 with the joint radius head (--radius-controls 6 --radius-weight 1.0), same decode.
#   A1 traced stage 1: dense_graph_traced_20261030.py from scratch, --warmup-knn-only (16-NN chords in the warm-up, then
#      traced + 16-NN fallback), fixed24 head + compression 0.5 (trainer defaults), no radius head; then normal stage 2.
#   A2 K24 stage 1 carried: dense_graph_20261030.py --interior 22; stage 2 --warm-start-carry-heads (heads.22 and
#      edge_head.0 loaded from stage 1, zero arc-length column).
#   A3 no geometry head in stage 1: dense_graph_20261030.py --mode chord (no geometry loss); normal stage 2.
#   A4 stage 2 traced-only: the control's stage-1 model, stage 2 with --no-knn-fallback (decoded traced-only too).
#   control: re-decoded with the current decoder and the same settings (decode/control).
# usage (repo root):
#   stage1_ablations_20261214.sh smoke [arm ...]        200-300 updates per stage + 1-volume --check decode
#   stage1_ablations_20261214.sh full  [arm ...]        walltimes from the smoke: T1_<ARM> T2_<ARM> T3 (env)
#   stage1_ablations_20261214.sh eval DEPS              CPU eval afterok:DEPS (colon-separated decode job ids)
set -euo pipefail
cd "$(dirname "$0")/../.."

E=IXI-t1-iso0469
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
CTRL_S1=spline6_unet_wide_t1_iso_sig_r1211
CTRL_S2=traced_unet_wide_t1_iso_sig_r1211
W=experiments/stage1_ablations_20261214
L="$W/logs"
mkdir -p "$L"
COMMON=(--backbone unet_wide --batch 8 --lr 1e-3 --warmup-gt 2000 --sigma 1.5 --nms 3 --seed 364505 --sigma-radius-scale 0.5)
S2ARGS=(--radius-controls 6 --radius-weight 1.0 --sigma-radius-scale 0.5)

cmd="${1:?smoke|full|eval}"; shift || true

submit_eval() {
  local dep="$1" D="$SCRATCH/experiments/gnbm/stage1_ablations_20261214/decode" ev
  ev=$(sbatch --parsable --job-name=s1abl-eval --dependency="afterok:$dep" --account=vnc@cpu --partition=cpu_p1 \
        --ntasks=1 --cpus-per-task=20 --hint=nomultithread --time=01:00:00 \
        --output="$L/%x-%j.out" --error="$L/%x-%j.err" --wrap 'set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p "$SCRATCH/tmp/s1ablE-$SLURM_JOB_ID"; export TMPDIR="$SCRATCH/tmp/s1ablE-$SLURM_JOB_ID"
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
R='"$O/$E"'; D='"$D"'
$PY -u scripts/stage1_ablations_eval_20261214.py --control control \
  --arm control=$D/control:$R/'"$CTRL_S1"':$R/'"$CTRL_S2"' \
  --arm A1=$D/A1:$R/traced_s1_unet_wide_A1_r1214:$R/traced_unet_wide_A1_r1214 \
  --arm A2=$D/A2:$R/spline22_unet_wide_A2_r1214:$R/traced_unet_wide_A2_r1214 \
  --arm A3=$D/A3:$R/chord_unet_wide_A3_r1214:$R/traced_unet_wide_A3_r1214 \
  --arm A4=$D/A4:$R/'"$CTRL_S1"':$R/traced_unet_wide_A4_r1214 \
  --out '"$W"'/stage1_ablations_eval_20261214.json')
  echo "$(date -Is) eval: $ev (afterok:$dep)" | tee -a "$W/jobs.txt"
}

if [ "$cmd" = eval ]; then submit_eval "${1:?decode job ids}"; exit 0; fi

case "$cmd" in
  smoke) tag=_smoke; s1x=(--updates 200 --eval-every 100 --smoke); s2x=(--smoke --updates 200 --eval-every 100)
         a1x=(--updates 300 --warmup-gt 100 --eval-every 150 --smoke)
         DEC="$SCRATCH/experiments/gnbm/stage1_ablations_20261214/decode_smoke" ;;
  full)  tag=; s1x=(--updates 60000 --eval-every 10000); s2x=(); a1x=(--updates 60000 --eval-every 10000)
         DEC="$SCRATCH/experiments/gnbm/stage1_ablations_20261214/decode" ;;
  *) echo "usage: smoke|full|eval" >&2; exit 2 ;;
esac
arms=("$@"); [ ${#arms[@]} -eq 0 ] && arms=(A1 A2 A3 A4 control)

wt() {  # walltime of a stage: smoke defaults, full from the environment (measured in the smoke x 1.3)
  local v="$1_$2" d="$3"
  if [ "$cmd" = smoke ]; then echo "$d"; else echo "${!v:?set $v from the smoke}"; fi
}

decs=()
for arm in "${arms[@]}"; do
  case "$arm" in
    A1) s1="traced_s1_unet_wide_A1${tag}_r1214" ;;
    A2) s1="spline22_unet_wide_A2${tag}_r1214" ;;
    A3) s1="chord_unet_wide_A3${tag}_r1214" ;;
    A4|control) s1="$CTRL_S1" ;;
    *) echo "unknown arm $arm" >&2; exit 2 ;;
  esac
  s2="traced_unet_wide_${arm}${tag}_r1214"; [ "$arm" = control ] && s2="$CTRL_S2"
  dec="$DEC/$arm"
  for r in "$dec" $( [ "$arm" != control ] && echo "$O/$E/$s2" ) $( case "$arm" in A1|A2|A3) echo "$O/$E/$s1" ;; esac ); do
    [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }
  done
  j1=; j2=
  case "$arm" in
    A1) j1=$(sbatch --parsable --job-name="s1abl-A1s1$tag" --time="$(wt T1 A1 00:45:00)" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
               cluster/jean_zay/dense_graph_traced.slurm "$E" "${COMMON[@]}" --warmup-knn-only --run-name "$s1" "${a1x[@]}") ;;
    A2) j1=$(sbatch --parsable --job-name="s1abl-A2s1$tag" --time="$(wt T1 A2 00:30:00)" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
               cluster/jean_zay/dense_graph.slurm "$E" "${COMMON[@]}" --interior 22 --run-name "$s1" "${s1x[@]}") ;;
    A3) j1=$(sbatch --parsable --job-name="s1abl-A3s1$tag" --time="$(wt T1 A3 00:30:00)" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
               cluster/jean_zay/dense_graph.slurm "$E" "${COMMON[@]}" --mode chord --run-name "$s1" "${s1x[@]}") ;;
  esac
  dep=(); [ -n "$j1" ] && dep=(--dependency="afterok:$j1")
  case "$arm" in
    A1|A3) j2=$(sbatch --parsable --job-name="s1abl-${arm}s2$tag" --time="$(wt T2 "$arm" 00:40:00)" "${dep[@]}" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
                  cluster/jean_zay/stage1_ablations_stage2_gpu.slurm "$E" "$O/$E/$s1/model.pt" "$s2" "${S2ARGS[@]}" "${s2x[@]}") ;;
    A2) j2=$(sbatch --parsable --job-name="s1abl-A2s2$tag" --time="$(wt T2 A2 00:40:00)" "${dep[@]}" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
               cluster/jean_zay/stage1_ablations_stage2_gpu.slurm "$E" "$O/$E/$s1/model.pt" "$s2" "${S2ARGS[@]}" --warm-start-carry-heads "${s2x[@]}") ;;
    A4) j2=$(EVAL_EXTRA=--no-knn-fallback sbatch --parsable --job-name="s1abl-A4s2$tag" --time="$(wt T2 A4 00:40:00)" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
               cluster/jean_zay/stage1_ablations_stage2_gpu.slurm "$E" "$O/$E/$s1/model.pt" "$s2" "${S2ARGS[@]}" --no-knn-fallback "${s2x[@]}") ;;
  esac
  dep=(); [ -n "$j2" ] && dep=(--dependency="afterok:$j2")
  j3=$(sbatch --parsable --job-name="s1abl-${arm}dec$tag" --time="$(wt T3 "$arm" 00:25:00)" "${dep[@]}" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/stage1_ablations_decode_gpu.slurm "$s2" "$dec" "$cmd")
  decs+=("$j3")
  echo "$(date -Is) $cmd $arm: stage1 ${j1:-none ($s1 exists)} ($E/$s1) -> stage2 ${j2:-none} ($E/$s2) -> decode $j3 ($dec) [afterok chain]" | tee -a "$W/jobs.txt"
done
if [ "$cmd" = full ]; then submit_eval "$(IFS=:; echo "${decs[*]}")"; fi
echo "decodes: ${decs[*]}"
