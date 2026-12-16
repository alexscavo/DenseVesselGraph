#!/usr/bin/env bash
# Low-threshold training candidates for the edge head (16 Dec 2026, docs/research/train_candidates_20261216.md): arm C =
# stage 2 retrained from ctl's frozen stage 1 with --train-peak-threshold 0.10 (default 0.2 in every earlier run), every
# other argument as ctl (pu_stage2_20261126.slurm: 7.5k updates, lr 3e-4, warmup-gt 0, then the flip-averaged
# evaluation; --radius-controls 6 --radius-weight 1.0 --sigma-radius-scale 0.5), decoded with end_fixes_decode_gpu.slurm
# (ctl's decoder settings and grids), read out by candidate_train_eval_20261216.py (end_fixes protocol, ctl vs C).
#   ctl stage 1 / stage 2: IXI-t1-iso0469 spline6_unet_wide_t1_iso_sig_r1211 / traced_unet_wide_t1_iso_sig_r1211,
#                          PARSE-t2pilot spline6_unet_wide_t2_sig_r1210 / traced_unet_wide_t2_sig_r1210
# usage (repo root):
#   train_candidates_20261216.sh smoke                                   200 updates + 1-volume decode --check per dataset
#   T2_IXI=hh:mm:ss T3_IXI=.. T2_PARSE=.. T3_PARSE=.. train_candidates_20261216.sh full
#   train_candidates_20261216.sh eval <ixi decode job> <parse decode job>
set -euo pipefail
cd "$(dirname "$0")/../.."
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
W="experiments/train_candidates_20261216"; L="$W/logs"; mkdir -p "$L"
DEC="$SCRATCH/experiments/gnbm/train_candidates_20261216/decode"
cmd="${1:?smoke|full|eval}"
declare -A ENTRY=([ixi]=IXI-t1-iso0469 [parse]=PARSE-t2pilot)
declare -A S1=([ixi]=spline6_unet_wide_t1_iso_sig_r1211 [parse]=spline6_unet_wide_t2_sig_r1210)
if [ "$cmd" = eval ]; then
  for ds in ixi parse; do
    dep=$([ $ds = ixi ] && echo "${2:?ixi decode job}" || echo "${3:?parse decode job}")
    j=$(sbatch --parsable --job-name="tc-eval-$ds" --dependency="afterok:$dep" --account=vnc@cpu --partition=cpu_p1 \
          --ntasks=1 --cpus-per-task=40 --hint=nomultithread --time=04:00:00 --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
          --wrap "set -eo pipefail
export GNBM_REPO_DIR=\"\$SLURM_SUBMIT_DIR\" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH=\"\$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/\$SLURM_JOB_ID\"
trap 'rm -rf -- \"\$JOBSCRATCH\"' EXIT
source cluster/jean_zay/env.sh
mkdir -p \"\$SCRATCH/tmp/tce-\$SLURM_JOB_ID\"; export TMPDIR=\"\$SCRATCH/tmp/tce-\$SLURM_JOB_ID\"
PY=\"\$(python -c 'import sys; print(sys.base_prefix)')/bin/python\"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
\"\$PY\" -W ignore -u scripts/candidate_train_eval_20261216.py $ds --out $W/readout_$ds.json --workers 20")
    echo "$(date -Is) readout $ds $j (afterok $dep)" | tee -a "$W/jobs.txt"
  done
  exit 0
fi
case "$cmd" in
  smoke) tag=_smoke; s2x=(--smoke --updates 200 --eval-every 100) ;;
  full)  tag=;       s2x=() ;;
  *) echo "usage: smoke|full|eval" >&2; exit 2 ;;
esac
for ds in ixi parse; do
  E=${ENTRY[$ds]}; U=$(echo $ds | tr a-z A-Z)
  if [ "$cmd" = smoke ]; then t2=00:50:00; t3=00:30:00; else
    v2="T2_$U"; v3="T3_$U"; t2=${!v2:?set $v2 from smoke}; t3=${!v3:?set $v3 from smoke}; fi
  s2="traced_unet_wide_C${tag}_r1216"; d="$DEC${tag}/$ds/C"
  [ -e "$O/$E/${S1[$ds]}/model.pt" ] || { echo "missing stage 1: $O/$E/${S1[$ds]}/model.pt" >&2; exit 3; }
  for r in "$O/$E/$s2" "$d"; do [ -e "$r" ] && { echo "exists, not overwriting: $r" >&2; exit 3; }; done
  j2=$(sbatch --parsable --job-name="tc2-$ds$tag" --time="$t2" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/pu_stage2_20261126.slurm "$E" "${S1[$ds]}" "$s2" --radius-controls 6 --radius-weight 1.0 \
        --sigma-radius-scale 0.5 --train-peak-threshold 0.10 "${s2x[@]}")
  j3=$(sbatch --parsable --job-name="tcd-$ds$tag" --time="$t3" --dependency="afterok:$j2" --output="$L/%x-%j.out" --error="$L/%x-%j.err" \
        cluster/jean_zay/end_fixes_decode_gpu.slurm "$ds" "$s2" "$d" "$cmd")
  echo "$(date -Is) $cmd $ds C: stage2 $j2 ($E/$s2) -> decode $j3 ($d)" | tee -a "$W/jobs.txt"
done
