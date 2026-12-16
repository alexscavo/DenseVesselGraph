#!/usr/bin/env bash
#SBATCH --job-name=radius-joint
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --output=experiments/radius_v0_20261208/logs/%x-%j.out
#SBATCH --error=experiments/radius_v0_20261208/logs/%x-%j.err
# Radius joint training (8 Dec 2026; docs/research/radius_20261208.md "Joint training"). Stage 2 of the adopted PARSE
# recipe (as pu_stage2_20261126.slurm / submit_parse_dvg_20261128.sh: 7.5k updates from the r1128 stage-1 checkpoint,
# lr 3e-4, warm-up GT 0, then the adopted decoding), on PARSE-simp2-radius (same patches + guide radii), two arms:
#   ctl    no radius head; afterwards a head-only radius probe on the frozen ctl model (v0 protocol, 4k updates)
#   joint  --radius-controls 6 --radius-weight 1.0; afterwards the v0 radius evaluation of its own head (--joint)
# usage: sbatch [--time=..] radius_joint_20261208.slurm ctl|joint [--smoke]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/rj-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"; E=PARSE-simp2-radius
S1="$O/PARSE-simp2/spline6_unet_wide_long_r1128/model.pt"
R="$SCRATCH/experiments/gnbm/radius_v0_20261208"
arm="$1"; shift
smoke=(); tag=; train=(--updates 7500 --eval-every 1500); probe=(--updates 4000)
if [ "${1:-}" = --smoke ]; then smoke=(--smoke); tag=_smoke; train=(--updates 200 --eval-every 100); probe=(--updates 50); fi
case "$arm" in
  ctl)   extra=(); run=traced_unet_wide_long_ctl${tag}_r1208 ;;
  joint) extra=(--radius-controls 6 --radius-weight 1.0); run=traced_unet_wide_long_radius${tag}_r1208 ;;
  *) echo "usage: ctl|joint [--smoke]" >&2; exit 2 ;;
esac
T() { echo "=== $(date +%T) stage2 $*"; "$runtime_python" -u scripts/dense_graph_traced_20261030.py --dataset "$E" --output "$O" --workers 10 "$@"; }
T "${train[@]}" --warmup-gt 0 --lr 3e-4 --init-from "$S1" --run-name "$run" "${extra[@]}" "${smoke[@]}"
T --evaluate-only --flip-average --flip-average-edges --nms 5 --run-name "$run" "${smoke[@]}"
echo "=== $(date +%T) radius evaluation"
if [ "$arm" = joint ]; then
  "$runtime_python" -u scripts/radius_head_20261208.py --frozen "$O/$E/$run" --joint --output "$R/joint_eval_$run" --workers 10 "${smoke[@]}"
else
  "$runtime_python" -u scripts/radius_head_20261208.py --frozen "$O/$E/$run" --output "$R/probe_$run" --workers 10 "${probe[@]}" "${smoke[@]}"
fi
echo "=== $(date +%T) done"
