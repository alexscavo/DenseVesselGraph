#!/usr/bin/env bash
#SBATCH --job-name=radius-v1-s2
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --time=01:45:00
#SBATCH --output=experiments/radius_v0_20261208/logs/%x-%j.out
#SBATCH --error=experiments/radius_v0_20261208/logs/%x-%j.err
# Radius v1 stage 2 (8 Dec 2026; docs/research/radius_20261208.md "v1"): the adopted stage-2 recipe (7.5k updates, lr 3e-4,
# warm-up GT 0) from a 33-channel v1 stage 1, with the joint radius head (--radius-controls 6 --radius-weight 1.0), then
# the adopted decoding and the radius evaluation of its own head. Smoke: first the loader check (SDF aligned with the
# augmented segmentation).
# usage: sbatch radius_v1_stage2_20261208.slurm <stage-1 run> <stage-2 run> [--sdf-weight W] [--smoke --updates N --eval-every N]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/rv1-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"; E=PARSE-simp2-radius
s1="$1"; run="$2"; shift 2
smoke=(); for x in "$@"; do [ "$x" = --smoke ] && smoke=(--smoke); done
if [ ${#smoke[@]} -gt 0 ]; then echo "=== $(date +%T) loader check"; "$runtime_python" -u scripts/check_sdf_loader_20261208.py 24; fi
if [ -n "${GATE_MM:-}" ]; then  # 9 Dec 2026 (radius v1b): stage-1 SDF channel must read the GT radius at the centreline
  echo "=== $(date +%T) gate (monitor_train, < $GATE_MM mm${GATE_REPORT_ONLY:+, report only})"
  "$runtime_python" -u scripts/radius_sdf_debug_20261209.py --run "${GATE_TEMPLATE:-$O/$E/traced_unet_wide_long_fc33_ctl_r1208}" \
    --init-from "$O/$E/$s1/model.pt" --out "experiments/radius_label_20261209/gate_$run.json" --n 256 --splits monitor_train \
    --gate "$GATE_MM" || { [ -n "${GATE_REPORT_ONLY:-}" ] || { echo "GATE FAILED: stage 2 not run"; exit 3; }; }
fi
T() { echo "=== $(date +%T) stage2 $*"; "$runtime_python" -u scripts/dense_graph_traced_20261030.py --dataset "$E" --output "$O" --workers 10 --feature-channels 33 "$@"; }
T --updates 7500 --warmup-gt 0 --lr 3e-4 --init-from "$O/$E/$s1/model.pt" --run-name "$run" --eval-every 1500 \
  --radius-controls 6 --radius-weight 1.0 "$@"
T --evaluate-only --flip-average --flip-average-edges --nms 5 --run-name "$run" "${smoke[@]}"
echo "=== $(date +%T) radius evaluation"
"$runtime_python" -u scripts/radius_head_20261208.py --frozen "$O/$E/$run" --joint \
  --output "$SCRATCH/experiments/gnbm/radius_v0_20261208/joint_eval_$run" --workers 10 "${smoke[@]}"
echo "=== $(date +%T) done"
