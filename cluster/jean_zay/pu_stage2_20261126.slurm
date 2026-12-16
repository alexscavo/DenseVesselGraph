#!/usr/bin/env bash
#SBATCH --job-name=pu-stage2
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --time=03:00:00
#SBATCH --output=experiments/pu_finetune_20261126/logs/%x-%j.out
#SBATCH --error=experiments/pu_finetune_20261126/logs/%x-%j.err
# PU node loss, stage 2 of one arm (26 Nov 2026): train 7.5k updates from the arm's stage-1 fine-tune (recipe of
# flip_stage2_20261113.slurm), then evaluate-only with the adopted decoding (--flip-average --flip-average-edges --nms 5).
# usage: sbatch pu_stage2_20261126.slurm <entry> <stage-1 run> <stage-2 run> [extra training args, e.g. --pu-teacher P | --smoke]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/pu2-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
entry="$1"; s1="$2"; run="$3"; shift 3
smoke=(); for x in "$@"; do [ "$x" = --smoke ] && smoke=(--smoke); done
T() { echo "=== $(date +%T) stage2 $*"; "$runtime_python" -u scripts/dense_graph_traced_20261030.py --dataset "$entry" --output "$O" --workers 10 "$@"; }
T --updates 7500 --warmup-gt 0 --lr 3e-4 --init-from "$O/$entry/$s1/model.pt" --run-name "$run" --eval-every 1500 "$@"
T --evaluate-only --flip-average --flip-average-edges --nms 5 --run-name "$run" "${smoke[@]}"
echo "=== $(date +%T) done"
