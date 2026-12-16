#!/usr/bin/env bash
#SBATCH --job-name=s1abl-s2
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
#SBATCH --output=experiments/stage1_ablations_20261214/logs/%x-%j.out
#SBATCH --error=experiments/stage1_ablations_20261214/logs/%x-%j.err
# Stage 2 of a stage-1 ablation arm (14 Dec 2026): exactly pu_stage2_20261126.slurm (7.5k updates, lr 3e-4, warmup-gt 0,
# eval every 1500, then --evaluate-only --flip-average --flip-average-edges --nms 5), plus EVAL_EXTRA (environment) passed to
# the evaluate-only call too (arm A4: EVAL_EXTRA=--no-knn-fallback, because --evaluate-only takes knn_fallback from its
# command line, not from final.json).
# usage: [EVAL_EXTRA=...] sbatch stage1_ablations_stage2_gpu.slurm <entry> <stage-1 model.pt> <stage-2 run> [training args]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/s1abl2-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
entry="$1"; init="$2"; run="$3"; shift 3
smoke=(); for x in "$@"; do [ "$x" = --smoke ] && smoke=(--smoke); done
read -r -a eval_extra <<< "${EVAL_EXTRA:-}"
T() { echo "=== $(date +%T) stage2 $*"; "$runtime_python" -u scripts/dense_graph_traced_20261030.py --dataset "$entry" --output "$O" --workers 10 "$@"; }
T --updates 7500 --warmup-gt 0 --lr 3e-4 --init-from "$init" --run-name "$run" --eval-every 1500 "$@"
T --evaluate-only --flip-average --flip-average-edges --nms 5 --run-name "$run" "${smoke[@]}" "${eval_extra[@]}"
echo "=== $(date +%T) done"
