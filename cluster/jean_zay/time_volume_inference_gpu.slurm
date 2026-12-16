#!/usr/bin/env bash
#SBATCH --job-name=time-dvg
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:50:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# Inference cost of our model on the 8 PARSE validation volumes (30 Nov 2026; scripts/time_volume_inference_20261130.py),
# staged GPU runtime as predict_volume_grid_gpu.slurm. usage (repo root): sbatch ... [subjects, 0 = all]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/tdvg-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=traced_unet_wide_long_r1128; E=PARSE-simp2; N="${1:-0}"
"$runtime_python" -u scripts/time_volume_inference_20261130.py "$E" "$RUN" --subjects "$N" --workers 8 --batch 8 \
    --saved-rows "$SCRATCH/experiments/gnbm/stitching_20261112/rows/$E-$RUN-nms5-flipavg-edges" \
    --out "experiments/parse_dvg_20261123/timing_val_${RUN}$([ "$N" != 0 ] && echo "-n$N").json"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "done $(date -Is)"
