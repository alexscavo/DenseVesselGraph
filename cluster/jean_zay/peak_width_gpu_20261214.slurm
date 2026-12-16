#!/usr/bin/env bash
#SBATCH --job-name=s1abl-A5
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/stage1_ablations_20261214/logs/%x-%j.out
#SBATCH --error=experiments/stage1_ablations_20261214/logs/%x-%j.err
# A5 (14 Dec 2026): predicted node-blob width vs GT radius on validation patches (scripts/peak_width_vs_radius_20261214.py).
# usage: sbatch peak_width_gpu_20261214.slurm [extra args, e.g. --max-patches 64 for a smoke]
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/a5-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=experiments/stage1_ablations_20261214
tag=; for x in "$@"; do [ "$x" = --max-patches ] && tag=_smoke; done
"$runtime_python" -u scripts/peak_width_vs_radius_20261214.py --workers 10 \
  --run "PARSE ctl (no radius scale)=PARSE-t2pilot/traced_unet_wide_t2_ctl_r1210" \
  --run "PARSE sig (scale 0.5)=PARSE-t2pilot/traced_unet_wide_t2_sig_r1210" \
  --run "IXI control (scale 0.5)=IXI-t1-iso0469/traced_unet_wide_t1_iso_sig_r1211" \
  --run "PARSE ctl stage 1=PARSE-t2pilot/spline6_unet_wide_t2_ctl_r1210" \
  --run "PARSE sig stage 1=PARSE-t2pilot/spline6_unet_wide_t2_sig_r1210" \
  --run "IXI control stage 1=IXI-t1-iso0469/spline6_unet_wide_t1_iso_sig_r1211" \
  --out "$W/peak_width_vs_radius_20261214${tag}.json" --png "$W/peak_width_vs_radius_20261214${tag}.png" "$@"
echo "=== $(date +%T) done"
