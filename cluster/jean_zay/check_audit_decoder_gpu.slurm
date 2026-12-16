#!/usr/bin/env bash
#SBATCH --job-name=af-dec
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=00:25:00
#SBATCH --output=experiments/audit_fixes_20261216/logs/%x-%j.out
#SBATCH --error=experiments/audit_fixes_20261216/logs/%x-%j.err
# Audit fixes (16 Dec 2026): decoder --traced-only vs default on one IXI validation volume (control model, the control's
# decode settings of stage1_ablations_decode_gpu.slurm), then scripts/checks/check_audit_fixes_20261216.py decoder.
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/afd-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/audit_fixes_20261216/decoder_check"
for v in a b; do
  extra=(); [ "$v" = b ] && extra=(--traced-only)
  echo "=== $(date +%T) decode $v ${extra[*]}"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py IXI-t1-iso0469 traced_unet_wide_t1_iso_sig_r1211 \
    --source-root /lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/sources_iso0469_20261211 --save-radius --bidirectional-edges \
    --node-thresholds 0.25 --split val --patients 000019 --out "$O/$v" "${extra[@]}"
done
"$runtime_python" -u scripts/checks/check_audit_fixes_20261216.py decoder --a "$O/a" --b "$O/b"
echo "=== $(date +%T) done"
