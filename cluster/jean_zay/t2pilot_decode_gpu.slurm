#!/usr/bin/env bash
#SBATCH --job-name=t2-dec
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:30:00
#SBATCH --output=experiments/t2pilot_20261210/logs/%x-%j.out
#SBATCH --error=experiments/t2pilot_20261210/logs/%x-%j.err
# T2 + thick-vessel pilot (10 Dec 2026), one arm after its stage 2: fuse-and-decode (direction1_volume_decode_20261202.py,
# --save-radius, node thresholds 0.10-0.30) of the 8 PARSE validation volumes (-> <dec>/<arm>/val, threshold choice) and of
# the 15 gate volumes (held-out training patients -> <dec>/<arm>/gate), then the joint radius head on the validation
# patches (radius_head_20261208.py --joint, entry PARSE-t2pilot). The run must be reachable as PARSE-simp2/<run> (symlink:
# the decoder lists patients from PARSE-simp2, whose training split holds the gate patients). Staged runtime as direction1_gpu.
# usage: sbatch t2pilot_decode_gpu.slurm <run> <arm> <dec root> full|smoke
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/t2dec-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run="$1"; arm="$2"; dec="$3"; mode="${4:-full}"
GATE=$("$runtime_python" -c "import json; print(' '.join(json.load(open('experiments/thick_pilot_20261207/select.json'))['gate_patients']))")
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
RJ="$SCRATCH/experiments/gnbm/t2pilot_20261210/radius_joint"
DEC() { echo "=== $(date +%T) decode $*"; "$runtime_python" -u scripts/direction1_volume_decode_20261202.py PARSE-simp2 "$run" --save-radius "$@"; }
if [ "$mode" = smoke ]; then
  DEC --split val --subjects 1 --check --out "$dec/$arm/val"
else
  DEC --split val --out "$dec/$arm/val"
  DEC --split train --patients $GATE --out "$dec/$arm/gate"
  echo "=== $(date +%T) joint radius head on the validation patches"
  [ -e "$RJ/$arm/radius_eval.json" ] && { echo "exists: $RJ/$arm/radius_eval.json" >&2; exit 3; }
  "$runtime_python" -u scripts/radius_head_20261208.py --joint --frozen "$O/PARSE-t2pilot/$run" --entry PARSE-t2pilot --output "$RJ/$arm"
fi
echo "=== $(date +%T) done"
