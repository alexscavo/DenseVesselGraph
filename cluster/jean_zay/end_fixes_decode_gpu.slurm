#!/usr/bin/env bash
#SBATCH --job-name=ef-dec
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=experiments/end_fixes_20261215/logs/%x-%j.out
#SBATCH --error=experiments/end_fixes_20261215/logs/%x-%j.err
# End fixes (15 Dec 2026, docs/research/end_fixes_20261215.md): fuse-and-decode of one stage-2 run with ctl's settings
# (--save-radius --bidirectional-edges, NMS 5, flip-averaged nodes).
#   ixi:   IXI-t1-iso0469, sources_iso0469_20261211, node grid 0.15-0.50, val26 + train16 (as stage1_ablations_decode_gpu.slurm)
#   parse: PARSE-t2pilot run reached as PARSE-simp2/<run> (symlink), node grid 0.10-0.50 (widened, every arm and ctl), val8 + gate15
# usage: sbatch end_fixes_decode_gpu.slurm <ixi|parse> <run> <out dir> <smoke|full>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/efdec-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ds="$1"; run="$2"; dec="$3"; mode="${4:-full}"
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
if [ "$ds" = ixi ]; then
  entry=IXI-t1-iso0469
  EXTRA=(--source-root /lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/sources_iso0469_20261211)
  GRID=(0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)
  TRAIN=(000000 000013 000024 000034 000045 000060 000069 000079 000093 000103 000112 000125 000135 000146 000157 000169); TN=train16
else
  entry=PARSE-simp2; EXTRA=()
  [ -e "$O/PARSE-simp2/$run" ] || ln -sfn "$O/PARSE-t2pilot/$run" "$O/PARSE-simp2/$run"
  GRID=(0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)
  read -ra TRAIN <<< "$("$runtime_python" -c "import json; print(' '.join(json.load(open('experiments/thick_pilot_20261207/select.json'))['gate_patients']))")"; TN=gate
fi
DEC() {
  echo "=== $(date +%T) decode $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py "$entry" "$run" "${EXTRA[@]}" --save-radius --bidirectional-edges \
    --node-thresholds "${GRID[@]}" "$@"
}
if [ "$mode" = smoke ]; then
  DEC --split val --subjects 1 --check --out "$dec/val"
else
  DEC --split val --out "$dec/val"
  DEC --split train --patients "${TRAIN[@]}" --out "$dec/$TN"
fi
echo "=== $(date +%T) done"
