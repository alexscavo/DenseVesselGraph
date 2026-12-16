#!/usr/bin/env bash
#SBATCH --job-name=t3-parse-dec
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
#SBATCH --output=experiments/t3_aug_20261212/logs/%x-%j.out
#SBATCH --error=experiments/t3_aug_20261212/logs/%x-%j.err
# Track A (T3) PARSE fuse-and-decode (--save-radius --bidirectional-edges).
# usage:
#   sbatch t3_parse_decode_gpu.slurm main    <entry> <run> <dec_root>
#   sbatch t3_parse_decode_gpu.slurm gate071 <entry> <run> <dec_root>
#   sbatch t3_parse_decode_gpu.slurm sig_rob <run> <dec_sig_root>
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/t3pd-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mode="${1:?main|gate071|sig_rob}"
GATE=$("$runtime_python" -c "import json; print(' '.join(json.load(open('experiments/thick_pilot_20261207/select.json'))['gate_patients']))")
B=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123
GT_0355="$B/sources_gate_0355_20261212"
GT_0705="$B/sources_gate_0705_20261212"
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
RJ="$SCRATCH/experiments/gnbm/t3_aug_20261212/radius_joint"

DEC() {
  echo "=== $(date +%T) decode $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py PARSE-simp2 "$run" --save-radius --bidirectional-edges "$@"
}

case "$mode" in
  main)
    entry="$2"; run="$3"; dec="$4"
    [ -L "$O/PARSE-simp2/$run" ] || ln -sfn "$O/$entry/$run" "$O/PARSE-simp2/$run"
    DEC --split val --out "$dec/val"
    DEC --split train --patients $GATE --out "$dec/gate"
    DEC --split train --patients $GATE --source-root "$GT_0705" --out "$dec/gate_141"
    echo "=== $(date +%T) joint radius head on validation patches"
    if [ ! -e "$RJ/parse_t3_aug/radius_eval.json" ]; then
      "$runtime_python" -u scripts/radius_head_20261208.py --joint --frozen "$O/$entry/$run" --entry "$entry" --output "$RJ/parse_t3_aug"
    fi
    ;;
  gate071)
    entry="$2"; run="$3"; dec="$4"
    [ -L "$O/PARSE-simp2/$run" ] || ln -sfn "$O/$entry/$run" "$O/PARSE-simp2/$run"
    DEC --split train --patients $GATE --source-root "$GT_0355" --cpu-feat --workers 4 --out "$dec/gate_071"
    ;;
  sig_rob)
    run="$2"; dec="$3"
    DEC --split train --patients $GATE --source-root "$GT_0705" --out "$dec/gate_141"
    DEC --split train --patients $GATE --source-root "$GT_0355" --cpu-feat --workers 4 --out "$dec/gate_071"
    ;;
  *)
    echo "unknown mode: $mode" >&2; exit 2 ;;
esac
echo "=== $(date +%T) done"
