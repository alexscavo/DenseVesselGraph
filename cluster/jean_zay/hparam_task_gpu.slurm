#!/usr/bin/env bash
#SBATCH --job-name=hp-task
#SBATCH --account=vnc@h100
#SBATCH --partition=gpu_p6
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=09:00:00
#SBATCH --output=experiments/hparam_search_20261216/logs/%x-%A_%a.out
#SBATCH --error=experiments/hparam_search_20261216/logs/%x-%A_%a.err
# Hyperparameter search task (16 Dec 2026; scripts/hparam_search_20261216.py): one (configuration, entry) of tasks.json,
# full pipeline on one GPU: stage 1 (60k) -> stage 2 (7.5k, from this stage 1) -> fuse-and-decode of the validation
# split (locked decoder settings, the entry's node grid). A finished stage (model.pt present) is skipped on a rerun.
# usage: sbatch --array=0-<N-1>%8 hparam_task_gpu.slurm <tasks.json>      (SMOKE=1: 200 updates per stage, 1-volume decode --check)
# SMOKE=full (19 Dec): 200 updates on the full training split (SMOKE=1 uses the first 8 patch ids, all empty on PARSE-search57), 1-volume decode
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/hp-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
tasks="${1:?tasks.json}"; i="${SLURM_ARRAY_TASK_ID:?run as an array}"
field() { "$PY" -c "import json,sys; t=json.load(open('$tasks'))['tasks'][$i]; v=t['$1']; print(' '.join(map(str, v)) if isinstance(v, list) else v)"; }
E=$(field entry); S1=$(field s1); S2=$(field s2); DD=$(field decode_dir); DE=$(field decode_entry)
read -ra A1 <<< "$(field stage1)"; read -ra A2 <<< "$(field stage2)"; read -ra DX <<< "$(field decode_extra)"; read -ra G <<< "$(field node_grid)"
echo "=== $(date +%T) task $i: config $(field config) entry $E | $S1 -> $S2 -> $DD"
if [ "${SMOKE:-0}" = 1 ]; then X1=(--updates 200 --eval-every 100 --smoke); X2=(--updates 200 --eval-every 100 --smoke); XD=(--subjects 1 --check); 
elif [ "${SMOKE:-0}" = full ]; then X1=(--updates 200 --eval-every 100 --warmup-gt 100); X2=(--updates 200 --eval-every 100); XD=(--subjects 1)
else X1=(); X2=(); XD=(); fi
if [ -e "$O/$E/$S1/model.pt" ]; then echo "stage 1 exists, skipped"; else
  echo "=== $(date +%T) stage 1"; "$PY" -u scripts/dense_graph_20261030.py --dataset "$E" --output "$O" --workers 10 "${A1[@]}" "${X1[@]}"; fi
if [ -e "$O/$E/$S2/model.pt" ]; then echo "stage 2 exists, skipped"; else
  echo "=== $(date +%T) stage 2"; "$PY" -u scripts/dense_graph_traced_20261030.py --dataset "$E" --output "$O" --workers 10 \
      --init-from "$O/$E/$S1/model.pt" "${A2[@]}" "${X2[@]}"; fi
[ "$DE" != "$E" ] && { [ -e "$O/$DE/$S2" ] || ln -sfn "$O/$E/$S2" "$O/$DE/$S2"; }
echo "=== $(date +%T) decode (validation)"
"$PY" -u scripts/direction1_volume_decode_20261202.py "$DE" "$S2" "${DX[@]}" --save-radius --bidirectional-edges --traced-only \
    --node-thresholds "${G[@]}" --split val --out "$DD/val" "${XD[@]}"
echo "=== $(date +%T) done"
