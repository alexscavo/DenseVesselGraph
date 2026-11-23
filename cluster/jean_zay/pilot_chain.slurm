#!/usr/bin/env bash
#SBATCH --job-name=pilot-chain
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
#SBATCH --output=experiments/pretraining_pilot_20261116/logs/%x-%j.out
#SBATCH --error=experiments/pretraining_pilot_20261116/logs/%x-%j.err
# One E4-pilot target arm in ONE job (18 Nov 2026, to keep the job count low): stage 1 -> stage 2 -> re-score, the same
# three commands as submit_pretraining_pilot_20261116.sh 'target' (which submits them as three chained jobs).
# usage: sbatch pilot_chain.slurm <target entry> <arm tag> <stage-1 updates> [<init checkpoint>]
#   runs pilot_<tag>_s1_r1116 -> pilot_<tag>_traced_r1116 -> final-v2-nms5-flipavg-edges.json
#   env PRETRAIN=<source entry>: first pretrain on the source (60k updates) into pilot_pretrain_<suffix> and start from it
#   env SMOKE=1: --smoke, 200 updates per stage, run names *_smoke_r1118 (never touches the production run names)
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/pc-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
d="$1"; tag="$2"; u="$3"; init="${4:-}"
sm=(); u2=7500; e2=1500; pu=60000; pe=10000; sfx=r1116
if [ -n "${SMOKE:-}" ]; then sm=(--smoke); u=200; u2=200; e2=100; pu=200; pe=100; sfx=smoke_r1118; fi
run1() { "$runtime_python" -u scripts/dense_graph_20261030.py --output "$O" --workers 10 "$@"; }
run2() { "$runtime_python" -u scripts/dense_graph_traced_20261030.py --output "$O" --workers 10 "$@"; }
if [ -n "${PRETRAIN:-}" ]; then
  echo "== pretrain $PRETRAIN ($pu updates)"
  run1 --dataset "$PRETRAIN" "${sm[@]}" --updates "$pu" --run-name "pilot_pretrain_$sfx" --eval-every "$pe"
  init="$O/$PRETRAIN/pilot_pretrain_$sfx/model.pt"
fi
s1="pilot_${tag}_s1_$sfx"; s2="pilot_${tag}_traced_$sfx"
for r in "$s1" "$s2"; do [ -e "$O/$d/$r" ] && { echo "exists, not overwriting: $O/$d/$r" >&2; exit 3; }; done
echo "== stage 1 $d $s1 ($u updates, init ${init:-none})"
run1 --dataset "$d" ${init:+--init-from "$init"} "${sm[@]}" --updates "$u" --run-name "$s1" --eval-every $((u / 6))
echo "== stage 2 $s2"
run2 --dataset "$d" "${sm[@]}" --updates "$u2" --warmup-gt 0 --lr 3e-4 --init-from "$O/$d/$s1/model.pt" --run-name "$s2" --eval-every "$e2"
echo "== re-score $s2"
run2 --dataset "$d" "${sm[@]}" --evaluate-only --run-name "$s2" --flip-average --flip-average-edges --nms 5
echo "done $d $tag"
