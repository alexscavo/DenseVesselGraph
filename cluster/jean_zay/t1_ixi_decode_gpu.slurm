#!/usr/bin/env bash
#SBATCH --job-name=t1-dec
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
#SBATCH --output=experiments/t1_ixi_20261211/logs/%x-%j.out
#SBATCH --error=experiments/t1_ixi_20261211/logs/%x-%j.err
# T1 IXI isotropic-resampling experiment (11 Dec 2026): fuse-and-decode one arm after stage 2.
# usage: sbatch t1_ixi_decode_gpu.slurm <entry> <run> <arm> <source_root> <dec_root> full|smoke
set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap 'rm -rf -- "$JOBSCRATCH" "${probe_tmp:-$JOBSCRATCH}"' EXIT
source cluster/jean_zay/env.sh
probe_tmp="$SCRATCH/tmp/t1dec-$SLURM_JOB_ID"; mkdir -p "$probe_tmp"; export TMPDIR="$probe_tmp"
runtime_python="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

entry="$1"; run="$2"; arm="$3"; src="$4"; dec="$5"; mode="${6:-full}"
O="$SCRATCH/experiments/gnbm/dense_graph_20261030"
RJ="$SCRATCH/experiments/gnbm/t1_ixi_20261211/radius_joint"
GRID=(0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5)

# Fixed subset of 16 IXI training volumes spread evenly over the 123 sorted train patient IDs
TRAIN16=$("$runtime_python" -c "
import csv, json, numpy as np
plan = json.load(open('experiments/multidataset_continuous/plan.json'))['datasets']['IXI-simp2']
idx = {r['sample_id']: r['patient_id'] for r in csv.DictReader(open('/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/transfer_splines_k8_loops_20261105/patch_index.csv'))}
pids = sorted({idx[s] for s in plan['train_ids']})
sel = [pids[i] for i in np.linspace(0, len(pids) - 1, 16, dtype=int)]
print(' '.join(sel))
")

DEC() {
  echo "=== $(date +%T) decode $*"
  "$runtime_python" -u scripts/direction1_volume_decode_20261202.py "$entry" "$run" \
    --source-root "$src" --save-radius --node-thresholds "${GRID[@]}" "$@"
}

if [ "$mode" = smoke ]; then
  DEC --split val --subjects 1 --check --out "$dec/$arm/val"
else
  DEC --split val --out "$dec/$arm/val"
  DEC --split train --patients $TRAIN16 --out "$dec/$arm/train16"
  if [ "$arm" != r1209 ]; then
    echo "=== $(date +%T) joint radius head on validation patches"
    if [ ! -e "$RJ/$arm/radius_eval.json" ]; then
      "$runtime_python" -u scripts/radius_head_20261208.py --joint --frozen "$O/$entry/$run" --entry "$entry" --output "$RJ/$arm"
    fi
  fi
  if [ "$arm" = iso_sig ]; then
    echo "=== $(date +%T) bonus zero-shot decode of iso_sig on 15 TopBrain MRA training volumes"
    TB_PIDS="000000 000001 000004 000005 000006 000007 000009 000010 000015 000016 000017 000020 000021 000022 000024"
    TB_NAT=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrain_tight_restored_20261209/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/mr
    TB_ISO=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/TopBrainMRA_t4v2_iso0469_20261209
    mkdir -p "$O/TopBrainMRA-simp2"
    [ -e "$O/TopBrainMRA-simp2/$run" ] || ln -s "$O/$entry/$run" "$O/TopBrainMRA-simp2/$run"
    for tag_src in "tb_native=$TB_NAT" "tb_iso0469=$TB_ISO"; do
      tag="${tag_src%%=*}"; tb_src="${tag_src#*=}"
      echo "=== $(date +%T) TopBrain MRA $tag"
      "$runtime_python" -u scripts/direction1_volume_decode_20261202.py TopBrainMRA-simp2 "$run" \
        --split train --patients $TB_PIDS --node-thresholds "${GRID[@]}" \
        --normalization legacy_mad_clip_v1_nonzero --source-root "$tb_src" --out "$dec/topbrain_iso_sig/$tag"
    done
  fi
fi
echo "=== $(date +%T) done"
