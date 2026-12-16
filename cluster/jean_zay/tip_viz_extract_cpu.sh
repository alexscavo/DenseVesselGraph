#!/usr/bin/env bash
# Vessel-end figures (3 Dec 2026): CPU extraction of the small arrays (scripts/tip_viz_extract_20261203.py) for one
# dataset, as a Slurm CPU job; waits for it (sbatch --wait, Slurm event). usage: tip_viz_extract_cpu.sh PARSE|IXI [walltime]
set -uo pipefail
cd "$(dirname "$0")/../.."
ST=/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/stitching_20261112
E=experiments/tip_viz_20261203
case "$1" in
  PARSE) ARGS="--entry PARSE-simp2 --run traced_unet_wide_long_r1128 --name PARSE --d1 $ST/direction1_20261202/val --maps $ST/tip_maps_20261203/PARSE --node-t 0.20 --edge-t 0.70 --patients 000239 000242 000245 000247 000255 000261 000263 000273";;
  IXI) ARGS="--entry IXI-simp2 --run traced_unet_wide_long_r1111 --name IXI --d1 $ST/fuse_decode_ixi_20261203/val --maps $ST/tip_maps_20261203/IXI --node-t 0.30 --edge-t 0.80 --patients 000001 000006 000012 000019 000023 000038 000039 000040 000046 000051 000058 000071 000076 000080 000084 000086 000115 000117 000120 000140 000147 000149 000155 000158 000163 000166";;
  *) echo "usage: $0 PARSE|IXI [walltime]"; exit 2;;
esac
D="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1; module purge; module load arch/h100 pytorch-gpu/py3/2.3.1; PY=\$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
sbatch --wait --account=vnc@cpu --partition=prepost,cpu_p1 --ntasks=1 --cpus-per-task=40 --hint=nomultithread --time=${2:-00:20:00} \
  --job-name=tipviz-$1 --output=$E/logs/%x-%j.out --error=$E/logs/%x-%j.err \
  --wrap="set -eo pipefail; $D; PYTHONNOUSERSITE=1 \$PY -u scripts/tip_viz_extract_20261203.py $ARGS --workers 20 --out $E/tip_viz_$1_20261203.npz"
echo "exit $? $(date -Is)"
