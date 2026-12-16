#!/usr/bin/env bash
#SBATCH --job-name=parse-v2cmp
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:00:00
#SBATCH --output=experiments/parse_dvg_20261123/logs/%x-%j.out
#SBATCH --error=experiments/parse_dvg_20261123/logs/%x-%j.err
# PARSE validation volumes: any densevesselgraph/2 predictions scored with every metric we report, paired between methods
# (scripts/parse_volume_v2_compare_20261208.py; Trexplorer environment for its point / branch scorers).
# usage (DenseVesselGraph root): sbatch cluster/jean_zay/parse_volume_v2_compare_cpu.slurm OUT_JSON [script args]
set -eo pipefail
trap 'echo "line $LINENO failed: $BASH_COMMAND" >&2' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
DVG="$SLURM_SUBMIT_DIR"; OUT="$(realpath -m "$1")"; shift
cd /lustre/fswork/projects/rech/vnc/upz25mj/projects/Graph-Competitors/Trexplorer-Super
source jean_zay/env.sh
trap trx_cleanup EXIT
echo "=== $(date -Is) start"
python -u "$DVG/scripts/parse_volume_v2_compare_20261208.py" --out "$OUT" "$@"
echo "=== $(date -Is) done"
