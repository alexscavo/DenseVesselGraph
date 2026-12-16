#!/usr/bin/env bash
#SBATCH --job-name=radius-cmp
#SBATCH --account=vnc@cpu
#SBATCH --partition=cpu_p1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --hint=nomultithread
#SBATCH --time=00:40:00
#SBATCH --output=experiments/radius_v0_20261208/logs/%x-%j.out
#SBATCH --error=experiments/radius_v0_20261208/logs/%x-%j.err
# Radius joint training, graph cost (8 Dec 2026): joint - ctl on the validation patches with the adopted decoding, scored by
# scripts/pu_finetune_compare_20261126.py unchanged (subject-paired bootstrap), control run redirected to the r1208 ctl.
# Env ENTRY (default PARSE-simp2-radius; 9 Dec: IXI-simp2-radius) / CTL / ARM / TAG (default the r1208 ctl / the r1208 joint run / 'radius'): e.g. CTL=traced_unet_wide_long_r1128 TAG=radius_vs_r1128 (the
# adopted model; PARSE-simp2-radius/traced_unet_wide_long_r1128 is a symlink to its PARSE-simp2 run folder).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
module purge; module load arch/h100 pytorch-gpu/py3/2.3.1
PY="$(python -c 'import sys; print(sys.base_prefix)')/bin/python"
"$PY" -u - "$@" <<'PYEOF'
import sys, shutil
from pathlib import Path
sys.path[:0] = ['scripts', '.']
import pu_finetune_compare_20261126 as M
import os
M.RUNS['ctl'] = os.environ.get('CTL', 'traced_unet_wide_long_ctl_r1208')
TAG = os.environ.get('TAG', 'radius')
ARM = os.environ.get('ARM', 'traced_unet_wide_long_radius_r1208')
ENTRY = os.environ.get('ENTRY', 'PARSE-simp2-radius')
extra = sys.argv[1:]
sys.argv = ['pu_finetune_compare_20261126.py', ENTRY, '--workers', '18', '--arm-run',
            ARM, '--arm-tag', TAG] + extra
M.main()
name = f'compare_{TAG}_{ENTRY}' + ('_smoke' if '--smoke' in extra else '') + '.json'
src = Path('experiments/node_ideas_20261127') / name
shutil.move(src, Path('experiments/radius_v0_20261208') / name)
print('moved to experiments/radius_v0_20261208/' + name)
PYEOF
