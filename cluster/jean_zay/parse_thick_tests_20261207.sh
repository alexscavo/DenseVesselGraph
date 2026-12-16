#!/usr/bin/env bash
# Thick PARSE vessels (7 Dec 2026, user: "yes test 1 and 2"). Validation / training data only; nothing retrained.
# Test 1 (CPU): training patches containing thick GT vessels (scripts/parse_thick_training_patches_20261207.py).
# Test 2: the frozen model on the 8 validation volumes resampled to 1 mm (a 64^3 patch = 64 mm):
#   resample (CPU, new folder) -> smoke decode of 1 volume with --check (GPU) -> decode all 8 (GPU, frozen node threshold)
#   -> export (CPU) -> coverage by GT radius (CPU, scripts/parse_thick_vessels_20261207.py on the 1 mm decode).
# Ends with sbatch --wait on the last jobs (Slurm event). Do not edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
E=experiments/parse_dvg_20261123
L=$E/logs; mkdir -p "$L"
LOG="--output=$L/%x-%j.out --error=$L/%x-%j.err"
R1=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/PARSE2022_dvg_20261123/sources_1mm_20261207
OUT=$SCRATCH/experiments/gnbm/stitching_20261112/parse_1mm_20261207/val
VAL="000239 000242 000245 000247 000255 000261 000263 000273"
RUN=traced_unet_wide_long_r1128
CPUENV='set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p $SCRATCH/tmp/tk-$SLURM_JOB_ID; export TMPDIR=$SCRATCH/tmp/tk-$SLURM_JOB_ID
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
'
cpu() { local t=$1; shift; local cmd=$1; shift; sbatch --parsable $LOG --account=vnc@cpu --partition=prepost,cpu_p1 --ntasks=1 --cpus-per-task=8 --hint=nomultithread --time=$t "$@" --wrap "$CPUENV$cmd"; }
t1=$(cpu 00:30:00 '$PY -u scripts/parse_thick_training_patches_20261207.py --out experiments/parse_dvg_20261123/thick_training_patches_20261207.json' --job-name=thick-t1)
r=$(cpu 00:30:00 "\$PY -u scripts/resample_parse_1mm_20261207.py $R1 $VAL" --job-name=thick-resample)
s=$(sbatch --parsable $LOG --time=00:15:00 --job-name=thick-smoke --dependency=afterok:$r cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $RUN --split val --patients 000247 --check --save-controls --node-thresholds 0.2 --source-root $R1 --out $OUT/smoke)
d=$(sbatch --parsable $LOG --time=00:20:00 --job-name=thick-decode --dependency=afterok:$s cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $RUN --split val --save-controls --node-thresholds 0.2 --source-root $R1 --out $OUT/decode)
x=$(sbatch --parsable $LOG --cpus-per-task=8 --time=00:20:00 --job-name=thick-export --dependency=afterok:$d cluster/jean_zay/fuse_decode_export_cpu.slurm PARSE-simp2 --decode $OUT/decode --source-root $R1 --out $OUT/export)
a=$(cpu 00:20:00 "\$PY -u scripts/parse_thick_vessels_20261207.py --fd $OUT --map-root $R1 --out experiments/parse_dvg_20261123/thick_vessels_val_1mm_20261207.json" --job-name=thick-t2 --dependency=afterok:$x)
echo "test1 $t1 | resample $r smoke $s decode $d export $x readout $a"
sbatch --wait --dependency=afterany:$t1:$a --kill-on-invalid-dep=no --account=vnc@cpu --partition=prepost --time=00:01:00 --ntasks=1 --cpus-per-task=1 --job-name=thick-wait --output=/dev/null --wrap=true >/dev/null
sacct -j $t1,$r,$s,$d,$x,$a -X --format=JobID,JobName%16,Elapsed,State,Timelimit
grep -E "^radius|wall" $L/thick-t1-$t1.out
grep -E "^radius" $L/thick-t2-$a.out
