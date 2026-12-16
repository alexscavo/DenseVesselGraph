#!/usr/bin/env bash
# B-spline export of fuse-and-decode with the decoder's own controls (7 Dec 2026; scripts/fuse_decode_export_20261207.py).
# Smoke done first by hand (GPU 1412739: PARSE val 000273 --check --save-controls; CPU 1413078: export + checks a-c).
# 1. decode (frozen model, frozen node threshold only, --save-controls) to NEW folders: PARSE / IXI validation, and the
#    24 training volumes of each selection file (cheap); frozen pkls are only read.
# 2. export + checks a-c per dataset / split (CPU, afterok on its decode).
# The script ends with an sbatch --wait on all jobs (Slurm event). Do not edit while it runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
ST=$SCRATCH/experiments/gnbm/stitching_20261112
OUT=$ST/fuse_decode_export_20261207
E=experiments/fuse_decode_export_20261207
L=$E/logs
mkdir -p "$L"
LOG="--output=$L/%x-%j.out --error=$L/%x-%j.err"
PTR="000005 000016 000024 000026 000027 000036 000038 000042 000046 000047 000053 000056 000060 000063 000070 000073 000074 000078 000080 000082 000090 000091 000092 000096"
ITR="000000 000002 000004 000005 000007 000008 000009 000011 000013 000014 000015 000017 000018 000020 000021 000022 000024 000025 000026 000027 000029 000030 000032 000033"
PRUN=traced_unet_wide_long_r1128; IRUN=traced_unet_wide_long_r1111
gpu() { sbatch --parsable $LOG "$@"; }
# walltimes ~1.3x the earlier decodes (sacct: PARSE val 1113671 23:43 and train 1113672/1113673 30:45/34:33 at 5 node
# thresholds; IXI val 1164106 5:11, train 1164105 4:41 at 8 thresholds; one threshold here)
j1=$(gpu --time=00:31:00 --job-name=fdx-parse-val cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $PRUN --split val --save-controls --node-thresholds 0.2 --out $OUT/PARSE-simp2/val/decode)
j2=$(gpu --time=00:40:00 --job-name=fdx-parse-tr0 cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $PRUN --split train --patients ${PTR:0:83} --save-controls --node-thresholds 0.2 --out $OUT/PARSE-simp2/train/decode)
j3=$(gpu --time=00:40:00 --job-name=fdx-parse-tr1 cluster/jean_zay/direction1_gpu.slurm PARSE-simp2 $PRUN --split train --patients ${PTR:84} --save-controls --node-thresholds 0.2 --out $OUT/PARSE-simp2/train/decode)
j4=$(gpu --time=00:10:00 --job-name=fdx-ixi-val cluster/jean_zay/direction1_gpu.slurm IXI-simp2 $IRUN --split val --save-controls --node-thresholds 0.3 --out $OUT/IXI-simp2/val/decode)
j5=$(gpu --time=00:10:00 --job-name=fdx-ixi-tr cluster/jean_zay/direction1_gpu.slurm IXI-simp2 $IRUN --split train --patients $ITR --save-controls --node-thresholds 0.3 --out $OUT/IXI-simp2/train/decode)
echo "decode jobs: $j1 $j2 $j3 $j4 $j5"
cpu() { sbatch --parsable $LOG --cpus-per-task=16 --time=00:30:00 "$@"; }
x1=$(cpu --dependency=afterok:$j1 --job-name=fdx-x-parse-val cluster/jean_zay/fuse_decode_export_cpu.slurm PARSE-simp2 --decode $OUT/PARSE-simp2/val/decode --frozen $ST/direction1_20261202/val --gt --out $OUT/PARSE-simp2/val/export --summary $E/export_PARSE-simp2_val.json)
x2=$(cpu --dependency=afterok:$j2:$j3 --job-name=fdx-x-parse-tr cluster/jean_zay/fuse_decode_export_cpu.slurm PARSE-simp2 --decode $OUT/PARSE-simp2/train/decode --frozen $ST/direction1_20261202/train --gt --out $OUT/PARSE-simp2/train/export --summary $E/export_PARSE-simp2_train.json)
x3=$(cpu --dependency=afterok:$j4 --job-name=fdx-x-ixi-val cluster/jean_zay/fuse_decode_export_cpu.slurm IXI-simp2 --decode $OUT/IXI-simp2/val/decode --frozen $ST/fuse_decode_ixi_20261203/val --gt --out $OUT/IXI-simp2/val/export --summary $E/export_IXI-simp2_val.json)
x4=$(cpu --dependency=afterok:$j5 --job-name=fdx-x-ixi-tr cluster/jean_zay/fuse_decode_export_cpu.slurm IXI-simp2 --decode $OUT/IXI-simp2/train/decode --frozen $ST/fuse_decode_ixi_20261203/train --gt --out $OUT/IXI-simp2/train/export --summary $E/export_IXI-simp2_train.json)
echo "export jobs: $x1 $x2 $x3 $x4"
sbatch --wait --dependency=afterany:$x1:$x2:$x3:$x4 --kill-on-invalid-dep=no --account=vnc@cpu --partition=prepost --time=00:01:00 --ntasks=1 --cpus-per-task=1 --job-name=fdx-wait --output=/dev/null --wrap=true >/dev/null
sacct -j $j1,$j2,$j3,$j4,$j5,$x1,$x2,$x3,$x4 -X --format=JobID,JobName%18,Elapsed,State,Timelimit
