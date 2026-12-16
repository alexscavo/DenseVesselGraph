#!/usr/bin/env bash
# T4 (9 Dec 2026; docs/research/scale_normalisation_20261209.md): restore TopBrain MRA (STORE) -> resample to 2 extra voxel
# sizes -> frozen IXI model fuse-and-decode on the 15 training volumes in 3 arms (smoke first) -> score. Ends with
# sbatch --wait on the score job. Do not edit while it runs.
set -euo pipefail
cd "$(dirname "$0")/../.."
W=experiments/scale_norm_20261209; L=$W/logs; mkdir -p $L
LOG="--output=$L/%x-%j.out --error=$L/%x-%j.err"
DS=$SCRATCH/datasets; TB=$DS/TopBrain_tight_restored_20261209
NAT=$TB/vascular_graph_sources/optimal_radius_0p75x_c095_vedo_original/mr
AN=$DS/TopBrainMRA_t4_ixi_spacing_20261209; ISO=$DS/TopBrainMRA_t4_iso0469_20261209
O=$SCRATCH/experiments/gnbm/dense_graph_20261030; RUN=traced_unet_wide_long_r1111
DEC=$SCRATCH/experiments/gnbm/stitching_20261112/t4_20261209
PIDS="000000 000001 000004 000005 000006 000007 000009 000010 000015 000016 000017 000020 000021 000022 000024"
CPUENV='set -eo pipefail
export GNBM_REPO_DIR="$SLURM_SUBMIT_DIR" IDR_DEBUG=WARN CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JOBSCRATCH="$SCRATCH/experiments/gnbm/dense_graph_20261030/runtime/$SLURM_JOB_ID"
trap "rm -rf -- $JOBSCRATCH" EXIT
source cluster/jean_zay/env.sh
mkdir -p $SCRATCH/tmp/t4-$SLURM_JOB_ID; export TMPDIR=$SCRATCH/tmp/t4-$SLURM_JOB_ID
PY="$(python -c "import sys; print(sys.base_prefix)")/bin/python"
source cluster/jean_zay/stage_spline_runtime.sh
source cluster/jean_zay/ixi_mechanism_runtime.sh
'
[ -e "$TB" ] || r=$(sbatch --parsable $LOG --job-name=t4-restore --account=vnc@cpu --partition=prepost --ntasks=1 --cpus-per-task=4 --time=01:00:00 --wrap "set -eo pipefail; T=\$SCRATCH/tmp/t4r-\$SLURM_JOB_ID; mkdir -p \$T; tar --zstd -xf $STORE/datasets-derived-20261105/TopBrain_tight_20261105.tar.zst -C \$T --wildcards 'TopBrain_tight_20261105/images_mr/*' 'TopBrain_tight_20261105/labels_mr/*' 'TopBrain_tight_20261105/masks_mr/*' 'TopBrain_tight_20261105/vascular_graphs/*' 'TopBrain_tight_20261105/vascular_graph_sources/*' 'TopBrain_tight_20261105/*.csv' 'TopBrain_tight_20261105/preparation.json'; mv \$T/TopBrain_tight_20261105 $TB; rm -rf \$T; echo raw \$(ls $NAT/raw | wc -l) seg \$(ls $NAT/seg | wc -l) graphs \$(ls $NAT/graphs/adaptive | wc -l)")
dep=${r:+--dependency=afterok:$r}
s=$(sbatch --parsable $LOG $dep --job-name=t4-resample --account=vnc@cpu --partition=prepost,cpu_p1 --ntasks=1 --cpus-per-task=8 --time=01:00:00 \
     --wrap "$CPUENV\$PY -u scripts/t4_resample_20261209.py $NAT $AN 0.46875 0.46875 0.8 $PIDS && \$PY -u scripts/t4_resample_20261209.py $NAT $ISO 0.46875 0.46875 0.46875 $PIDS")
mkdir -p $O/TopBrainMRA-simp2; [ -e $O/TopBrainMRA-simp2/$RUN ] || ln -s $O/IXI-simp2/$RUN $O/TopBrainMRA-simp2/$RUN
g() { sbatch --parsable $LOG "$@"; }
sm=$(g --time=00:20:00 --job-name=t4-smoke --dependency=afterok:$s cluster/jean_zay/direction1_gpu.slurm TopBrainMRA-simp2 $RUN --split train --patients 000000 --check --node-thresholds 0.3 --source-root $NAT --out $DEC/smoke)
d1=$(g --time=01:30:00 --job-name=t4-native --dependency=afterok:$sm cluster/jean_zay/direction1_gpu.slurm TopBrainMRA-simp2 $RUN --split train --patients $PIDS --node-thresholds 0.3 --source-root $NAT --out $DEC/native)
d2=$(g --time=01:30:00 --job-name=t4-ixisp --dependency=afterok:$sm cluster/jean_zay/direction1_gpu.slurm TopBrainMRA-simp2 $RUN --split train --patients $PIDS --node-thresholds 0.3 --source-root $AN --out $DEC/ixi_spacing)
d3=$(g --time=01:30:00 --job-name=t4-iso --dependency=afterok:$sm cluster/jean_zay/direction1_gpu.slurm TopBrainMRA-simp2 $RUN --split train --patients $PIDS --node-thresholds 0.3 --source-root $ISO --out $DEC/iso0469)
sc=$(sbatch --parsable $LOG --job-name=t4-score --dependency=afterok:$d1:$d2:$d3 --account=vnc@cpu --partition=prepost,cpu_p1 --ntasks=1 --cpus-per-task=8 --time=00:40:00 \
     --wrap "$CPUENV\$PY -u scripts/t4_score_20261209.py --arm native=$DEC/native=$NAT --arm ixi_spacing=$DEC/ixi_spacing=$AN --arm iso0469=$DEC/iso0469=$ISO --out $W/t4_20261209.json")
echo "restore ${r:-skip} resample $s smoke $sm decode $d1 $d2 $d3 score $sc"
sbatch --wait --dependency=afterany:$sc --kill-on-invalid-dep=no --account=vnc@cpu --partition=prepost --time=00:01:00 --ntasks=1 --cpus-per-task=1 --job-name=t4-wait --output=/dev/null --wrap=true >/dev/null
sacct -X -j ${r:-$s},$s,$sm,$d1,$d2,$d3,$sc --format=JobID,JobName%14,Elapsed,State
grep -E "^(native|ixi_spacing|iso0469)" $L/t4-score-$sc.out || tail -20 $L/t4-score-$sc.err
