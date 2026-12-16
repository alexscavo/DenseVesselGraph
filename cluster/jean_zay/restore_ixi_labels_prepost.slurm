#!/usr/bin/env bash
#SBATCH --job-name=restore-ixi-labels
#SBATCH --account=vnc@cpu
#SBATCH --partition=prepost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=experiments/radius_ixi_20261209/logs/%x-%j.out
#SBATCH --error=experiments/radius_ixi_20261209/logs/%x-%j.err
# Restore the IXI vessel labels purged from SCRATCH (9 Dec 2026: labelsTr holds 50 of 170) from the STORE archive into a
# NEW folder IXI/labelsTr_restored_20261209 (the original labelsTr is not touched). Only labelsTr members are extracted.
set -eo pipefail
A=/lustre/fsstor/projects/rech/vnc/upz25mj/datasets-originals-20261105/IXI.tar.zst
D=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets/IXI/labelsTr_restored_20261209
T=$SCRATCH/tmp/ixi-labels-$SLURM_JOB_ID
[ -e "$D" ] && { echo "$D exists" >&2; exit 3; }
mkdir -p "$T"
echo "=== $(date -Is) extract"
tar --zstd -xf "$A" -C "$T" --wildcards '*labelsTr/*'
src=$(find "$T" -type d -name labelsTr | head -1)
echo "found $src with $(ls "$src" | wc -l) files"
mv "$src" "$D"; rm -rf "$T"
echo "restored $(ls "$D" | wc -l) labels to $D"
echo "=== $(date -Is) done"
