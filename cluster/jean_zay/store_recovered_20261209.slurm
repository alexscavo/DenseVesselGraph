#!/usr/bin/env bash
#SBATCH --job-name=store-recovered
#SBATCH --account=vnc@cpu
#SBATCH --partition=archive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --output=experiments/backup_20261209/logs/%x-%j.out
#SBATCH --error=experiments/backup_20261209/logs/%x-%j.err
# Copy the recovered full datasets (IXI, BraVa, TubeTK: <name>_recovery.rar = one tar of <name>_raw + <name>_preprocessed,
# already rar-tested twice by whoever made them) from SCRATCH to STORE (9 Dec 2026; user: "move the stable version of
# the whole dataset in $STORE"). Per archive: copy to .<file>.partial, sha256 of source and copy must match, `rar t` on
# the STORE copy, then rename. The SCRATCH copies are left in place (removed only later, by hand, after use).
set -eo pipefail
RAR=$SCRATCH/tools/rar-7.23/rar
DEST=$STORE/datasets-recovered-20261209
mkdir -p "$DEST"
for d in IXI BraVa TubeTK; do
  src=$SCRATCH/datasets/$d/${d}_recovery.rar; out=$DEST/${d}_recovery.rar; part=$DEST/.${d}_recovery.rar.partial
  [ -e "$out" ] && { echo "$out exists, skip"; continue; }
  echo "=== $(date -Is) $d copy ($(stat -c %s "$src") bytes)"
  cp "$src" "$part"; cp "$SCRATCH/datasets/$d/.${d}_recovery.log" "$DEST/${d}_recovery.log"
  s1=$(sha256sum "$src" | cut -d' ' -f1); s2=$(sha256sum "$part" | cut -d' ' -f1)
  [ "$s1" = "$s2" ] || { echo "$d: sha256 MISMATCH $s1 $s2" >&2; exit 1; }
  "$RAR" t -inul "$part" && echo "$d: rar t OK" || { echo "$d: rar t FAILED" >&2; exit 1; }
  mv "$part" "$out"; echo "$s1  ${d}_recovery.rar" >> "$DEST/SHA256SUMS"
  echo "RESULT $d OK sha256=$s1 bytes=$(stat -c %s "$out")"
done
echo "=== $(date -Is) done"
