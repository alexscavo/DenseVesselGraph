#!/usr/bin/env bash
#SBATCH --account=vnc@cpu
#SBATCH --partition=archive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=experiments/backup_20261209/logs/%x-%j.out
#SBATCH --error=experiments/backup_20261209/logs/%x-%j.err
# Backup to STORE of what lives only on SCRATCH (9 Dec 2026; user: "please save somewhere everything that we need
# (trained models, competitor runs, run outputs and external downloads)"), plus the training caches in use.
# One zstd tar per call, written as .<name>.tar.zst.partial and renamed only after verification. Sources are only read.
# usage (DenseVesselGraph root): sbatch -J bk-<name> cluster/jean_zay/archive_backup_20261209.slurm <name> links|deref <base-dir> <members-file>
#   links  members = paths (dirs or files) relative to <base-dir>; symlinks stored AS LINKS; excludes from $EXCLUDES
#          (space-separated tar patterns, e.g. '*/runtime/*'). Checks: zstd -t; archive entries == find entries
#          (files + links + dirs, same excludes); tar --diff (content, size, mode, mtime, link targets); 8 random files cmp.
#   deref  members = individual FILE paths (the member builder already dropped dangling links, counted in its log);
#          symlinks FOLLOWED (patch content stored at the cache path). Checks: zstd -t; archived regular files == members;
#          no link entries; tar --diff --dereference; 8 random files cmp.
set -eo pipefail
NAME="$1"; MODE="$2"; BASE="$3"; MEMBERS="$(readlink -f "$4")"
test -n "$NAME" && test -d "$BASE" && test -s "$MEMBERS" && { [ "$MODE" = links ] || [ "$MODE" = deref ]; }
DEST="$STORE/backup-20261209"
LOGDIR="$SLURM_SUBMIT_DIR/experiments/backup_20261209/logs"
OUT="$DEST/$NAME.tar.zst"; PART="$DEST/.$NAME.tar.zst.partial"
mkdir -p "$DEST" "$LOGDIR"
test ! -e "$OUT" || { echo "refusing to overwrite $OUT" >&2; exit 1; }
rm -f "$PART"
cd "$BASE"
echo "START $(date -Is) name=$NAME mode=$MODE base=$BASE host=$(hostname) excludes='${EXCLUDES:-}'"
EXC=(); for e in ${EXCLUDES:-}; do EXC+=(--exclude="$e"); done
FEX=(); for e in ${EXCLUDES:-}; do FEX+=(-not -path "$e"); done
if [ "$MODE" = links ]; then
  src_files=$(while IFS= read -r p; do find "$p" -type f "${FEX[@]}"; done < "$MEMBERS" | wc -l)
  src_links=$(while IFS= read -r p; do find "$p" -type l "${FEX[@]}"; done < "$MEMBERS" | wc -l)
  src_dirs=$(while IFS= read -r p; do find "$p" -type d "${FEX[@]}"; done < "$MEMBERS" | wc -l)
  src_bytes=$(while IFS= read -r p; do find "$p" -type f "${FEX[@]}" -printf '%s\n'; done < "$MEMBERS" | awk '{s+=$1} END {printf "%d", s}')
  echo "SOURCE files=$src_files links=$src_links dirs=$src_dirs bytes=$src_bytes"
  tar "${EXC[@]}" --verbatim-files-from -T "$MEMBERS" -cf - | zstd -q -T4 -3 -o "$PART"
else
  src_files=$(wc -l < "$MEMBERS"); src_links=0; src_dirs=0
  src_bytes=$(while IFS= read -r p; do stat -L -c %s "$p"; done < "$MEMBERS" | awk '{s+=$1} END {printf "%d", s}')
  echo "SOURCE member files=$src_files deref_bytes=$src_bytes"
  tar --dereference --hard-dereference --verbatim-files-from -T "$MEMBERS" -cf - | zstd -q -T4 -3 -o "$PART"
fi
echo "PACKED $(date -Is) bytes=$(stat -c %s "$PART")"
zstd -q -t "$PART"
zstd -dc "$PART" | tar -tvf - > "$LOGDIR/$NAME.listing.txt"
arc_files=$(grep -c '^-' "$LOGDIR/$NAME.listing.txt" || true)
arc_links=$(grep -c '^[lh]' "$LOGDIR/$NAME.listing.txt" || true)
arc_dirs=$(grep -c '^d' "$LOGDIR/$NAME.listing.txt" || true)
diff_status=OK
if [ "$MODE" = links ]; then
  zstd -dc "$PART" | tar "${EXC[@]}" -df - > "$LOGDIR/$NAME.diff.txt" 2>&1 || diff_status=DIFF
else
  zstd -dc "$PART" | tar --dereference -df - > "$LOGDIR/$NAME.diff.txt" 2>&1 || diff_status=DIFF
fi
TMPX="$SCRATCH/tmp/bk-$NAME-$SLURM_JOB_ID"; mkdir -p "$TMPX"
grep '^-' "$LOGDIR/$NAME.listing.txt" | awk '{ $1=$2=$3=$4=$5=""; sub(/^ +/, ""); print }' | shuf -n 8 > "$TMPX.list" || true
zstd -dc "$PART" | tar -xf - -C "$TMPX" --verbatim-files-from -T "$TMPX.list"
spot=OK
while IFS= read -r f; do
  if cmp -s "$TMPX/$f" "$BASE/$f"; then echo "SPOT OK $f"; else echo "SPOT FAIL $f"; spot=FAIL; fi
done < "$TMPX.list"
rm -rf -- "$TMPX" "$TMPX.list"
sha=$(sha256sum "$PART" | cut -d' ' -f1)
status=OK
if [ "$MODE" = links ]; then
  [ "$arc_files" = "$src_files" ] && [ "$arc_links" = "$src_links" ] && [ "$arc_dirs" = "$src_dirs" ] || status=MISMATCH
else
  [ "$arc_files" = "$src_files" ] && [ "$arc_links" = 0 ] || status=MISMATCH
fi
[ "$diff_status" = OK ] && [ "$spot" = OK ] || status=MISMATCH
if [ "$status" = OK ]; then mv "$PART" "$OUT"; echo "$sha  $NAME.tar.zst" >> "$DEST/SHA256SUMS"; else echo "verification failed; partial kept at $PART" >&2; fi
printf 'RESULT\t%s\t%s\tsrc_bytes=%s\tarc_bytes=%s\tfiles=%s/%s\tlinks=%s/%s\tdirs=%s/%s\tdiff=%s\tspot=%s\tsha256=%s\t%s\n' "$NAME" "$MODE" "$src_bytes" \
  "$(stat -c %s "$OUT" 2>/dev/null || stat -c %s "$PART")" "$src_files" "$arc_files" "$src_links" "$arc_links" "$src_dirs" "$arc_dirs" "$diff_status" "$spot" "$sha" "$status"
echo "END $(date -Is)"
[ "$status" = OK ]
