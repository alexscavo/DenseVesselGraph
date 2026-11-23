#!/usr/bin/env bash
# Download ImageCAS (Kaggle xiaoweixumedicalai/imagecas, version 3, CC BY-NC 4.0) into STORE (20 Nov 2026).
# Kaggle serves every file wrapped in a zip container (<name>.kagglezip here). Each wrapper is downloaded whole (no
# resume: a re-generated wrapper is not byte-identical), checked (one member, named <name>, of exactly the size Kaggle
# lists), unpacked to <name>, and deleted. Rerunning skips parts already unpacked at the right size.
# Token: ~/.kaggle/access_token (bearer); it never appears on a command line or in the log.
set -uo pipefail
DST=/lustre/fsstor/projects/rech/vnc/upz25mj/datasets/ImageCAS/kaggle_v3
cd "$DST"
umask 027
HDR=$(mktemp "$DST/.hdr.XXXX"); chmod 600 "$HDR"; trap 'rm -f "$HDR"' EXIT
printf 'Authorization: Bearer %s\n' "$(tr -d '\n' < ~/.kaggle/access_token)" > "$HDR"
python3 - "$HDR" > files.tsv <<'PY'
import json, sys, urllib.request
hdr = open(sys.argv[1]).read().split(': ', 1)[1].strip()
token = None
while True:  # the listing is paginated (20 Nov 2026: the first run read page 1 only, 20 of 74 files)
    url = 'https://www.kaggle.com/api/v1/datasets/list/xiaoweixumedicalai/imagecas?pageSize=200' + (f'&pageToken={token}' if token else '')
    d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'Authorization': hdr}), timeout=120))
    for f in d['datasetFiles']:
        print(f"{f['name']}\t{f['totalBytes']}")
    token = d.get('nextPageToken')
    if not token:
        break
PY
check() {  # wrapper name size -> 0 if the wrapper is a zip holding exactly one member named like <name>, of <size> bytes
    python3 - "$1" "$2" "$3" <<'PY'
import os, sys, zipfile
try:
    z = zipfile.ZipFile(sys.argv[1]); m = z.infolist()
    ok = len(m) == 1 and os.path.basename(m[0].filename) == os.path.basename(sys.argv[2]) and m[0].file_size == int(sys.argv[3])
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
PY
}
echo "$(date) parts listed: $(wc -l < files.tsv)"
while IFS=$'\t' read -r name size; do
    if [[ "$(stat -c %s "$name" 2>/dev/null || echo 0)" == "$size" ]]; then echo "$(date) skip $name (done)"; continue; fi
    mkdir -p "$(dirname "$name")"
    enc=$(python3 -c "import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))" "$name")
    for attempt in 1 2 3 4 5; do
        if [[ -f "$name.kagglezip" ]] && { check "$name.kagglezip" "$name" "$size" || [[ "$(stat -c %s "$name.kagglezip")" == "$size" ]]; }; then break; fi
        rm -f "$name.kagglezip"
        echo "$(date) fetch $name ($size bytes), attempt $attempt"
        curl -sS -L --retry 3 --retry-delay 30 -H @"$HDR" -o "$name.kagglezip" \
            "https://www.kaggle.com/api/v1/datasets/download/xiaoweixumedicalai/imagecas/$enc" || sleep 60
    done
    if check "$name.kagglezip" "$name" "$size"; then
        member=$(python3 -c "import sys, zipfile; print(zipfile.ZipFile(sys.argv[1]).infolist()[0].filename)" "$name.kagglezip")
        unzip -p "$name.kagglezip" "$member" > "$name.part" && [[ "$(stat -c %s "$name.part")" == "$size" ]] \
            && mv "$name.part" "$name" && rm -f "$name.kagglezip" && echo "$(date) OK $name ($size bytes)" \
            || echo "$(date) FAILED to unpack $name"
    elif [[ -f "$name.kagglezip" && "$(stat -c %s "$name.kagglezip")" == "$size" ]]; then  # served unwrapped
        mv "$name.kagglezip" "$name" && echo "$(date) OK $name ($size bytes, unwrapped)"
    else
        echo "$(date) FAILED $name after 5 attempts"
    fi
done < files.tsv
ok=0; while IFS=$'\t' read -r name size; do [[ "$(stat -c %s "$name" 2>/dev/null || echo 0)" == "$size" ]] && ok=$((ok + 1)); done < files.tsv
echo "$(date) DONE: $ok of $(wc -l < files.tsv) parts complete"
