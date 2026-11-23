#!/usr/bin/env bash
# CPU build of a 3D pretraining source for the E4-pilot (17 Nov 2026). Run from the repo root inside a CPU job
# (module arch/h100 pytorch-gpu/py3/2.3.1 + the fsn1 venv python, as simplify_caches_cpu.slurm).
#   roads   scripts/render_inputs_20261117.py roads -> render_graph_sources_20261116.py -> entry Roads3D -> 2 mm -> Roads3D-simp2
#   leaves  (input exported by scripts/prepare_native2d_leaves_20261117.py) -> render -> Leaves3D -> 2 mm -> Leaves3D-simp2
#   legacy  scripts/render_legacy_projection_20261117.py (old MICCAI projection of the Plants3D patches)
#           -> Plants3DLegacy -> 2 mm -> Plants3DLegacy-simp2
# usage: sbatch ... --wrap "module ...; bash cluster/jean_zay/build_pretraining_sources_20261117.sh <roads|leaves|legacy>"
set -euo pipefail
PY=/lustre/fsn1/projects/rech/vnc/upz25mj/venvs/vascular-graph-extraction-h100-torch231/bin/python
D=/lustre/fsn1/projects/rech/vnc/upz25mj/datasets
R=$D/rendered_sources_20261116
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
src="$1"
case "$src" in
  roads)  "$PY" -u scripts/render_inputs_20261117.py roads
          "$PY" -u scripts/render_graph_sources_20261116.py --input "$D/render_inputs_20261117/roads" --name roads --output "$R/roads"
          root="$R/roads"; entry=Roads3D ;;
  leaves) "$PY" -u scripts/render_graph_sources_20261116.py --input "$D/render_inputs_20261117/leaves" --name leaves --output "$R/leaves"
          root="$R/leaves"; entry=Leaves3D ;;
  legacy) "$PY" -u scripts/render_legacy_projection_20261117.py
          root="$R/plants_legacy"; entry=Plants3DLegacy ;;
  *) echo "unknown source $src" >&2; exit 2 ;;
esac
LOCK=experiments/multidataset_continuous/plan.json.lock   # the builds run in parallel and all edit plan.json
flock "$LOCK" "$PY" -u scripts/pretraining_pilot_entries_20261116.py source --name "$entry" --root "$root"
"$PY" -u scripts/simplify_graph_caches_20261110.py --source "$root" --output "${root}_simp2mm" --min-edge-mm 2.0
flock "$LOCK" "$PY" -u scripts/simplify_graph_caches_20261110.py --plan-entry "$entry-simp2" --from-entry "$entry" --root "${root}_simp2mm"
echo "built $entry-simp2"
