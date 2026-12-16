# Graph file format `densevesselgraph/2` (decided 7 Dec 2026)

Status: DECIDED (user, 7 Dec 2026: "I agree with the proposed version of the format and with your recommendations").
Replaces `densevesselgraph-bspline/1` (17 Nov 2026), which `vessel_graph_tool.py` keeps reading.

## Principles

- **One lossless hub file per graph.** Predictions, ground truth and baselines all use it, so one tool converts,
  views and scores every graph. Every other format (VTK, Slicer markups, masks, GraphML, SWC, CSV) is produced
  from it by `scripts/vessel_graph_tool.py`, or imported into it.
- **Store what cannot be recomputed; compute the rest.** Degree, length, tortuosity and curvature are computed by
  the tool from the geometry, never stored.
- **Splines are the model's own.** A prediction's edge stores the controls the model's geometry head produced
  (after its own compression to 8 / 16 / ... controls), never controls refitted from samples.
- **Same schema for patches and volumes.** Only the grid and affine differ.

## Container

- `.json`: one graph. `.jsonl`: one graph per line (e.g. all validation patches of a run). `.json.gz` / `.jsonl.gz`:
  the same, gzipped.
- UTF-8, numbers as JSON numbers, coordinates as float (writers keep at least 6 significant digits).

## Top level

| key | type | meaning |
|---|---|---|
| `format` | `"densevesselgraph/2"` | required |
| `subject` | string | patient / volume id |
| `sample_id` | string or null | patch id (patch graphs only) |
| `dataset` | string | plan entry, e.g. `PARSE-simp2` |
| `source` | object | how the graph was made (below) |
| `units` | `"mm"` | required |
| `frame` | `"world RAS"` | coordinates are scanner (world) RAS mm, nibabel convention |
| `affine` | 4x4 list | voxel index (i, j, k, 1) -> world RAS mm of the grid the graph lives on (`grid_shape`) |
| `grid_shape` | [int, int, int] | voxel grid of that affine: the image for a volume, the patch (e.g. 64^3) for a patch |
| `image` | string or null | path of the image the affine comes from, if any (informative only) |
| `grid_origin_voxel` | [int, int, int] or null | for a patch: its start in the image grid |
| `nodes` | list | below |
| `edges` | list | below |
| `extra` | object | free metadata (optional) |

`source`:

| key | meaning |
|---|---|
| `kind` | `"prediction"`, `"gt"` or `"baseline"` |
| `method` | e.g. `"fuse-and-decode"`, `"patch decoding"`, `"Trexplorer Super"`, `"GT 2 mm"` |
| `run` | run / checkpoint name (prediction / baseline) |
| `operating_point` | e.g. `{"node": 0.20, "edge": 0.70}` or null |
| `postprocess` | text, e.g. `"traced-only candidates; every predicted node kept; 2 mm cleaning (simplify)"` |
| `created` | ISO date |
| `code` | script name (+ git commit or "uncommitted") |

For a synthetic patch with no scanner frame, `affine` is the voxel -> mm matrix with zero translation and `image` is
null.

## Nodes

`{"id": 0, "xyz": [x, y, z], "kind": "end", "score": 0.91, "radius": null, "extra": {}}`

- `id`: integers 0..N-1, contiguous, equal to the list position.
- `xyz`: world RAS mm.
- `kind`: `"boundary"` = where the graph is cut by the grid (patch face / image border); otherwise from the degree
  at write time: 0 `"isolated"`, 1 `"end"`, 2 `"other"`, >= 3 `"junction"`.
- `score`: model confidence (prediction / baseline) or null (GT). `radius`: mm or null. `extra`: optional.

## Edges

`{"u": 0, "v": 3, "score": 0.97, "traced": true, "geometry": {...}, "extra": {}}`

- `u`, `v`: node ids; the geometry runs from u to v. `u == v` is a closed loop.
- `score`: P(edge) or null. `traced`: true / false (candidate traced along the centreline map or nearest-neighbour
  fallback) or null when not applicable.
- `geometry` is one of:
  - `{"type": "bspline", "degree": 3, "knots": [...], "controls": [[x, y, z], ...]}`: clamped B-spline,
    `len(knots) == len(controls) + degree + 1`, knots non-decreasing in [0, 1], first / last `degree + 1` knots equal
    to 0 / 1; first control = `xyz[u]`, last control = `xyz[v]` (tolerance 1e-4 mm). Evaluate with scipy
    `BSpline(knots, controls, degree)(t)`, t in [0, 1]. The model's own splines are uniform; splices may carry
    interior knots of multiplicity 3 (C0 joints).
  - `{"type": "polyline", "points": [[x, y, z], ...]}`: >= 2 points, first = `xyz[u]`, last = `xyz[v]`; used for
    GT and for baselines that output polylines. Optional `"radii"`: one value per point (mm).

## Validation (implemented as `vessel_graph_tool.py validate`)

Required keys and types; ids contiguous; edge ends exist; geometry rules above (knot count, clamping,
monotonicity, endpoint tolerance, finite numbers); `kind` consistent with degree (except `boundary`); affine
invertible; `grid_shape` positive; all node xyz inside the grid (mapped through the inverse affine, tolerance 1 voxel)
-- reported as a warning, not an error.

## Converters (`vessel_graph_tool.py`)

Read: `/2`, `/1` (legacy), and importers to `/2`: our GT source graphs (`SourceGraph` directories), SWC, GraphML,
Trexplorer Super output trees. Write: `.vtp` (Slicer / ParaView; RAS or LPS), Slicer markups curves `.mrk.json`,
NIfTI centreline / tube mask (ITK-SNAP, Slicer), dense centreline (`.json` / `.graphml` / `.npz`), straight graph,
CSV node / edge tables, SWC, interactive HTML. Each export can sample splines at any spacing.
`compare` (14 Dec 2026): a prediction against a reference graph (e.g. the GT): the prediction's `.vtp` with per-point
distance to the reference and radius error (pred - reference, where a reference sample with a radius lies within 2 mm),
plus a summary (share within 2 mm, radius MAE / bias). Every view of a graph (vessels at their radius, the plain graph,
nodes only) is a viewer setting on this one `.vtp`; no separate file per view.

## How to use (DONE, 7 Dec 2026)

Code: `scripts/graph_format.py` (schema constants, read / write, `validate`, `upgrade_v1`, constructors `new_doc`, `node`,
`edge`, `polyline`, `bspline`, `source`) and `scripts/vessel_graph_tool.py` (commands below; `--help` has every
option). Python: base interpreter of `pytorch-gpu/py3/2.3.1` (numpy, scipy, nibabel; networkx for GraphML, plotly for
HTML, torch only to unpickle Trexplorer dumps).

```
T=scripts/vessel_graph_tool.py
$T validate graphs.jsonl.gz                                  # errors + warnings; exit 1 on any error
$T info graph.json
$T upgrade old-v1.json --image seg/000001.nii.gz --out g.json   # /1 volume -> /2 (patch: --start or --patch-index)
$T vtp g.json --lps --out g.vtp                              # 3D Slicer model (LPS); without --lps: RAS (ParaView)
$T markups g.json --group branch --spacing 1 --out g.mrk.json    # 3D Slicer markups curves (LPS)
$T mask g.json --tube --out g.nii.gz                         # ITK-SNAP / Slicer label map on the graph's own grid
$T mask g.json --dilate 1 --out g.nii.gz                     # centreline + 1-voxel ball
$T dense g.json --spacing 1 --out g.graphml                  # NetworkX: nx.read_graphml; also .json / .npz / .vtp
$T straight g.json --out g.graphml
$T csv g.json --out g-edges.csv                              # + g-edges-nodes.csv
$T swc g.json --spacing 1 --out g.swc
$T html g.json --out g.html
$T import-source SOURCES/graphs/adaptive/000273 --out gt.json            # GT as stored (seg found above the folder)
$T import-source SOURCES/graphs/adaptive/000273 --simplify 2.0 --out gt2.json  # the scorer's 2 mm GT
$T import-swc Brava/swc_files/BH0039.CNG.swc --swc-frame brava --image Brava/brains/BH0039.nii.gz --out b.json
$T import-graphml g.graphml --out g2.json
$T import-trexplorer val_compare_L500.pkl --all --source-root SOURCES --out trx.jsonl.gz
```

Any export works on a `.jsonl` with `--sample ID`, `--index i`, or `--all --out DIR`. Writers of new files: build the
document with `graph_format.new_doc(...)` and check it with `graph_format.validate(doc)` before saving
(`graph_format.write_docs`).

Checks: DONE, see "Implementation checks" at the end.

## Notes (implementation)

Choices made where the spec above is silent or ambiguous (7 Dec 2026):

1. **Required keys.** Errors when missing: `format`, `subject`, `source` (with `source.kind` in prediction / gt /
   baseline), `units`, `frame`, `affine`, `grid_shape`, `nodes`, `edges`; node `id`, `xyz`, `kind`; edge `u`, `v`,
   `geometry`. Warnings when missing: `sample_id`, `dataset`, `image`, `grid_origin_voxel`, and the other `source`
   keys. Optional: `extra`, node `score` / `radius` / `extra`, edge `score` / `traced` / `extra` (missing = null).
   Unknown top-level keys give a warning (free metadata belongs in `extra`). Writers of this tool always write every key.
2. **Extra validation rules.** The affine's last row must be [0, 0, 0, 1]; `frame` must be `"world RAS"`; radii must be
   >= 0; B-spline `degree` must be a positive integer with >= degree + 1 controls. Endpoint tolerance (1e-4 mm) applies
   to polyline first / last points as to B-spline controls.
3. **Inside the grid** means voxel coordinates (inverse affine, voxel centres at integers) within
   [-0.5 - 1, grid_shape - 0.5 + 1]; outside is a warning.
4. **Closed loops** (`u == v`) count 2 towards the degree of their node (so a node carrying only a loop is `"other"`).
5. **Polyline geometry** is evaluated as the degree-1 B-spline through its points, parameterised by normalised arc
   length (consecutive duplicate points ignored for evaluation, kept in the file). Sampling at spacing s uses
   ceil(L / s) equal arc intervals for both geometry types (as the /1 tool did); polyline radii are interpolated
   linearly along the arc. Polyline curvature (features) is the turning angle at each interior point over the mean
   length of its two segments.
6. **`/1` upgrade.** World = /1 coordinates + A @ start + t (A, t from the image affine; start = 0 for a volume). The
   /2 affine is the image affine (volume) or the image affine translated to the patch start (patch, `grid_origin_voxel`
   = start, `grid_shape` 64^3 unless `--shape`). The /1 `voxel_to_mm` must match the image affine (1e-3), else an error.
   A /1 volume without `--image` is refused; a /1 patch without `--image` gets the synthetic frame (affine = voxel_to_mm,
   zero translation, `image` null). `source.kind` = prediction, `operating_point` = the /1 `thresholds`, `postprocess` =
   the /1 `stitching` text, `traced` = null; every other /1 key is kept under `extra`.
7. **Radii units on import.** Source graphs (`import-source`): our own source graphs store VVG radii in voxels, the PARSE
   sources in mm (`provenance.json`: "radius in mm"). Default `--radius-unit auto`: mm if the dataset's
   `provenance.json` says so, else radii are not imported (null) with a note; `--radius-unit voxel` multiplies by the
   geometric-mean voxel size. Trexplorer radii (voxels) and BRAVA SWC radii (tracer units / 0.62 = voxels) are
   multiplied by the geometric-mean voxel size: approximate for anisotropic voxels.
   `--radius-from-seg SEG` (14 Dec 2026) replaces the VVG radii by the 3^3 max-filtered EDT (mm) of SEG at each point:
   the radius the IXI T1 models are trained and scored on (pass the native seg). IXI's VVG radii are unusable here:
   imported as voxels, IXI 000019 had at least one point without a radius (median NaN; extent and cause not checked).
8. **Node kinds on import.** From the degree; a source-graph node with `isAtSampleBorder` true becomes `"boundary"`.
   Source-graph node ids are kept in `extra.source_id`, SWC ids / types in `extra.swc_id` / `swc_type` (edge
   `extra.swc_type`: majority type of its interior points), Trexplorer point ids in `extra.trexplorer_id`.
9. **Importers that contract point graphs** (SWC, Trexplorer, GraphML `--contract`): nodes = points of degree != 2,
   edges = the chains between them; a cycle with no such point becomes a closed loop on its smallest point id.
   Trexplorer's graph is made undirected first (as `parse_volume_edges_20261130.tree_volume`), self-links dropped.
10. **`--simplify 2.0` (scorer GT).** Same construction as `stitch_volume_20261112.volume_gt_dense` + `simplify(g, 2.0)`
    + `Volume.graph()` (as `stitch_select_20261202.gt_of`); coordinates mapped back to world by adding the affine
    translation. No radii (the simplification does not carry them).
11. **GraphML.** Dense / straight GraphML written by this tool now carries graph attributes `affine`, `grid_shape` (JSON
    text), `subject`, `source_kind`, `source_method`, and link attributes `edge` / `step` / `src` (edge id, position
    along the edge, start point of the link), so `import-graphml` restores
    node ids, edge order and orientation. A simple GraphML graph cannot hold two direct links between the same two
    points: parallel edges with no interior sample (straight export, or dense with spacing above their length) collapse.
    Node scores survive only through the straight GraphML (-1 = null).
12. **SWC export.** x y z in the file's frame (world RAS; `--lps` for LPS), radius per point (stored radii, else
    `--default-radius`, 0.5 mm). Each connected component is rooted at its first end node (type 1; others type 3) and
    walked breadth-first. **Graphs with loops are approximated**: an edge reaching an already written node (or a closed
    loop) is written up to its last point, which becomes a separate point at that node's position not linked to it; the
    file header says how many edges were cut and the tool warns. Example: the IXI-simp2-000001 stitched graph has 31 such
    edges.
13. **Slicer markups.** Schema `markups-schema-v1.0.3`, one open `Curve` per edge (`--group edge`, names
    `edge i (u-v)`) or per branch through degree-2 nodes (`--group branch`), control points every `--spacing` mm, always
    written in LPS with `coordinateSystem: "LPS"`. Thousands of curves load slowly in Slicer: for a whole volume graph
    the `.vtp` model is the better view; markups suit inspecting or editing a few vessels. Loading in Slicer itself was
    not tested here (no Slicer on Jean Zay); the files pass Slicer's JSON schema.
14. **Masks.** On the graph's own grid (affine + grid_shape; `--image` rasterises on that image's grid instead). `--tube`
    marks voxels whose centre lies within the stored radius (mm, world distance) of a sample (spacing <= 0.25 mm), plus
    the centreline voxels. `--dilate r` (voxels) is applied after.
15. **NaN.** Never written (JSON has no NaN): a missing score / radius is null; inside the tool null reads as NaN.

## Implementation checks (DONE, 7 Dec 2026)

`scripts/checks/check_graph_format_v2_20261207.py`, CPU job 1413530 (`cluster/jean_zay/check_graph_format_v2_cpu.slurm`,
5 min); results `experiments/graph_format_v2_20261207/results-a-b-c-d.json`, files under
`$SCRATCH/experiments/gnbm/graph_format_v2_20261207/job-1413530/`. GraphML round trips of polyline graphs were re-run on
the login node after the `src` link attribute was added (the job ran before it).

- **a. Round trips.** `/2` write -> read identical for `.json`, `.json.gz`, `.jsonl`, `.jsonl.gz`, and
  `VesselGraph.from_doc(doc).to_doc() == doc` (IXI B-spline graph, PARSE GT, Trexplorer, BRAVA polyline graphs).
  GraphML dense (1 mm and 5 mm) and straight export -> import: same nodes, same edges in the same order and orientation,
  max point difference <= 5e-13 mm, on all four graphs. `/1` IXI-simp2-000001 upgraded with its seg: 0 errors, 0
  warnings; its vtp (`--lps`) vs the `/1` path's (`--image --lps`): 6,167 points each, max point difference 0.0 mm
  (same text); the `/1` path's vtp is byte-identical to the one the tool wrote before this change. A corrupted copy
  (knot dropped, wrong kind, broken id) fails `validate` with exit status 1.
- **b. PARSE GT 000273** (`import-source`): 1,864 nodes, 1,863 edges, all with radii (mm); 0 errors, 0 warnings. Nodes
  and polylines identical to `audit_synthetic_mri_grid.SourceGraph` (max difference 0.0 mm). Of 35,473 samples (nodes
  + every 0.5 mm), 99.98% lie in the seg dilated by a 1-voxel ball (6-connectivity), 100% with a 3x3x3 cube, 95.5% in
  the undilated seg. `--simplify 2.0`: 1,743 nodes / 1,742 edges, identical to `stitch_volume_20261112.volume_gt(.., 2.0)`
  (max difference 0.0 mm).
- **c. Trexplorer fidelity.** The 8 PARSE validation trees imported to `/2` (all valid), rebuilt into the scorer's
  `Volume` as `parse_volume_edges_20261130.py` does and re-scored (raw / protected / gtrule vs the 2 mm GT, raw vs the
  original GT): every per-volume count (node / edge TP and totals, centreline, beta0 / beta1, curve samples) equals the
  saved `volume_edges_val_traced_unet_wide_long_r1128.json`, so node and edge F1 are reproduced exactly on 8 / 8 volumes
  (e.g. 000273 raw vs gt2: node F1 0.1064, edge F1 0.0470).
- **d. Exporters.** All of info, vtp (RAS, LPS), markups (edge, branch), mask (centreline, dilate 1, tube), dense
  (.json / .graphml / .npz / .vtp), straight (.json / .graphml / .vtp), features / csv, swc, html run without error on
  the IXI B-spline graph and the PARSE GT polyline graph; mask affine and shape equal the graph's. All four `.mrk.json`
  files validate against Slicer's `markups-schema-v1.0.3.json` (jsonschema). Not tested: loading in 3D Slicer itself
  (no Slicer on Jean Zay). BRAVA BH0039 SWC (`--swc-frame brava`): 144 nodes, 143 edges with radii, valid, 99.99% of
  0.5 mm samples inside the brain mask dilated by 1 voxel; SWC export -> import: same 144 nodes / 143 edges (max node
  difference 5e-7 mm, the 6-decimal SWC text). The IXI graph's SWC export cut 31 loop edges (warned).
