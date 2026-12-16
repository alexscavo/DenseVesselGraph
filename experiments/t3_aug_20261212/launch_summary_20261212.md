# Track A: T3 Scale Augmentation (`{0.71, 1.0, 1.41}`) + `--flip` + `--intensity-aug` — Launch Summary (12 Dec 2026)

## 1. Code Changes

- [`data/loaders/synthetic_mri.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/data/loaders/synthetic_mri.py): Added opt-in `intensity_aug: bool = False` to `SyntheticMRIDataset.__init__` / `__getitem__`. When `self.augment and self.intensity_aug and self.input_modality == 'raw_mra'`, clamps the normalized image to `[0, 1]`, applies random gamma in `[0.85, 1.15]` with `p = 0.5`, and multiplies by random contrast factor in `[0.90, 1.10]` (clamped `[0, 1]`) with `p = 0.5`, before subtracting `foreground_mean`. Default (`False`) is unchanged.
- [`scripts/node_heatmap_probe_20261030.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/node_heatmap_probe_20261030.py): Added `intensity_aug: bool = False` passthrough in `make_dataset(...)`.
- [`scripts/dense_graph_20261030.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/dense_graph_20261030.py) & [`scripts/dense_graph_traced_20261030.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/dense_graph_traced_20261030.py): Added `--intensity-aug` (`default=False`), wired into `make_dataset`, restored from `model.pt` `args` in `--evaluate-only`, and recorded in `final.json` when `True`.
- [`scripts/direction1_volume_decode_20261202.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/direction1_volume_decode_20261202.py): Added opt-in `--cpu-feat` so `0.355 mm` PARSE volumes (`up to (1155, 1155, 896)`) fit within 80 GB VRAM and 120,000 MiB host RAM (rolling GPU `D`-slab flushed in 16-slice chunks to fp16 host tensor; `num_workers=0` in `fuse()` when `cpu_feat=True` to avoid `fork()` copy-on-write duplication; early `del raw` / `del volume`; `.to(paths.device)` in `path_features()`).
- [`experiments/multidataset_continuous/plan.json`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/experiments/multidataset_continuous/plan.json): Backed up to [`plan.before-t3-aug-20261212.json`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/experiments/multidataset_continuous/plan.before-t3-aug-20261212.json) and `experiments/t3_aug_20261212/plan.json.backup`; added `PARSE-t3-aug` and `IXI-t3-aug` (test splits untouched).

### New Scripts & Slurm Configs
- Unit check: [`scripts/checks/check_intensity_aug_20261212.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/checks/check_intensity_aug_20261212.py)
- Cache builder & plan updater: [`scripts/t3_aug_data_20261212.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/t3_aug_data_20261212.py)
- Paired evaluation + bootstrap CIs: [`scripts/t3_aug_eval_20261212.py`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/scripts/t3_aug_eval_20261212.py)
- Slurm scripts:
  - [`cluster/jean_zay/t3_parse_cache_cpu.slurm`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/cluster/jean_zay/t3_parse_cache_cpu.slurm)
  - [`cluster/jean_zay/t3_ixi_cache_cpu.slurm`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/cluster/jean_zay/t3_ixi_cache_cpu.slurm)
  - [`cluster/jean_zay/t3_parse_decode_gpu.slurm`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/cluster/jean_zay/t3_parse_decode_gpu.slurm)
  - [`cluster/jean_zay/t3_ixi_decode_gpu.slurm`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/cluster/jean_zay/t3_ixi_decode_gpu.slurm)
  - [`cluster/jean_zay/t3_aug_20261212.sh`](file:///lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/cluster/jean_zay/t3_aug_20261212.sh)

## 2. Verification & Cache Builds

| Check / Build | Slurm Job | State (Elapsed) | Key Verified Results |
|---|---|---|---|
| `--intensity-aug` CPU unit check | `1772121` (`t3-chk-int`) | `COMPLETED` (`0:0`) | `ALL CHECKS PASSED`: `py_compile`, `intensity_aug=False` bit-identical, `intensity_aug=True` finite/bounded |
| `IXI-t3-aug` + `TopBrain 0.332 mm` CPU cache | `1772241` (`t3-ixi-cache`) | `COMPLETED` (`00:28:50`) | `12,288` train (`4,096` x `{0.3328, 0.46875, 0.6609}` mm, 123 pts), `2,961` val (`1.0x`, 26 pts), `val_patients_overlap=0`, `max_target_nodes=92`, `crop_mismatches=0`, `zero_share=0.0`; `TopBrainMRA_t4v2_iso0332_20261212` (`15` pts, `inside_mask_share=0.9815`) |
| `PARSE-t3-aug` + gate `0.355/0.705` CPU cache | `1772239` (`t3-parse-cache`) | `COMPLETED` (`01:36:30`) | `9,678` train (`3,226` x `{0.355, 0.500, 0.705}` mm: `2,418` artery + `808` empty, 57 pts), `1,024` val (`1.0x`, 8 pts), `gate_patients_overlap=0`, `max_target_nodes=72`, `crop_mismatches=0`, `zero_share=0.0`, `guide_to_gt_max_mm=0.25`; 15 gate vols at `0.355 mm` (`inside_mask_share=0.9795`) & `0.705 mm` (`inside_mask_share=0.9491`) |
| `plan.json` update (`IXI`, `PARSE`) | `1774238`, `1775255` | `COMPLETED` (`0:0`) | Both entries verified; PARSE gate `raw`/`seg` affine & shape mismatches `= 0` across native/`0355`/`0705` |
| GPU Smoke (`IXI-t3-aug` Stage 1 + Stage 2 + Decode) | `1774263` -> `1774264` -> `1774265` | `COMPLETED` (`00:02:15`, `00:02:48`, `00:01:05`) | Finite losses (`s1` 200 steps in `44.56s`, `6.7 GB`; `s2` 200 steps in `92.72s`, `9.6 GB`), `CHECK patch (113, 178, 71)` passed (`max P(edge) diff 5.45e-06`), `000001` `fuse 11s / total 22s / 5.5 GB`, `bidirectional_edges=True` & `radius_mm` verified |
| `0.355 mm` GPU `--cpu-feat --check` (`000150` `(1155,1155,896)`) | `1774807` (`t3-chk-0355`) | `COMPLETED` (`00:20:17`) | Passed after fixing COW (`1774266` OOM): `MaxRSS=81.59 GB`, `peak GPU=63.2 GB`, `CHECK patch (546, 1013, 555)` passed (`max P(edge) diff 1.32e-05`), `fuse 635s, total 1150s` |

## 3. Full Launch Job Table (`t3_aug_20261212.sh full`)

All training runs use `--sigma-radius-scale 0.5 --flip --intensity-aug` (Stage 1: 60k updates; Stage 2: 7.5k updates + `--radius-controls 6 --radius-weight 1.0`, `unet_wide`, seed `364505`). All decodes use `--save-radius --bidirectional-edges`.

| JobID | Name | Partition | Time Limit | Dependency | Role & Output Root |
|---|---|---|---|---|---|
| `1775567` | `t3p-s1` | `gpu_p6` | `04:30:00` | — | PARSE `t3_aug` Stage 1 (`PARSE-t3-aug/spline6_unet_wide_t3_aug_r1212`) |
| `1775568` | `t3p-s2` | `gpu_p6` | `01:45:00` | `afterok:1775567` | PARSE `t3_aug` Stage 2 + patch eval (`PARSE-t3-aug/traced_unet_wide_t3_aug_r1212`) |
| `1775569` | `t3p-dec` | `gpu_p6` | `02:00:00` | `afterok:1775568` | PARSE `t3_aug` decode: 8 val + 15 gate (`1.0x`, `1.41x`) + joint radius (`$SCRATCH/experiments/gnbm/t3_aug_20261212/parse_decode/t3_aug`) |
| `1775570` | `t3p-dec071` | `gpu_p6` | `04:30:00` | `afterok:1775568` | PARSE `t3_aug` decode: 15 gate `0.71x` (`0.355 mm`, `--cpu-feat`) (`.../parse_decode/t3_aug/gate_071`) |
| `1775571` | `t3sig-rob` | `gpu_p6` | `05:00:00` | — | Existing PARSE `sig` decode on 15 gate `1.41x` & `0.71x` (`.../parse_decode/sig`) |
| `1775572` | `t3i-s1` | `gpu_p6` | `05:15:00` | — | IXI `t3_aug` Stage 1 (`IXI-t3-aug/spline6_unet_wide_t3_aug_r1212`) |
| `1775573` | `t3i-s2` | `gpu_p6` | `02:30:00` | `afterok:1775572` | IXI `t3_aug` Stage 2 + patch eval (`IXI-t3-aug/traced_unet_wide_t3_aug_r1212`) |
| `1775574` | `t3i-dec` | `gpu_p6` | `01:30:00` | `afterok:1775573` | IXI `t3_aug` decode: 26 val + 16 train16 + joint radius + 15 TopBrain (`tb_native`/`tb_iso0332`/`tb_iso0469`) (`.../ixi_decode/{t3_aug,topbrain_t3_aug}`) |
| `1775575` | `t3iso-tb` | `gpu_p6` | `00:45:00` | — | Existing IXI `iso_sig` decode on 15 TopBrain (`tb_native`/`tb_iso0332`/`tb_iso0469`) (`.../ixi_decode/topbrain_iso_sig`) |
| `1775576` | `t3-eval` | `cpu_p1` | `02:00:00` | `afterok:1775569:1775570:1775571:1775574:1775575` | Paired bootstrap evaluation (`experiments/t3_aug_20261212/t3_aug_eval_20261212.json`) |

- Pre-existing bidirectional nominal baselines reused by `t3_aug_eval_20261212.py`:
  - PARSE `sig` (`8 val`, `15 gate 1.0x`): `/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/bidir_eval_20261212/parse_sig`
  - IXI `iso_sig` (`16 train16`, `26 val 1.0x`): `/lustre/fsn1/projects/rech/vnc/upz25mj/experiments/gnbm/bidir_eval_20261212/ixi_iso_sig`
- Logs directory: `/lustre/fswork/projects/rech/vnc/upz25mj/projects/DenseVesselGraph/experiments/t3_aug_20261212/logs/`
