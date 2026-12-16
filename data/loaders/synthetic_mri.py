"""SyntheticMRI NIfTI/VTP dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from data.augmentations import (
    normalize_voxel_coordinates,
    rotate_coordinates,
    rotate_volume,
    zoom_coordinates,
    zoom_volume,
)
from data.loaders.common import DatasetSample, SamplePaths
from data.loaders.discovery import discover_synthetic_mri
from data.loaders.io import read_nifti, read_vtp_graph


def select_capped_records(
    records: Sequence[SamplePaths],
    max_samples: Optional[int],
    *,
    mode: str = "first",
    seed: int = 0,
    split: str = "train",
):
    """Select a stable capped subset without depending on filesystem order."""
    records = list(records)
    if max_samples is None:
        return records
    if max_samples <= 0:
        raise ValueError("max_samples must be positive or None")
    if mode == "first":
        return records[:max_samples]
    if mode != "seeded_random":
        raise ValueError("sample_cap_selection must be first or seeded_random")

    def ranking_key(record: SamplePaths):
        payload = "{}\0{}\0{}".format(int(seed), split, record.sample_id)
        return (hashlib.sha256(payload.encode("utf-8")).digest(), record.sample_id)

    selected = sorted(records, key=ranking_key)[:max_samples]
    # Dataset order remains predictable; randomness affects membership only.
    return sorted(selected, key=lambda record: record.sample_id)


def _build_training_intensity_transform(
    noise_probability: float,
    noise_max_std: float,
    clamp_range,
):
    try:
        from monai.transforms import Compose, Lambda, RandGaussianNoise
    except ImportError as error:
        raise ImportError(
            "SyntheticMRI training requires MONAI Compose, RandGaussianNoise and Lambda"
        ) from error
    transforms = []
    if noise_probability > 0:
        transforms.append(
            RandGaussianNoise(prob=noise_probability, std=noise_max_std, mean=0)
        )
    if clamp_range is not None:
        low, high = (float(value) for value in clamp_range)
        transforms.append(Lambda(lambda image: image.clamp(low, high)))
    return Compose(transforms)


class SyntheticMRIDataset(Dataset):
    """Load native 3D image, segmentation, and graph triplets."""

    def __init__(
        self,
        records: Sequence[SamplePaths],
        *,
        image_size=(64, 64, 64),
        foreground_mean: float = 0.33335259556770325,
        coordinate_space: str = "normalized",
        augment: bool = False,
        rotate_90: bool = True,
        flip: bool = False,
        intensity_aug: bool = False,
        zoom_range=(0.6, 1.0),
        gaussian_noise_probability: float = 0.35,
        gaussian_noise_max_std: float = 0.015,
        clamp_range=None,
        domain_label: int = 1,
        volume_reader=read_nifti,
        graph_reader=read_vtp_graph,
        intensity_transform=None,
        rng=None,
        spline_controls=None,
        spline_family='bspline',
        input_modality='raw_mra',
    ):
        if input_modality not in {'raw_mra', 'vessel_mask'}:
            raise ValueError('input_modality must be raw_mra or vessel_mask')
        self.input_modality = input_modality
        if coordinate_space not in {"normalized", "voxel"}:
            raise ValueError("coordinate_space must be 'normalized' or 'voxel'")
        if len(image_size) != 3 or any(int(value) <= 0 for value in image_size):
            raise ValueError(f"Invalid image_size: {image_size}")
        self.records = list(records)
        self.image_size = tuple(int(value) for value in image_size)
        self.foreground_mean = float(foreground_mean)
        self.coordinate_space = coordinate_space
        self.augment = bool(augment)
        self.spline_controls = spline_controls
        self.spline_family = spline_family
        if spline_controls is not None and self.augment and zoom_range is not None:
            raise ValueError('Spline augmentation currently supports quarter-turn rotations and image noise; disable zoom')
        self.rotate_90 = bool(rotate_90)
        # Random axis flips (13 Nov 2026), opt-in: with augment, each axis is flipped with probability 1/2 after the quarter
        # turns. Off by default, and no random number is drawn when off, so default runs are unchanged.
        self.flip = bool(flip)
        self.intensity_aug = bool(intensity_aug)
        self.zoom_range = (
            None
            if zoom_range is None
            else (float(zoom_range[0]), float(zoom_range[1]))
        )
        if self.zoom_range is not None and (
            self.zoom_range[0] <= 0 or self.zoom_range[1] < self.zoom_range[0]
        ):
            raise ValueError(f"Invalid zoom_range: {self.zoom_range}")
        if not 0.0 <= float(gaussian_noise_probability) <= 1.0:
            raise ValueError("gaussian_noise_probability must lie in [0,1]")
        if float(gaussian_noise_max_std) < 0:
            raise ValueError("gaussian_noise_max_std must be non-negative")
        self.domain_label = int(domain_label)
        self.volume_reader = volume_reader
        self.graph_reader = graph_reader
        self.rng = rng if rng is not None else random
        self.intensity_transform = (
            intensity_transform
            if intensity_transform is not None or not self.augment or self.input_modality == 'vessel_mask'
            else _build_training_intensity_transform(
                float(gaussian_noise_probability),
                float(gaussian_noise_max_std),
                clamp_range,
            )
        )
        if self.input_modality == 'vessel_mask':
            self.intensity_transform = None

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> DatasetSample:
        record = self.records[index]
        mask = self.volume_reader(record.segmentation).float()
        if self.input_modality == 'vessel_mask':
            if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
                raise ValueError(f'Vessel-mask input must be finite and binary: {record.segmentation}')
            raw_image = mask
        else:
            raw_image = self.volume_reader(record.image).float()
        source_shape = tuple(int(value) for value in raw_image.shape[-3:])
        image = raw_image.unsqueeze(0)
        if self.input_modality == 'raw_mra':
            if self.augment and self.intensity_aug:
                # 12 Dec 2026, opt-in (--intensity-aug): mild gamma + contrast jitter on [0, 1] normalized image
                # before subtracting foreground_mean (training augmentation only; default False is unchanged).
                image = image.clamp(0.0, 1.0)
                if self.rng.random() < 0.5:
                    image = image.pow(self.rng.uniform(0.85, 1.15))
                if self.rng.random() < 0.5:
                    image = (image * self.rng.uniform(0.90, 1.10)).clamp(0.0, 1.0)
            image = image - self.foreground_mean
        segmentation = mask.unsqueeze(0) - 0.5
        sdf = None
        if getattr(self, 'sdf_target', False):  # 8 Dec 2026, opt-in (radius v1): precomputed (scripts/radius_sdf_cache_20261208.py)
            import numpy as np
            sdf = torch.from_numpy(np.load(record.graph.parent.parent / 'sdf' / f'{record.sample_id}_sdf.npy').astype(np.float32)).unsqueeze(0)
            if tuple(sdf.shape[-3:]) != tuple(segmentation.shape[-3:]):
                raise ValueError(f'SDF / segmentation shape mismatch: {record.sample_id}')
        context = context_line = None
        if getattr(self, 'context_stream', False):  # 10 Dec 2026, opt-in (T2 context stream): scripts/context_stream_20261210.py
            # cache: <split>/context/<id>.npz = image (64^3 float16, normalised like the patch, 4x the spacing, same centre)
            # and line (64^3 uint8, GT centreline rasterised on that grid). Same quarter turns / flips as the patch (both
            # grids are centred on the same point); no image noise on the context crop. Appended as input channel 1.
            import numpy as np
            if self.input_modality != 'raw_mra':
                raise ValueError('The context stream needs raw image input')
            with np.load(record.graph.parent.parent / 'context' / f'{record.sample_id}.npz', allow_pickle=False) as z:
                context = torch.from_numpy(z['image'].astype(np.float32)).unsqueeze(0) - self.foreground_mean
                context_line = torch.from_numpy(z['line'].astype(np.float32)).unsqueeze(0)
            if tuple(context.shape[-3:]) != self.image_size or tuple(context_line.shape[-3:]) != self.image_size:
                raise ValueError(f'Context crop shape mismatch: {record.sample_id}')
        nodes, edges = self.graph_reader(record.graph)

        if tuple(image.shape[-3:]) != self.image_size:
            image = F.interpolate(
                image.unsqueeze(0),
                size=self.image_size,
                **({'mode': 'nearest'} if self.input_modality == 'vessel_mask' else {'mode': 'trilinear', 'align_corners': False}),
            ).squeeze(0)
        if tuple(segmentation.shape[-3:]) != self.image_size:
            segmentation = F.interpolate(
                segmentation.unsqueeze(0), size=self.image_size, mode="nearest"
            ).squeeze(0)

        nodes = nodes.float()
        if self.coordinate_space == "voxel":
            nodes = normalize_voxel_coordinates(nodes, source_shape)
        edges = edges.long()
        geometry = None
        if self.spline_controls is not None:
            import numpy as np
            path = record.graph.parent.parent/'spline'/f'{record.sample_id}.npz'
            with np.load(path, allow_pickle=False) as cache:
                family = str(cache['family'].item()) if 'family' in cache else 'bspline'
                if family != self.spline_family:
                    raise ValueError(f'Spline cache family mismatch: {record.sample_id}: {family} != {self.spline_family}')
                geometry = {key: torch.from_numpy(cache[key].copy()) for key in ('controls','curves','guides','metric')}
                if 'node_radius_mm' in cache.files:  # 7 Dec 2026, opt-in: only the thick-vessel pilot cache stores it (per node, mm)
                    geometry['node_radius_mm'] = torch.from_numpy(cache['node_radius_mm'].copy())
                if 'guide_radius_mm' in cache.files:  # 8 Dec 2026, opt-in: radius cache only (per guide point, mm)
                    geometry['guide_radius_mm'] = torch.from_numpy(cache['guide_radius_mm'].copy())
                if not np.allclose(cache['nodes'], nodes.numpy(), atol=1e-6) or not np.array_equal(cache['edges'], edges.numpy()):
                    raise ValueError(f'Spline cache / graph mismatch: {record.sample_id}')
            if geometry['controls'].shape != (len(edges), int(self.spline_controls), 3):
                raise ValueError('Spline cache control count mismatch')
            if source_shape != self.image_size:
                raise ValueError('Spline baseline requires native image size')

        if self.augment:
            turns = (
                tuple(self.rng.randint(0, 3) for _ in range(3))
                if self.rotate_90
                else (0, 0, 0)
            )
            shape_before_rotation = tuple(int(value) for value in image.shape[-3:])
            image = rotate_volume(image, turns)
            segmentation = rotate_volume(segmentation, turns)
            if sdf is not None:  # same exact quarter turns as the segmentation
                sdf = rotate_volume(sdf, turns)
            if context is not None:  # 10 Dec 2026: same quarter turns about the shared centre
                context, context_line = rotate_volume(context, turns), rotate_volume(context_line, turns)
            nodes = rotate_coordinates(
                nodes, turns, shape_before_rotation, allow_patch_faces=True
            )

            if geometry is not None:
                from data.spline_augmentation import rotate_spline_geometry
                geometry = rotate_spline_geometry(geometry, turns, shape_before_rotation)

            if self.flip:
                axes = tuple(self.rng.random() < 0.5 for _ in range(3))
                if any(axes):
                    shape = tuple(int(value) for value in image.shape[-3:])
                    dims = [d for d, f in zip((-3, -2, -1), axes) if f]
                    image = image.flip(dims)
                    segmentation = segmentation.flip(dims)
                    if sdf is not None:
                        sdf = sdf.flip(dims)
                    if context is not None:  # 10 Dec 2026: same flips about the shared centre
                        context, context_line = context.flip(dims), context_line.flip(dims)
                    # voxel index i -> size-1-i, i.e. normalized x -> (size-1)/size - x on flipped axes
                    sign = torch.tensor([-1.0 if f else 1.0 for f in axes], dtype=nodes.dtype)
                    shift = torch.tensor([(s - 1) / s if f else 0.0 for f, s in zip(axes, shape)], dtype=nodes.dtype)
                    nodes = nodes.clone()
                    nodes[:, :3] = nodes[:, :3] * sign + shift
                    if geometry is not None:
                        from data.spline_augmentation import flip_spline_geometry
                        geometry = flip_spline_geometry(geometry, axes, shape)

            if self.zoom_range is not None:
                zoom_factor = self.rng.uniform(*self.zoom_range)
                image = zoom_volume(image, zoom_factor, mode="nearest" if self.input_modality == 'vessel_mask' else "bilinear")
                segmentation = zoom_volume(segmentation, zoom_factor, mode="nearest")
                if sdf is not None:
                    raise ValueError('The SDF target does not support zoom (distances would change)')
                if context is not None:
                    raise ValueError('The context stream does not support zoom')
                nodes = zoom_coordinates(
                    nodes, zoom_factor, segmentation.shape[-3:],
                    allow_patch_faces=True,
                )
            if self.input_modality == 'raw_mra':
                image = self.intensity_transform(image)

        if self.input_modality == 'vessel_mask' and not ((image == 0) | (image == 1)).all():
            raise ValueError('Spatial augmentation changed a binary vessel-mask value')
        if geometry is not None and sdf is not None:  # 8 Dec 2026, opt-in (radius v1); geometry passes through collate
            geometry['sdf'] = sdf[0]
        if context is not None:  # 10 Dec 2026, opt-in (T2): after the patch's own intensity transform (its noise draws unchanged)
            image = torch.cat([image, context], 0)
            if geometry is None:
                raise ValueError('The context stream needs the spline geometry dict (context_line target)')
            geometry['context_line'] = context_line[0]

        return (
            [image],
            [segmentation],
            [nodes],
            [edges],
            [geometry],
            [self.domain_label],
        )


def sdf_target(segmentation, clip_in=32.0, clip_out=8.0, scale=8.0):
    """8 Dec 2026 (radius v1): truncated signed distance to the vessel wall of a (1, D, H, W) segmentation (vessel > 0),
    in voxels: negative inside (|value| at the centreline ~ radius), positive outside; clipped to [-clip_in, clip_out]
    and divided by scale. Reference / checks only: training reads the full-volume version precomputed by
    scripts/radius_sdf_cache_20261208.py (same definition; correct at the patch faces; the loader is too slow for EDT)."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    m = (segmentation[0] > 0).numpy()
    if not m.any():
        d = np.full(m.shape, clip_out, np.float32)
    elif m.all():
        d = np.full(m.shape, -clip_in, np.float32)
    else:
        d = distance_transform_edt(~m) - distance_transform_edt(m)
    return torch.from_numpy((np.clip(d, -clip_in, clip_out) / scale).astype(np.float32))


def build_synthetic_mri_dataset(
    root: Path | str,
    *,
    split: str,
    max_samples: Optional[int] = None,
    sample_cap_selection: str = "first",
    sample_cap_seed: int = 0,
    image_size=(64, 64, 64),
    foreground_mean: float = 0.33335259556770325,
    coordinate_space: str = "normalized",
    domain_label: int = 1,
    allow_direct_root: bool = True,
    patch_selection: str = "all",
    augment: Optional[bool] = None,
    **kwargs,
) -> SyntheticMRIDataset:
    records = discover_synthetic_mri(
        Path(root), split, allow_direct=allow_direct_root,
        patch_selection=patch_selection,
    )
    records = select_capped_records(
        records,
        max_samples,
        mode=sample_cap_selection,
        seed=sample_cap_seed,
        split=split.strip().lower(),
    )
    return SyntheticMRIDataset(
        records,
        image_size=image_size,
        foreground_mean=foreground_mean,
        coordinate_space=coordinate_space,
        augment=(split.strip().lower() == "train" if augment is None else augment),
        domain_label=domain_label,
        **kwargs,
    )


__all__ = [
    "SyntheticMRIDataset",
    "build_synthetic_mri_dataset",
    "select_capped_records",
]
