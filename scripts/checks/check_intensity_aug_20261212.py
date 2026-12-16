#!/usr/bin/env python3
"""Unit tests for opt-in --intensity-aug (12 Dec 2026) and --cpu-feat decode flag."""
import py_compile
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from data.loaders.common import SamplePaths  # noqa: E402
from data.loaders.synthetic_mri import SyntheticMRIDataset  # noqa: E402


def check_syntax():
    files = [
        'data/loaders/synthetic_mri.py',
        'scripts/node_heatmap_probe_20261030.py',
        'scripts/dense_graph_20261030.py',
        'scripts/dense_graph_traced_20261030.py',
        'scripts/direction1_volume_decode_20261202.py',
    ]
    for rel in files:
        py_compile.compile(str(ROOT / rel), doraise=True)
    print(f'OK syntax: {len(files)} files')


def _make_fake_sample(tmp: Path, sid: str = 'sample_000001_0000'):
    raw_p = tmp / 'raw' / f'{sid}_data.nii.gz'
    seg_p = tmp / 'seg' / f'{sid}_seg.nii.gz'
    vtp_p = tmp / 'vtp' / f'{sid}_graph.vtp'
    spl_p = tmp / 'spline' / f'{sid}.npz'
    for p in (raw_p, seg_p, vtp_p, spl_p):
        p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    raw = torch.from_numpy(rng.uniform(0.0, 1.0, size=(64, 64, 64)).astype(np.float32))
    raw[0, 0, 0] = 0.0
    raw[0, 0, 1] = 1.0
    seg = torch.zeros((64, 64, 64), dtype=torch.float32)
    seg[20:30, 20:30, 20:30] = 1.0

    nodes = torch.tensor([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]], dtype=torch.float32)
    edges = torch.tensor([[0, 1]], dtype=torch.long)
    metric = np.eye(3, dtype=np.float32) * 32.0
    guides = np.linspace([0.25, 0.25, 0.25], [0.75, 0.75, 0.75], 64, dtype=np.float32)[None]
    controls = np.linspace([0.25, 0.25, 0.25], [0.75, 0.75, 0.75], 8, dtype=np.float32)[None]
    curves = guides.copy()
    np.savez(
        spl_p,
        nodes=nodes.numpy(),
        edges=edges.numpy(),
        controls=controls,
        curves=curves,
        guides=guides,
        metric=metric,
        family=np.array('bspline'),
    )
    rec = SamplePaths(raw_p, seg_p, vtp_p, sid)

    def vol_reader(path):
        return raw.clone() if Path(path) == raw_p else seg.clone()

    def graph_reader(path):
        return nodes.clone(), edges.clone()

    return rec, vol_reader, graph_reader, raw


def check_intensity_aug():
    fg_mean = 0.33335259556770325
    with tempfile.TemporaryDirectory() as tmp:
        rec, vol_reader, graph_reader, raw = _make_fake_sample(Path(tmp))

        # 1. Bit-identical when intensity_aug=False (default) vs manual reference pipeline
        for aug, flp in ((False, False), (True, False), (True, True)):
            ds_def = SyntheticMRIDataset(
                [rec], augment=aug, flip=flp, zoom_range=None, spline_controls=8,
                foreground_mean=fg_mean, volume_reader=vol_reader, graph_reader=graph_reader,
                gaussian_noise_probability=0.0, rng=random.Random(999),
            )
            ds_off = SyntheticMRIDataset(
                [rec], augment=aug, flip=flp, intensity_aug=False, zoom_range=None, spline_controls=8,
                foreground_mean=fg_mean, volume_reader=vol_reader, graph_reader=graph_reader,
                gaussian_noise_probability=0.0, rng=random.Random(999),
            )
            assert ds_def.intensity_aug is False
            for _ in range(4):
                s_def = ds_def[0]
                s_off = ds_off[0]
                assert torch.equal(s_def[0][0], s_off[0][0]), (aug, flp)
                assert torch.equal(s_def[2][0], s_off[2][0]), (aug, flp)

            # With MONAI Gaussian noise enabled and matching torch/np seeds
            torch.manual_seed(42)
            np.random.seed(42)
            ds_noise_a = SyntheticMRIDataset(
                [rec], augment=aug, flip=flp, zoom_range=None, spline_controls=8,
                foreground_mean=fg_mean, volume_reader=vol_reader, graph_reader=graph_reader,
                rng=random.Random(77),
            )
            if ds_noise_a.intensity_transform is not None and hasattr(ds_noise_a.intensity_transform, 'set_random_state'):
                ds_noise_a.intensity_transform.set_random_state(seed=42)
            out_a = ds_noise_a[0][0][0]

            torch.manual_seed(42)
            np.random.seed(42)
            ds_noise_b = SyntheticMRIDataset(
                [rec], augment=aug, flip=flp, intensity_aug=False, zoom_range=None, spline_controls=8,
                foreground_mean=fg_mean, volume_reader=vol_reader, graph_reader=graph_reader,
                rng=random.Random(77),
            )
            if ds_noise_b.intensity_transform is not None and hasattr(ds_noise_b.intensity_transform, 'set_random_state'):
                ds_noise_b.intensity_transform.set_random_state(seed=42)
            out_b = ds_noise_b[0][0][0]
            assert torch.equal(out_a, out_b), f'Noise mismatch for aug={aug}, flip={flp}'

            # With augment=False, intensity_aug=True must be bit-identical to intensity_aug=False
            if not aug:
                ds_val_on = SyntheticMRIDataset(
                    [rec], augment=False, flip=flp, intensity_aug=True, zoom_range=None, spline_controls=8,
                    foreground_mean=fg_mean, volume_reader=vol_reader, graph_reader=graph_reader,
                    rng=random.Random(999),
                )
                assert torch.equal(ds_val_on[0][0][0], ds_off[0][0][0])

        # 2. Verify intensity_aug=True with augment=True is finite, bounded, and actually varies intensities
        # Use out-of-range raw voxels too to verify [0, 1] clamping
        raw_oob = raw.clone()
        raw_oob[1, 1, 1] = -0.25
        raw_oob[1, 1, 2] = 1.35

        def oob_reader(path):
            return raw_oob.clone() if Path(path) == rec.image else torch.zeros((64, 64, 64), dtype=torch.float32)

        ds_on_nonoise = SyntheticMRIDataset(
            [rec], augment=True, flip=True, intensity_aug=True, zoom_range=None, spline_controls=8,
            foreground_mean=fg_mean, volume_reader=oob_reader, graph_reader=graph_reader,
            gaussian_noise_probability=0.0, rng=random.Random(2026),
        )
        uniq_mins, uniq_maxs = set(), set()
        for _ in range(20):
            img = ds_on_nonoise[0][0][0]
            assert torch.isfinite(img).all()
            unshifted = img + fg_mean
            assert float(unshifted.min()) >= -1e-6 and float(unshifted.max()) <= 1.0 + 1e-6, (
                float(unshifted.min()), float(unshifted.max())
            )
            uniq_mins.add(round(float(unshifted.min()), 5))
            uniq_maxs.add(round(float(unshifted.max()), 5))
        assert len(uniq_maxs) > 1, f'contrast jitter did not vary max: {uniq_maxs}'

        ds_on_noise = SyntheticMRIDataset(
            [rec], augment=True, flip=True, intensity_aug=True, zoom_range=None, spline_controls=8,
            foreground_mean=fg_mean, volume_reader=oob_reader, graph_reader=graph_reader,
            rng=random.Random(2026),
        )
        for _ in range(10):
            img = ds_on_noise[0][0][0]
            assert torch.isfinite(img).all()
            assert float(img.min()) >= -fg_mean - 0.2 and float(img.max()) <= 1.0 - fg_mean + 0.2
        print('OK intensity_aug unit tests (bit-identical off/val, bounded & finite on)')


def check_cli_flags():
    for s in ('scripts/dense_graph_20261030.py', 'scripts/dense_graph_traced_20261030.py'):
        out = subprocess.check_output([sys.executable, str(ROOT / s), '--help'], text=True)
        assert '--intensity-aug' in out, f'--intensity-aug missing from {s} --help'
    out_dec = subprocess.check_output([sys.executable, str(ROOT / 'scripts/direction1_volume_decode_20261202.py'), '--help'], text=True)
    assert '--cpu-feat' in out_dec and '--bidirectional-edges' in out_dec
    print('OK CLI --help flags')


if __name__ == '__main__':
    check_syntax()
    check_intensity_aug()
    check_cli_flags()
    print('ALL CHECKS PASSED')
