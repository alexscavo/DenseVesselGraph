#!/usr/bin/env python3
"""Targeted CPU verification for the 10 Dec 2026 scale-normalisation & radius-export fixes."""
import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def check_syntax():
    files = [
        'scripts/generate_synthetic_mri_dataset.py',
        'scripts/predict_volume_grid_20261112.py',
        'scripts/t4_resample_20261209.py',
        'scripts/vessel_graph_tool.py',
        'scripts/fuse_decode_export_20261207.py',
        'scripts/dense_graph_traced_20261030.py',
    ]
    for rel in files:
        py_compile.compile(str(ROOT / rel), doraise=True)
    print(f'OK syntax: {len(files)} files')


def check_nonzero_mad():
    from scripts.generate_synthetic_mri_dataset import normalize_vessel_image_nonzero

    rng = np.random.default_rng(0)
    # 1. Skull-stripped integer volume (80% zeros)
    vol_int = np.zeros((16, 16, 16), dtype=np.int16)
    mask = rng.random(vol_int.shape) < 0.2
    vol_int[mask] = rng.integers(50, 400, size=int(mask.sum()), dtype=np.int16)
    norm_i, thr_i = normalize_vessel_image_nonzero(vol_int)
    assert np.isfinite(thr_i) and thr_i > 0, thr_i
    assert norm_i.dtype == np.float32 and norm_i.min() >= 0.0 and norm_i.max() <= 1.0 + 1e-6
    assert np.all(norm_i[~mask] == 0.0)

    # 2. Skull-stripped sub-unit float volume (would crash int32 cast)
    vol_f = np.zeros((16, 16, 16), dtype=np.float32)
    vol_f[mask] = rng.uniform(0.1, 0.9, size=int(mask.sum())).astype(np.float32)
    norm_f, thr_f = normalize_vessel_image_nonzero(vol_f)
    assert np.isfinite(thr_f) and 0.1 < thr_f < 2.0, thr_f
    assert norm_f.min() >= 0.0 and norm_f.max() <= 1.0 + 1e-6
    assert float(norm_f[mask].mean()) > 0.25
    print(f'OK nonzero_mad: int thr={thr_i:.2f}, float thr={thr_f:.4f}')


def check_resampled_radius_scale():
    import vessel_graph_tool as VT

    native_aff = np.diag([-0.46875, -0.46875, 0.8, 1.0])
    new_aff = np.diag([-0.46875, -0.46875, 0.46875, 1.0])
    native_scale = float((0.46875 * 0.46875 * 0.8) ** (1.0 / 3.0))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        nat = tmp / 'native' / 'graphs' / 'adaptive' / '000001'
        nat.mkdir(parents=True)
        res = tmp / 'resampled'
        (res / 'graphs' / 'adaptive').mkdir(parents=True)
        link = res / 'graphs' / 'adaptive' / '000001'
        os.symlink(nat, link)
        (res / 'provenance.json').write_text(json.dumps({'native_voxel_radius_scale_mm': native_scale}))

        got_res = VT._radius_scale(link, 'voxel', new_aff)
        got_nat = VT._radius_scale(nat, 'voxel', native_aff)
        assert abs(got_res - native_scale) < 1e-6, (got_res, native_scale)
        assert abs(got_nat - native_scale) < 1e-6, (got_nat, native_scale)
    print(f'OK resampled radius scale: {got_res:.6f} mm (preserved across symlink)')


def check_bspline_radius_export():
    import graph_format as GF
    import vessel_graph_tool as VT
    import fuse_decode_export_20261207 as FE

    ctrl = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    kn = FE.knots(4)
    rad64 = np.linspace(0.5, 1.5, 64)
    graph = dict(
        nodes=np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        node_scores=[0.9, 0.8],
        node_radii=[0.5, 1.5],
        edges=[(0, 1, 0.95, True, kn, ctrl, rad64)],
    )
    aff = np.eye(4)
    aff[:3, 3] = [10.0, 20.0, 30.0]
    meta = dict(
        entry='PARSE-simp2', run='test', patient='000001', affine=aff, grid_shape=[64, 64, 64],
        image='seg/000001.nii.gz', node_t=0.2, edge_t=0.7, created='2026-12-10', code='test',
    )
    doc = FE.to_doc(graph, meta)
    errs, warns = GF.validate(doc)
    assert not errs, errs
    vg = VT.VesselGraph.from_doc(doc)
    r11 = vg.curve_radii(0, n=11)
    assert r11 is not None and r11.shape == (11,)
    assert np.allclose(r11, np.linspace(0.5, 1.5, 11), atol=1e-4), r11
    assert np.allclose(vg.node_radii, [0.5, 1.5], atol=1e-6), vg.node_radii
    print('OK bspline radius export & VesselGraph.curve_radii interpolation')


if __name__ == '__main__':
    check_syntax()
    check_nonzero_mad()
    check_resampled_radius_scale()
    check_bspline_radius_export()
    print('ALL CHECKS PASSED')
