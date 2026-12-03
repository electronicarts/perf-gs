# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for the extensible geometry prior registry, ZipDepth integration,
robust L1 scale-and-shift alignment, and precomputed GT depth/normal loading."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from trainer.common.geometry_math import oct_decode
from trainer.data.colmap import load_colmap
from trainer.data.geometry_priors import (
    GeometryPrediction,
    ZipDepthPredictor,
    align_monocular_depth,
    available_geometry_predictors,
    create_geometry_predictor,
    fit_scale_shift_l1,
    prepare_scene_geometry_targets,
    register_geometry_predictor,
    resolve_zipdepth_paths,
)
from trainer.data.synthetic_geometry import write_synthetic_geometry_colmap_scene


def test_l1_scale_shift_recovers_affine_disparity_despite_outliers() -> None:
    rng = np.random.default_rng(42)
    true_z = rng.uniform(1.2, 8.0, size=200)
    true_disp = 1.0 / true_z
    # Simulate uncalibrated ZipDepth inverse depth: raw = (true_disp - 0.12) / 3.4
    raw_pred = (true_disp - 0.12) / 3.4
    # Corrupt 15% of sparse points with gross occlusion outliers.
    corrupted_z = true_z.copy()
    corrupted_z[:30] = rng.uniform(15.0, 40.0, size=30)

    s, t = fit_scale_shift_l1(raw_pred, 1.0 / corrupted_z)
    assert s == pytest.approx(3.4, rel=1e-2)
    assert t == pytest.approx(0.12, abs=1e-2)

    h, w = 24, 32
    dense_z = np.linspace(1.5, 6.0, h * w, dtype=np.float32).reshape(h, w)
    dense_raw = ((1.0 / dense_z) - 0.12) / 3.4
    ys = rng.integers(0, h, size=120)
    xs = rng.integers(0, w, size=120)
    uv = np.stack([xs, ys], axis=-1).astype(np.float32)
    aligned, valid = align_monocular_depth(
        dense_raw, space="disparity", sparse_uv=uv, sparse_z=dense_z[ys, xs], scene_extent=3.0
    )
    assert np.all(valid)
    np.testing.assert_allclose(aligned, dense_z, rtol=1e-3, atol=1e-3)


def test_extensible_predictor_registry_supports_custom_models() -> None:
    assert "zipdepth" in available_geometry_predictors()
    assert "precomputed" in available_geometry_predictors()

    class _DummyPredictor:
        name = "dummy_custom"

        def __init__(self, *, scene_dir=None, model_path="") -> None:
            self.scene_dir = scene_dir
            self.model_path = model_path

        def predict(self, rgb_srgb: np.ndarray, *, image_name: str = "", camera=None) -> GeometryPrediction:
            h, w = rgb_srgb.shape[:2]
            return GeometryPrediction(depth=np.full((h, w), 0.25, dtype=np.float32), space="disparity")

    register_geometry_predictor("dummy_custom", _DummyPredictor)
    inst = create_geometry_predictor("dummy_custom", model_path="weights.bin")
    assert inst.name == "dummy_custom"
    pred = inst.predict(np.zeros((16, 20, 3), dtype=np.float32))
    assert pred.depth.shape == (16, 20)
    assert pred.space == "disparity"


def test_precomputed_predictor_and_colmap_preparation_roundtrip(tmp_path: Path) -> None:
    scene_dir = write_synthetic_geometry_colmap_scene(
        tmp_path / "synth_gt", width=40, height=32, n_views=4, n_init_points=80
    )
    dataset = load_colmap(scene_dir, downsample=1)
    srgb = [
        cv2.cvtColor(cv2.imread(str(dataset.image_dir / e.image_name)), cv2.COLOR_BGR2RGB).astype(np.float32)
        / 255.0
        for e in dataset.images
    ]
    packed = prepare_scene_geometry_targets(
        scene_dir=scene_dir,
        colmap_scene=dataset,
        train_indices=[1, 2, 3],
        targets_srgb=srgb,
        width=40,
        height=32,
        model_name="precomputed",
    )
    assert set(packed.keys()) == {1, 2, 3}
    sample = packed[1]
    assert sample.shape == (32, 40, 4) and sample.dtype == np.float32
    assert float(np.max(sample[..., 0])) > 1.5
    normals, valid_n = oct_decode(sample[..., 2:])
    assert np.count_nonzero(valid_n) > 400
    assert np.all(normals[valid_n, 2] < 0.0)


def test_zipdepth_predictor_matches_upstream_inference_and_aligns_scene(tmp_path: Path) -> None:
    try:
        repo_dir, ckpt_path = resolve_zipdepth_paths()
    except FileNotFoundError:
        pytest.skip("ZipDepth checkout not available on this machine.")

    predictor = ZipDepthPredictor(device="cpu")
    example = repo_dir / "assets" / "examples" / "im0.jpg"
    if example.is_file():
        bgr = cv2.imread(str(example), cv2.IMREAD_COLOR)
        bgr_small = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_LINEAR)
        rgb_srgb = bgr_small[..., ::-1].astype(np.float32) / 255.0
        our_disp = predictor.predict(rgb_srgb).depth

        from zipdepth.inference.predictor import DepthInference

        upstream = DepthInference(str(ckpt_path), device="cpu", warmup_iters=0)
        ref_disp = upstream.infer_image(bgr_small)
        np.testing.assert_allclose(our_disp, ref_disp, rtol=1e-4, atol=1e-4)

    # Also verify full ZipDepth -> COLMAP alignment -> packed targets on a synthetic scene.
    scene_dir = write_synthetic_geometry_colmap_scene(
        tmp_path / "synth_zip", width=48, height=48, n_views=3, n_init_points=90
    )
    dataset = load_colmap(scene_dir, downsample=1)
    srgb = [
        cv2.cvtColor(cv2.imread(str(dataset.image_dir / e.image_name)), cv2.COLOR_BGR2RGB).astype(np.float32)
        / 255.0
        for e in dataset.images
    ]
    packed = prepare_scene_geometry_targets(
        scene_dir=scene_dir,
        colmap_scene=dataset,
        train_indices=[1, 2],
        targets_srgb=srgb,
        width=48,
        height=48,
        model_name="zipdepth",
    )
    assert set(packed.keys()) == {1, 2}
    for arr in packed.values():
        assert arr.shape == (48, 48, 4) and arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        valid_d = arr[..., 0] > 0.0
        assert np.count_nonzero(valid_d) > 48 * 48 // 2
        # Aligned depths must sit in the synthetic scene's physical depth range (~1.5..6.0).
        med_d = float(np.median(arr[valid_d, 0]))
        assert 1.0 < med_d < 8.0
