# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Host target residency: uint8 RGBA for 8-bit sources, float32 fallback otherwise."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from trainer.backend.render.targets import TargetImages
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap_image
from trainer.data.dataset import simple_camera
from trainer.data.targets import TargetDataset


def _make_dataset(tmp_path, names: list[str], width: int, height: int,
                  maps: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> ColmapDataset:
    cam = simple_camera(width=width, height=height, eye=(0.0, 0.0, 0.0),
                        target=(0.0, 0.0, 1.0), up=(0.0, 1.0, 0.0), fovy_degrees=60.0)
    entries = [
        ColmapImageEntry(
            image_id=i,
            image_name=name,
            camera=cam,
            undistort_maps=(maps or {}).get(name),
        )
        for i, name in enumerate(names, start=1)
    ]
    return ColmapDataset(
        images=entries,
        initial_points={
            "means": np.zeros((1, 3), np.float32),
            "log_scales": np.zeros((1, 3), np.float32),
            "rot_quats": np.array([[1.0, 0.0, 0.0, 0.0]], np.float32),
            "opacities": np.zeros(1, np.float32),
            "color_logits": np.zeros((1, 3), np.float32),
        },
        scene_extent=1.0,
        image_dir=tmp_path,
        downsample=1,
    )


def test_uint8_targets_share_packed_buffer_and_match_float_loader(tmp_path) -> None:
    rng = np.random.default_rng(12)
    rgb = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    rgba = rng.integers(0, 256, (12, 16, 4), dtype=np.uint8)
    gray = rng.integers(0, 256, (12, 16), dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(tmp_path / "rgb.png")
    Image.fromarray(rgba, mode="RGBA").save(tmp_path / "rgba.png")
    Image.fromarray(gray, mode="L").save(tmp_path / "gray.png")

    scene = _make_dataset(tmp_path, ["rgb.png", "rgba.png", "gray.png"], 16, 12)
    targets_rgb = TargetDataset(scene, 16, 12, use_alpha=False)
    packer = TargetImages(None, None, None, 16, 12)  # type: ignore[arg-type]

    assert targets_rgb.host_image_bytes() == {
        "decoded_images_bytes": 3 * 16 * 12 * 4,
        "linear_cache_bytes": 0,
    }
    for i, entry in enumerate(scene.images):
        raw = targets_rgb.raw(i)
        assert raw.dtype == np.uint8 and raw.shape == (12, 16, 4)
        np.testing.assert_array_equal(raw[..., 3], 255)
        assert packer.pack(raw) is raw
        expected = load_colmap_image(entry, tmp_path, 16, 12, load_alpha=False)
        actual = targets_rgb.srgb[i]
        assert actual.dtype == np.float32 and actual.shape == (12, 16, 3)
        np.testing.assert_array_equal(actual, expected)

    _ = targets_rgb.linear(0)
    assert targets_rgb.host_image_bytes()["linear_cache_bytes"] == 0
    assert len(targets_rgb.srgb[1:3]) == 2

    targets_alpha = TargetDataset(scene, 16, 12, use_alpha=True)
    assert targets_alpha.srgb[1].shape == (12, 16, 4)
    np.testing.assert_array_equal(targets_alpha.raw(1), rgba)
    np.testing.assert_array_equal(
        targets_alpha.srgb[1],
        load_colmap_image(scene.images[1], tmp_path, 16, 12, load_alpha=True),
    )

    out_rgb = tmp_path / "gt_rgb"
    targets_rgb.write_ground_truths(out_rgb)
    np.testing.assert_array_equal(np.asarray(Image.open(out_rgb / "cam_00" / "gt.png")), rgb)
    # Calling again skips existing files.
    targets_rgb.write_ground_truths(out_rgb)

    out_rgba = tmp_path / "gt_rgba"
    targets_alpha.write_ground_truths(out_rgba)
    np.testing.assert_array_equal(np.asarray(Image.open(out_rgba / "cam_01" / "gt.png")), rgba)


def test_uint16_targets_stay_float32_without_truncation(tmp_path) -> None:
    rng = np.random.default_rng(3)
    img16 = rng.integers(0, 65536, (8, 10, 3), dtype=np.uint16)
    cv2.imwrite(str(tmp_path / "hdr16.png"), cv2.cvtColor(img16, cv2.COLOR_RGB2BGR))

    scene = _make_dataset(tmp_path, ["hdr16.png"], 10, 8)
    targets = TargetDataset(scene, 10, 8, use_alpha=True)
    raw = targets.raw(0)
    expected = load_colmap_image(scene.images[0], tmp_path, 10, 8, load_alpha=True)
    assert raw.dtype == np.float32 and raw.shape == (8, 10, 3)
    np.testing.assert_array_equal(raw, expected)
    np.testing.assert_array_equal(targets.srgb[0], expected)
    assert targets.host_image_bytes()["decoded_images_bytes"] == 8 * 10 * 3 * 4


def test_distorted_uint8_target_remaps_in_uint8_and_matches_float_loader(tmp_path) -> None:
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(tmp_path / "dist.png")
    yy, xx = np.mgrid[0:16, 0:20].astype(np.float32)
    map_x = np.clip(xx * 0.9 + 1.0, 0.0, 19.0)
    map_y = np.clip(yy * 0.9 + 0.5, 0.0, 15.0)
    scene = _make_dataset(tmp_path, ["dist.png"], 20, 16, maps={"dist.png": (map_x, map_y)})

    targets = TargetDataset(scene, 20, 16, use_alpha=False)
    raw = targets.raw(0)
    assert raw.dtype == np.uint8 and raw.shape == (16, 20, 4)
    np.testing.assert_array_equal(raw[..., 3], 255)
    expected = load_colmap_image(scene.images[0], tmp_path, 20, 16, load_alpha=False)
    np.testing.assert_allclose(targets.srgb[0], expected, atol=1.0 / 255.0 + 1e-6)
