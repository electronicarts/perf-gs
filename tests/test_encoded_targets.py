# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for --image-residency encoded: raw bytes in RAM, bounded LRU, prefetch order."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from trainer.backend.render.targets import TargetImages
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap_image
from trainer.data.dataset import simple_camera
from trainer.data.targets import TargetDataset, _EncodedFloatTargets
from trainer.frontend.app import _TargetPrefetcher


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


def test_encoded_targets_match_loader_and_packed_upload(tmp_path) -> None:
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    rgba = rng.integers(0, 256, (12, 16, 4), dtype=np.uint8)
    gray = rng.integers(0, 256, (12, 16), dtype=np.uint8)
    img16 = rng.integers(0, 65536, (12, 16, 3), dtype=np.uint16)
    Image.fromarray(rgb, mode="RGB").save(tmp_path / "rgb.png")
    Image.fromarray(rgba, mode="RGBA").save(tmp_path / "rgba.png")
    Image.fromarray(gray, mode="L").save(tmp_path / "gray.png")
    cv2.imwrite(str(tmp_path / "hdr16.png"), cv2.cvtColor(img16, cv2.COLOR_RGB2BGR))

    names = ["rgb.png", "rgba.png", "gray.png", "hdr16.png"]
    scene = _make_dataset(tmp_path, names, 16, 12)
    targets = TargetDataset(scene, 16, 12, use_alpha=False, residency="encoded")
    assert targets.encoded

    expected_bytes = sum((tmp_path / name).stat().st_size for name in names)
    stats = targets.host_image_bytes()
    assert stats == {
        "decoded_images_bytes": 0,
        "encoded_images_bytes": expected_bytes,
        "linear_cache_bytes": 0,
    }

    packer = TargetImages(None, None, None, 16, 12)  # type: ignore[arg-type]
    for i, entry in enumerate(scene.images):
        expected = load_colmap_image(entry, tmp_path, 16, 12, load_alpha=False)
        np.testing.assert_array_equal(targets.srgb[i], expected)
        np.testing.assert_array_equal(targets.packed(i), packer.pack(expected))

    _ = targets.linear(0)
    assert targets.host_image_bytes()["linear_cache_bytes"] == 0
    assert len(targets.srgb[1:3]) == 2
    assert targets.srgb[-1].shape == (12, 16, 3)
    with pytest.raises(IndexError):
        _ = targets.srgb[len(names)]

    targets_alpha = TargetDataset(scene, 16, 12, use_alpha=True, residency="encoded")
    np.testing.assert_array_equal(
        targets_alpha.srgb[1],
        load_colmap_image(scene.images[1], tmp_path, 16, 12, load_alpha=True),
    )
    np.testing.assert_array_equal(targets_alpha.packed(1), rgba)

    gt_dir = tmp_path / "gt"
    targets_alpha.write_ground_truths(gt_dir)
    np.testing.assert_array_equal(np.asarray(Image.open(gt_dir / "cam_00" / "gt.png")), rgb)
    np.testing.assert_array_equal(np.asarray(Image.open(gt_dir / "cam_01" / "gt.png")), rgba)


def test_encoded_lru_evicts_and_skips_oversized_entries() -> None:
    calls = []

    def decode(index: int) -> np.ndarray:
        calls.append(index)
        return np.full((2, 2, 3), index, dtype=np.float32)  # 48 bytes

    view = _EncodedFloatTargets(5, decode, max_bytes=96)
    _ = view[0]
    _ = view[1]
    assert view.cached_bytes() == 96
    _ = view[0]  # refresh index 0
    _ = view[2]  # evicts index 1
    assert view.cached_bytes() == 96
    _ = view[0]  # cache hit
    assert calls == [0, 1, 2]
    _ = view[1]  # evicted earlier, decodes again
    assert calls == [0, 1, 2, 1]

    tiny = _EncodedFloatTargets(2, decode, max_bytes=16)
    arr = tiny[0]
    assert arr.shape == (2, 2, 3)
    assert tiny.cached_bytes() == 0


def test_encoded_distorted_uint8_matches_within_rounding(tmp_path) -> None:
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(tmp_path / "dist.png")
    yy, xx = np.mgrid[0:16, 0:20].astype(np.float32)
    map_x = np.clip(xx * 0.9 + 1.0, 0.0, 19.0)
    map_y = np.clip(yy * 0.9 + 0.5, 0.0, 15.0)
    scene = _make_dataset(tmp_path, ["dist.png"], 20, 16, maps={"dist.png": (map_x, map_y)})

    targets = TargetDataset(scene, 20, 16, use_alpha=False, residency="encoded")
    expected = load_colmap_image(scene.images[0], tmp_path, 20, 16, load_alpha=False)
    np.testing.assert_array_equal(targets.srgb[0], expected)
    packed = targets.packed(0)
    assert packed.dtype == np.uint8 and packed.shape == (16, 20, 4)
    np.testing.assert_array_equal(packed[..., 3], 255)
    np.testing.assert_allclose(packed[..., :3].astype(np.float32) / 255.0, expected, atol=1.0 / 255.0 + 1e-6)


def test_target_prefetcher_preserves_exact_draw_order() -> None:
    expected_order = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
    it = iter(expected_order + [0] * 16)
    prefetcher = _TargetPrefetcher(
        decode=lambda index: np.array([index], dtype=np.uint8),
        draw_next=lambda: next(it),
        depth=4,
        workers=2,
    )
    try:
        got = [prefetcher.next() for _ in expected_order]
    finally:
        prefetcher.close()
    assert [idx for idx, _ in got] == expected_order
    assert [int(arr[0]) for _, arr in got] == expected_order
