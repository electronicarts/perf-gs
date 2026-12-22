# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training targets of a scene: decoded images, linear copies, ground-truth PNGs."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from trainer.common.color import srgb_to_linear
from trainer.data.colmap import ColmapDataset, load_colmap_target
from trainer.data.parallel import default_workers_numbers, map_ordered


def _u8_to_float_srgb(image: np.ndarray, channels: int) -> np.ndarray:
    import cv2
    src = image if channels == image.shape[2] else cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return cv2.multiply(src, (1.0 / 255.0,) * 4, dtype=cv2.CV_32F)


class _FloatTargets(Sequence[np.ndarray]):
    """Lazy float32 sRGB [0, 1] view over the single resident target list."""

    def __init__(self, images: list[np.ndarray], channels: list[int]) -> None:
        self._images = images
        self._channels = channels

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        image = self._images[index]
        count = self._channels[index]
        if image.dtype == np.uint8:
            return _u8_to_float_srgb(image, count)
        return image if image.shape[2] == count else np.ascontiguousarray(image[..., :count])


class TargetDataset:
    """Owns target loading, on-demand float/linear conversion, and ground-truth images."""

    def __init__(self, scene: ColmapDataset, width: int, height: int, use_alpha: bool) -> None:
        self._scene = scene
        self._width = width
        self._height = height
        self._use_alpha = use_alpha
        # Decoding is startup's long pole and OpenCV releases the GIL, so decode on threads.
        started = time.time()
        workers = default_workers_numbers(len(scene.images))
        loaded = list(map_ordered(
            lambda entry: load_colmap_target(
                entry, scene.image_dir, width, height, load_alpha=use_alpha),
            scene.images, workers=workers))
        self._images = [image for image, _ in loaded]
        self._channels = [count for _, count in loaded]
        self._srgb = _FloatTargets(self._images, self._channels)
        resident_gib = sum(image.nbytes for image in self._images) / 1024**3
        print(f"[data] loaded {len(self._images)} targets at {width}x{height} in "
              f"{time.time() - started:.1f}s ({workers} decode threads, "
              f"{resident_gib:.2f} GiB resident)", flush=True)

    @property
    def srgb(self) -> Sequence[np.ndarray]:
        return self._srgb

    def raw(self, camera_index: int) -> np.ndarray:
        """Resident target array: packed uint8 RGBA for 8-bit sources, float32 otherwise."""
        return self._images[camera_index]

    def owned_buffer_ids(self) -> set[int]:
        return {id(image) for image in self._images}

    def host_image_bytes(self) -> dict[str, int]:
        return {"decoded_images_bytes": sum(image.nbytes for image in self._images),
                "linear_cache_bytes": 0}

    def linear(self, camera_index: int) -> np.ndarray:
        return srgb_to_linear(self._srgb[camera_index][..., :3])

    def write_ground_truths(self, cameras_dir: Path) -> None:
        """One ``cam_XX/gt.png`` per camera, skipping those already written."""
        started = time.time()
        written = sum(map_ordered(
            lambda index: self._write_ground_truth(cameras_dir, index),
            range(len(self._images))))
        if written:
            print(f"[data] wrote {written} ground-truth PNGs in "
                  f"{time.time() - started:.1f}s", flush=True)

    def _write_ground_truth(self, cameras_dir: Path, camera_index: int) -> int:
        camera_dir = cameras_dir / f"cam_{camera_index:02d}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        path = camera_dir / "gt.png"
        if path.exists():
            return 0
        target = self._images[camera_index]
        channels = self._channels[camera_index]
        if target.dtype == np.uint8:
            if self._use_alpha and channels == 4:
                Image.fromarray(target, mode="RGBA").save(path)
            else:
                Image.fromarray(target[..., :3], mode="RGB").save(path)
        elif self._use_alpha and channels == 4:
            pixels = (target * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGBA").save(path)
        else:
            pixels = (target[..., :3] * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGB").save(path)
        return 1
