# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training targets of a scene: decoded or encoded images, linear copies, ground-truth PNGs."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from trainer.common.color import srgb_to_linear
from trainer.data.colmap import (
    ColmapDataset,
    decode_colmap_image,
    decode_colmap_packed,
    load_colmap_image,
    read_image_bytes,
)
from trainer.data.parallel import default_workers_numbers, map_ordered

_ENCODED_SRGB_CACHE_BYTES = 128 * 1024 * 1024


class _EncodedFloatTargets(Sequence[np.ndarray]):
    """Lazy float32 sRGB view backed by compressed file bytes and a byte-bounded LRU."""

    def __init__(self, count: int, decode: Callable[[int], np.ndarray],
                 max_bytes: int = _ENCODED_SRGB_CACHE_BYTES) -> None:
        self._count = count
        self._decode = decode
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cached_bytes = 0

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._count))]
        if index < 0:
            index += self._count
        if not 0 <= index < self._count:
            raise IndexError(index)
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache.move_to_end(index)
                return cached
        image = self._decode(index)
        if image.nbytes <= self._max_bytes:
            with self._lock:
                if index not in self._cache:
                    while self._cache and self._cached_bytes + image.nbytes > self._max_bytes:
                        _, evicted = self._cache.popitem(last=False)
                        self._cached_bytes -= evicted.nbytes
                    self._cache[index] = image
                    self._cached_bytes += image.nbytes
        return image

    def cached_bytes(self) -> int:
        with self._lock:
            return self._cached_bytes


class TargetDataset:
    """Owns target loading, lazy linear conversion, and ground-truth images."""

    def __init__(self, scene: ColmapDataset, width: int, height: int, use_alpha: bool,
                 residency: str = "stream") -> None:
        self._scene = scene
        self._width = width
        self._height = height
        self._use_alpha = use_alpha
        self._encoded: list[bytes] | None = None
        self._linear_cache: dict[int, np.ndarray] = {}
        started = time.time()
        workers = default_workers_numbers(len(scene.images))
        if residency == "encoded":
            self._encoded = list(map_ordered(
                lambda entry: read_image_bytes(entry, scene.image_dir),
                scene.images, workers=workers))
            self._srgb: Sequence[np.ndarray] = _EncodedFloatTargets(
                len(self._encoded), self._decode_srgb)
            compressed_gib = sum(len(data) for data in self._encoded) / 1024**3
            print(f"[data] loaded {len(self._encoded)} encoded targets in "
                  f"{time.time() - started:.1f}s ({workers} reader threads, "
                  f"{compressed_gib:.2f} GiB compressed)", flush=True)
        else:
            # Decoding is startup's long pole and OpenCV releases the GIL, so decode on threads.
            self._srgb = list(map_ordered(
                lambda entry: load_colmap_image(
                    entry, scene.image_dir, width, height, load_alpha=use_alpha),
                scene.images, workers=workers))
            print(f"[data] loaded {len(self._srgb)} targets at {width}x{height} in "
                  f"{time.time() - started:.1f}s ({workers} decode threads)", flush=True)

    @property
    def encoded(self) -> bool:
        return self._encoded is not None

    @property
    def srgb(self) -> Sequence[np.ndarray]:
        return self._srgb

    def _decode_srgb(self, camera_index: int) -> np.ndarray:
        assert self._encoded is not None
        return decode_colmap_image(
            self._encoded[camera_index], self._scene.images[camera_index],
            self._scene.image_dir, self._width, self._height, load_alpha=self._use_alpha)

    def packed(self, camera_index: int) -> np.ndarray:
        """Packed contiguous uint8 RGBA (H, W, 4) for streaming upload."""
        if self._encoded is not None:
            return decode_colmap_packed(
                self._encoded[camera_index], self._scene.images[camera_index],
                self._scene.image_dir, self._width, self._height, load_alpha=self._use_alpha)
        image = self._srgb[camera_index]
        if image.shape[2] == 3:
            alpha = np.ones((self._height, self._width, 1), dtype=np.float32)
            image = np.concatenate((image, alpha), axis=-1)
        return np.ascontiguousarray(np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8))

    def host_image_bytes(self) -> dict[str, int]:
        if isinstance(self._srgb, _EncodedFloatTargets):
            return {
                "decoded_images_bytes": self._srgb.cached_bytes(),
                "encoded_images_bytes": sum(len(data) for data in (self._encoded or ())),
                "linear_cache_bytes": 0,
            }
        return {"decoded_images_bytes": sum(image.nbytes for image in self._srgb),
                "linear_cache_bytes": sum(image.nbytes for image in self._linear_cache.values())}

    def linear(self, camera_index: int) -> np.ndarray:
        if self._encoded is not None:
            return srgb_to_linear(self._srgb[camera_index][..., :3])
        target = self._linear_cache.get(camera_index)
        if target is None:
            target = srgb_to_linear(self._srgb[camera_index][..., :3])
            self._linear_cache[camera_index] = target
        return target

    def write_ground_truths(self, cameras_dir: Path) -> None:
        """One ``cam_XX/gt.png`` per camera, skipping those already written."""
        started = time.time()
        written = sum(map_ordered(
            lambda index: self._write_ground_truth(cameras_dir, index),
            range(len(self._srgb))))
        if written:
            print(f"[data] wrote {written} ground-truth PNGs in "
                  f"{time.time() - started:.1f}s", flush=True)

    def _write_ground_truth(self, cameras_dir: Path, camera_index: int) -> int:
        camera_dir = cameras_dir / f"cam_{camera_index:02d}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        path = camera_dir / "gt.png"
        if path.exists():
            return 0
        target = self._srgb[camera_index]
        if self._use_alpha and target.shape[-1] == 4:
            pixels = (target * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGBA").save(path)
        else:
            pixels = (target[..., :3] * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGB").save(path)
        return 1
