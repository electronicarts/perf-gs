# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training targets of a scene: decoded images, linear copies, ground-truth PNGs."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PIL import Image

from trainer.common.color import srgb_to_linear
from trainer.data.colmap import ColmapDataset, load_colmap_image
from trainer.data.parallel import default_workers_numbers, map_ordered


class TargetDataset:
    """Owns target loading, lazy linear conversion, and ground-truth images."""

    def __init__(self, scene: ColmapDataset, width: int, height: int, use_alpha: bool) -> None:
        self._scene = scene
        self._width = width
        self._height = height
        self._use_alpha = use_alpha
        # Decoding is startup's long pole and OpenCV releases the GIL, so decode on threads.
        started = time.time()
        self._srgb = self._load_all(scene, use_alpha=use_alpha)
        sizes = {img.shape[:2] for img in self._srgb}
        if len(sizes) == 1:
            h, w = next(iter(sizes))
            size_desc = f"{w}x{h}"
        else:
            size_desc = f"{len(sizes)} sizes (canvas {width}x{height})"
        workers = default_workers_numbers(len({e.disk_name for e in scene.images}))
        print(f"[data] loaded {len(self._srgb)} targets at {size_desc} in "
              f"{time.time() - started:.1f}s ({workers} decode threads)", flush=True)
        self._linear_cache: dict[int, np.ndarray] = {}

    @staticmethod
    def _load_all(scene: ColmapDataset, *, use_alpha: bool) -> list[np.ndarray]:
        """Decode each unique source image once; shared panoramas remap all faces from RAM."""
        grouped: dict[str, list[tuple[int, object]]] = {}
        for idx, entry in enumerate(scene.images):
            grouped.setdefault(entry.disk_name, []).append((idx, entry))

        # Fast path when every entry has its own disk image.
        if len(grouped) == len(scene.images):
            workers = default_workers_numbers(len(scene.images))
            return list(map_ordered(
                lambda entry: load_colmap_image(
                    entry, scene.image_dir,
                    entry.camera.image_size[0], entry.camera.image_size[1],
                    load_alpha=use_alpha),
                scene.images, workers=workers))

        # Shared source images (e.g. 360 panoramas): decode once per source file, remap all views.
        from trainer.data.image_io import read_image_float32, resize_image_float32

        results: list[np.ndarray | None] = [None] * len(scene.images)

        def decode_group(item: tuple[str, list[tuple[int, object]]]) -> list[tuple[int, np.ndarray]]:
            disk_name, members = item
            has_mask = any(e.remap is not None and e.remap.valid_mask is not None for _, e in members)
            raw = read_image_float32(scene.image_dir / disk_name, load_alpha=use_alpha or has_mask)
            produced: list[tuple[int, np.ndarray]] = []
            resized_sources: dict[tuple[int, int], np.ndarray] = {}
            for idx, entry in members:
                w, h = entry.camera.image_size
                source = raw
                if entry.remap is not None:
                    size = entry.remap.source_size
                    if (raw.shape[1], raw.shape[0]) != size:
                        if size not in resized_sources:
                            resized_sources[size] = resize_image_float32(raw, *size)
                        source = resized_sources[size]
                view = entry.remap.apply(source) if entry.remap is not None else source
                if (view.shape[1], view.shape[0]) != (w, h):
                    view = resize_image_float32(view, w, h)
                produced.append((idx, view))
            return produced

        workers = default_workers_numbers(len(grouped))
        for batch in map_ordered(decode_group, list(grouped.items()), workers=workers):
            for idx, img in batch:
                results[idx] = img
        return [img for img in results if img is not None]

    @property
    def srgb(self) -> list[np.ndarray]:
        return self._srgb

    def host_image_bytes(self) -> dict[str, int]:
        return {"decoded_images_bytes": sum(image.nbytes for image in self._srgb),
                "linear_cache_bytes": sum(image.nbytes for image in self._linear_cache.values())}

    def linear(self, camera_index: int) -> np.ndarray:
        target = self._linear_cache.get(camera_index)
        if target is None:
            target = srgb_to_linear(self._srgb[camera_index][..., :3])
            self._linear_cache[camera_index] = target
        return target

    def write_ground_truths(self, cameras_dir: Path) -> None:
        """One ``cam_XX/gt.png`` per camera, skipping those already written."""
        started = time.time()
        written = sum(map_ordered(
            lambda pair: self._write_ground_truth(cameras_dir, *pair),
            enumerate(self._srgb)))
        if written:
            print(f"[data] wrote {written} ground-truth PNGs in "
                  f"{time.time() - started:.1f}s", flush=True)

    def _write_ground_truth(self, cameras_dir: Path, camera_index: int,
                            target: np.ndarray) -> int:
        camera_dir = cameras_dir / f"cam_{camera_index:02d}"
        camera_dir.mkdir(parents=True, exist_ok=True)
        path = camera_dir / "gt.png"
        if path.exists():
            return 0
        if self._use_alpha and target.shape[-1] == 4:
            pixels = (target * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGBA").save(path)
        else:
            pixels = (target[..., :3] * 255 + 0.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(pixels, mode="RGB").save(path)
        return 1
