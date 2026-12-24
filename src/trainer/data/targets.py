# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training targets of a scene: decoded images, linear copies, ground-truth PNGs."""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from trainer.config.config_types import MaskMode
from trainer.common.masking import (MASK_IGNORED, MASK_SEGMENTED, MASK_VALID,
                                    SIDECAR_SEGMENT_MIN, SIDECAR_VALID_MIN,
                                    is_segment_mask, is_valid_mask)
from trainer.common.execution import TILE_HEIGHT, TILE_WIDTH
from trainer.common.color import srgb_to_linear
from trainer.data.colmap import ColmapDataset, load_colmap_image
from trainer.data.parallel import default_workers_numbers, map_ordered

MAX_MASK_SCALE = 64.0


class TargetDataset:
    """Owns target loading, lazy linear conversion, and ground-truth images."""

    def __init__(self, scene: ColmapDataset, width: int, height: int, use_alpha: bool,
                 mask_mode: MaskMode | str = MaskMode.NONE, preserve_alpha: bool = True) -> None:
        self._scene = scene
        self._width = width
        self._height = height
        self._use_alpha = use_alpha
        self._mask_mode = MaskMode(mask_mode)
        self._preserve_alpha = preserve_alpha
        self._mask_scales: list[float] = []
        self._mask_tiles: list[np.ndarray] = []
        # Decoding is startup's long pole and OpenCV releases the GIL, so decode on threads.
        started = time.time()
        workers = default_workers_numbers(len(scene.images))
        loaded = list(map_ordered(self._load_target, scene.images, workers=workers))
        self._srgb = [image for image, _ in loaded]
        self._original_alpha = [alpha for _, alpha in loaded]
        self._mask_scales = [self._mask_scale(is_valid_mask(image[..., 3]))
                             if self._mask_mode != MaskMode.NONE else 1.0 for image in self._srgb]
        self._segment_scales = [self._mask_scale(is_segment_mask(image[..., 3]))
                                if self._mask_mode in (MaskMode.SEGMENT, MaskMode.SEGMENT_AND_IGNORE)
                                else 1.0 for image in self._srgb]
        if self._mask_mode == MaskMode.IGNORE:
            self._mask_tiles = [
                _tile_mask(image[..., 3], width, height) for image in self._srgb]
        print(f"[data] loaded {len(self._srgb)} targets at {width}x{height} in "
              f"{time.time() - started:.1f}s ({workers} decode threads)", flush=True)
        self._linear_cache: dict[int, np.ndarray] = {}

    @property
    def srgb(self) -> list[np.ndarray]:
        return self._srgb

    @property
    def mask_scales(self) -> list[float]:
        return self._mask_scales

    @property
    def segment_scales(self) -> list[float]:
        return self._segment_scales

    @property
    def mask_tiles(self) -> list[np.ndarray]:
        return self._mask_tiles

    def _load_target(self, entry) -> tuple[np.ndarray, np.ndarray | None]:
        target = load_colmap_image(
            entry, self._scene.image_dir, self._width, self._height,
            load_alpha=self._use_alpha or self._mask_mode != MaskMode.NONE)
        if self._mask_mode == MaskMode.NONE:
            return target, None

        original_alpha = (target[..., 3].copy()
                          if self._preserve_alpha and target.shape[-1] == 4 else None)
        keep = load_training_mask(
            entry, self._scene.image_dir, self._width, self._height, self._mask_mode,
            target=target)
        rgba = np.empty((self._height, self._width, 4), dtype=np.float32)
        rgba[..., :3] = target[..., :3]
        rgba[..., 3] = keep
        return rgba, original_alpha

    def _mask_scale(self, valid: np.ndarray) -> float:
        count = int(np.count_nonzero(valid))
        scale = float(self._width * self._height / count) if count else 1.0
        if scale > MAX_MASK_SCALE:
            warnings.warn(f"Mask normalization {scale:.1f} exceeds {MAX_MASK_SCALE:.0f}; "
                          f"using {MAX_MASK_SCALE:.0f} to limit gradient amplification", stacklevel=2)
            return MAX_MASK_SCALE
        return scale

    def host_image_bytes(self) -> dict[str, int]:
        return {"decoded_images_bytes": sum(image.nbytes for image in self._srgb),
                "linear_cache_bytes": sum(image.nbytes for image in self._linear_cache.values()),
                "original_alpha_bytes": sum(alpha.nbytes for alpha in self._original_alpha if alpha is not None)}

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
        alpha = self._original_alpha[camera_index]
        if alpha is not None:
            image = np.concatenate((target[..., :3], alpha[..., None]), axis=-1)
        else:
            image = target if self._mask_mode == MaskMode.NONE and self._use_alpha else target[..., :3]
        pixels = (image * 255 + 0.5).clip(0, 255).astype(np.uint8)
        Image.fromarray(pixels, mode="RGBA" if image.shape[-1] == 4 else "RGB").save(path)
        return 1


def load_training_mask(entry, image_dir: Path, width: int, height: int,
                       mask_mode: MaskMode | str = MaskMode.NONE, target: np.ndarray | None = None) -> np.ndarray:
    mask_mode = MaskMode(mask_mode)
    if mask_mode == MaskMode.NONE:
        return np.ones((height, width), dtype=np.float32)
    if target is None:
        target = load_colmap_image(entry, image_dir, width, height, load_alpha=True)
    alpha = target[..., 3] if target.shape[-1] == 4 else np.ones((height, width), np.float32)
    sidecar = _load_sidecar_mask(image_dir.parent / "masks", entry.image_name, width, height,
                                 getattr(entry, "undistort_maps", None))
    if sidecar is None and ((image_dir.parent / "masks").is_dir() or target.shape[-1] != 4):
        warnings.warn(f"No mask found for {entry.image_name!r}; using image alpha only",
                      stacklevel=2)
    if mask_mode == MaskMode.SEGMENT_AND_IGNORE and sidecar is not None:
        sidecar_state = np.where(sidecar < SIDECAR_SEGMENT_MIN, MASK_IGNORED,
                                 np.where(sidecar < SIDECAR_VALID_MIN, MASK_SEGMENTED, MASK_VALID))
    elif mask_mode in (MaskMode.SEGMENT, MaskMode.SEGMENT_AND_IGNORE):
        sidecar_state = np.where(sidecar >= 0.5, MASK_VALID, MASK_SEGMENTED) if sidecar is not None else MASK_VALID
    else:
        sidecar_state = np.where(sidecar >= 0.5, MASK_VALID, MASK_IGNORED) if sidecar is not None else MASK_VALID
    alpha_state = np.where(alpha >= 0.5, MASK_VALID,
                           MASK_SEGMENTED if mask_mode in (MaskMode.SEGMENT, MaskMode.SEGMENT_AND_IGNORE) else MASK_IGNORED)
    return np.minimum(alpha_state, sidecar_state).astype(np.float32)


def _load_sidecar_mask(mask_dir: Path, image_name: str, width: int,
                       height: int, undistort_maps: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray | None:
    relative = Path(image_name)
    candidates = (
        mask_dir / relative,
        mask_dir / f"{image_name}.png",
        mask_dir / relative.with_suffix(".png"),
        mask_dir / relative.with_name(f"{relative.stem}_mask.png"),
    )
    matches = list(dict.fromkeys(path for path in candidates if path.is_file()))
    if len(matches) > 1:
        raise ValueError(f"Multiple masks found for {image_name!r}: {matches}")
    if not matches:
        return None
    path = matches[0]
    with Image.open(path) as image:
        image = image.convert("L")
        size = (width, height)
        if undistort_maps is not None:
            map_height, map_width = undistort_maps[0].shape
            size = (map_width, map_height)
        if image.size != size:
            image = image.resize(size, Image.Resampling.NEAREST)
        if undistort_maps is not None:
            import cv2
            pixels = cv2.remap(np.asarray(image), *undistort_maps, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_REPLICATE)
            image = Image.fromarray(pixels)
            if image.size != (width, height):
                image = image.resize((width, height), Image.Resampling.NEAREST)
        return np.asarray(image, dtype=np.float32) / 255.0


def _tile_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape != (height, width):
        raise ValueError(f"mask shape {mask.shape} != ({height}, {width})")
    valid = np.pad(is_valid_mask(mask), ((0, -height % TILE_HEIGHT), (0, -width % TILE_WIDTH)))
    tiles = valid.reshape(valid.shape[0] // TILE_HEIGHT, TILE_HEIGHT,
                          valid.shape[1] // TILE_WIDTH, TILE_WIDTH)
    return np.ascontiguousarray(tiles.any(axis=(1, 3)).reshape(-1), dtype=np.uint32)
