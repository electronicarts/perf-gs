# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Flexible image discovery, header probing, decoding, and resampling.

Supports standard photographic formats (JPEG, PNG, WebP, BMP, TIFF) across both
flat and nested camera/rig folder layouts without pulling in extra dependencies.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
})

_SKIP_DIR_NAMES: frozenset[str] = frozenset({"_recon_work"})


def is_supported_image(path: Path) -> bool:
    """True when ``path`` is a file with a supported image extension."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def _walk_image_files(root: Path, exclude: Iterable[Path] = ()) -> Iterable[Path]:
    """Yield supported image files under ``root``, pruning scratch and reconstruction subtrees."""
    if not root.is_dir():
        return
    excluded = {Path(p).resolve() for p in exclude}
    for dirpath_str, dirnames, filenames in os.walk(root):
        dirpath = Path(dirpath_str)
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            if name.startswith(".") or name in _SKIP_DIR_NAMES:
                continue
            child = dirpath / name
            if excluded and child.resolve() in excluded:
                continue
            # Never recurse into a nested COLMAP reconstruction output folder (e.g. images/reconstruction/).
            if (child / "sparse").is_dir():
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if Path(fname).suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                yield dirpath / fname


def iter_image_files(root: Path, *, exclude: Iterable[Path] = ()) -> list[Path]:
    """Recursively list supported image files under ``root`` in deterministic POSIX order.

    Skips hidden entries, ``_recon_work``, explicit ``exclude`` directories, and nested
    COLMAP reconstruction folders (directories containing a ``sparse/`` child).
    """
    found = list(_walk_image_files(root, exclude=exclude))
    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found


def has_supported_images(root: Path, *, exclude: Iterable[Path] = ()) -> bool:
    """Fast check for whether ``root`` contains at least one supported image."""
    return next(iter(_walk_image_files(root, exclude=exclude)), None) is not None


def probe_image_size(path: Path) -> tuple[int, int] | None:
    """Return ``(width, height)`` from image headers without decoding pixel data."""
    try:
        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except OSError:
        return None


def _decode_with_opencv(path: Path, *, load_alpha: bool) -> np.ndarray | None:
    # EXIF orientation is ignored: rotating would disagree with COLMAP intrinsics.
    flags = cv2.IMREAD_IGNORE_ORIENTATION | (
        cv2.IMREAD_UNCHANGED if load_alpha else cv2.IMREAD_COLOR
    )
    array = cv2.imread(str(path), flags)
    if array is None and path.exists():
        # cv2.imread uses the ANSI file API on Windows; decode bytes for non-code-page paths.
        try:
            raw = np.fromfile(path, dtype=np.uint8)
        except OSError:
            return None
        if raw.size > 0:
            array = cv2.imdecode(raw, flags)
    if array is None:
        return None

    channels = 1 if array.ndim == 2 else array.shape[2]
    if load_alpha and channels == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2RGBA)
    elif channels == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)
    elif channels == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    elif channels == 1:
        array = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    else:
        return None

    # cv2.multiply frees the GIL numpy's cast holds; a bare scalar would only scale channel 0.
    if array.dtype.kind in "ui":
        scale = 1.0 / float(np.iinfo(array.dtype).max)
        array = cv2.multiply(array, (scale,) * 4, dtype=cv2.CV_32F)
    else:
        array = array.astype(np.float32)
    return np.ascontiguousarray(array)


def _decode_with_pillow(path: Path, *, load_alpha: bool) -> np.ndarray:
    """Fallback decoder for exotic encodings OpenCV rejects (e.g. CMYK, palette, 16-bit TIFF)."""
    with Image.open(path) as img:
        has_alpha = load_alpha and (
            img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
        )
        converted = img.convert("RGBA" if has_alpha else "RGB")
        array = np.asarray(converted, dtype=np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(array)


def read_image_float32(path: Path, *, load_alpha: bool = False) -> np.ndarray:
    """Decode an image file as contiguous float32 sRGB in ``[0, 1]``.

    Returns ``(H, W, 4)`` when ``load_alpha`` is True and the image carries alpha,
    otherwise ``(H, W, 3)``. EXIF orientation is ignored for COLMAP parity.
    """
    if not path.exists():
        raise FileNotFoundError(f"image not found: {path}")
    array = _decode_with_opencv(path, load_alpha=load_alpha)
    if array is not None:
        return array
    try:
        return _decode_with_pillow(path, load_alpha=load_alpha)
    except OSError as exc:
        raise OSError(f"failed to decode image: {path}") from exc


def resize_image_float32(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize ``(H, W, C)`` float32 image to ``(height, width, C)`` without aliasing."""
    if (image.shape[1], image.shape[0]) == (width, height):
        return np.ascontiguousarray(image)
    # INTER_AREA degenerates to nearest-neighbour when enlarging.
    shrinking = width <= image.shape[1] and height <= image.shape[0]
    resized = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR,
    )
    return np.ascontiguousarray(resized)
