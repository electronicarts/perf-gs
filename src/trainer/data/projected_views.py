# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Export perspective targets and their validity masks for inspection."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
from PIL import Image

from trainer.data.colmap import ColmapDataset, ColmapImageEntry
from trainer.data.validity import VALIDITY_ALPHA_THRESHOLD
from trainer.data.image_io import read_image_float32, resize_image_float32


def _projected_images(scene: ColmapDataset, *, use_alpha: bool) -> Iterator[tuple[ColmapImageEntry, np.ndarray]]:
    """Decode each source once, keeping only one source and one face in memory."""
    groups: dict[str, list[ColmapImageEntry]] = defaultdict(list)
    for entry in scene.images:
        if entry.remap is not None:
            groups[entry.disk_name].append(entry)
    for name, entries in groups.items():
        has_mask = any(e.remap.valid_mask is not None for e in entries)
        raw = read_image_float32(scene.image_dir / name, load_alpha=use_alpha or has_mask)
        resized: dict[tuple[int, int], np.ndarray] = {}
        for entry in entries:
            remap = entry.remap
            size = remap.source_size
            if (raw.shape[1], raw.shape[0]) == size:
                source = raw
            else:
                if size not in resized:
                    resized[size] = resize_image_float32(raw, *size)
                source = resized[size]
            image = remap.apply(source)
            width, height = entry.camera.image_size
            if image.shape[:2] != (height, width):
                image = resize_image_float32(image, width, height)
            yield entry, image


def _relative_source(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or not path.parts or any(part in ("..", ".") for part in path.parts):
        raise ValueError(f"invalid source image path for export: {name!r}")
    return path


def export_projected_views(scene: ColmapDataset, output_dir: Path, *,
                           images: Sequence[np.ndarray] | None = None,
                           use_alpha: bool = False) -> int:
    """Write RGBA views, geometric masks and training masks as PNGs.

    Masks contain 255 for valid pixels and 0 for invalid pixels. The view's alpha
    shows the geometric mask; the training mask also reflects source-image alpha.
    Views without a generated remap are skipped.
    """
    output_dir = Path(output_dir)
    if images is None:
        pairs = _projected_images(scene, use_alpha=use_alpha)
    else:
        if len(images) != len(scene.images):
            raise ValueError("projected view images do not match the scene")
        pairs = ((entry, image) for entry, image in zip(scene.images, images) if entry.remap is not None)
    records = []
    seen: set[Path] = set()
    for entry, image in pairs:
        remap = entry.remap
        height, width = image.shape[:2]
        if remap.valid_mask is None:
            geometric = np.ones((height, width), dtype=bool)
            training = geometric
        else:
            geometric_float = remap.valid_mask.astype(np.float32)
            if geometric_float.shape != (height, width):
                geometric_float = resize_image_float32(geometric_float[..., None], width, height)
                if geometric_float.ndim == 3:
                    geometric_float = geometric_float[..., 0]
            geometric = geometric_float >= VALIDITY_ALPHA_THRESHOLD
            training = image[..., 3] >= VALIDITY_ALPHA_THRESHOLD
        source = _relative_source(entry.disk_name)
        view_name = Path(entry.image_name).with_suffix('.png').name
        relative = source / view_name
        if relative in seen:
            raise ValueError(f"duplicate projected view export path: {relative}")
        seen.add(relative)
        view_path = output_dir / 'views' / relative
        geometric_path = output_dir / 'geometric_masks' / relative
        training_path = output_dir / 'training_masks' / relative
        for path in (view_path, geometric_path, training_path):
            path.parent.mkdir(parents=True, exist_ok=True)
        rgb = np.clip(np.rint(image[..., :3] * 255), 0, 255).astype(np.uint8)
        geometry_u8 = geometric.astype(np.uint8) * 255
        rgba = np.concatenate((rgb, geometry_u8[..., None]), axis=-1)
        Image.fromarray(rgba, 'RGBA').save(view_path)
        Image.fromarray(geometry_u8, 'L').save(geometric_path)
        Image.fromarray(training.astype(np.uint8) * 255, 'L').save(training_path)
        records.append(dict(source=entry.disk_name, view=entry.image_name, image_id=entry.image_id,
                            width=width, height=height,
                            geometric_valid_fraction=float(geometric.mean()),
                            training_valid_fraction=float(training.mean()),
                            view_path=view_path.relative_to(output_dir).as_posix(),
                            geometric_mask_path=geometric_path.relative_to(output_dir).as_posix(),
                            training_mask_path=training_path.relative_to(output_dir).as_posix()))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'manifest.json').write_text(json.dumps({'views': records}, indent=2) + '\n')
    print(f"[export] wrote {len(records)} projected views and masks to {output_dir}", flush=True)
    return len(records)
