# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The loaded scene of a run: COLMAP data, resolution, and the train/test split."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from trainer.backend.densify.morton import morton_bounds
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap
from trainer.data.dataset import Camera
from trainer.data.panorama import PanoramaLayout


@dataclass(frozen=True)
class CameraSet:
    """Named dataset poses under one label, as the viewer's camera picker lists them."""

    label: str
    cameras: tuple[tuple[str, Camera], ...]


@dataclass(frozen=True)
class SceneContext:
    colmapScene: ColmapDataset
    width: int
    height: int
    camera_count: int
    initial_gaussian_count: int
    extent: float
    train_indices: list[int]
    test_indices: list[int]
    holdout_stride: int
    morton_min: np.ndarray
    morton_max: np.ndarray
    mean_pixel_area: float = 0.0

    def __post_init__(self) -> None:
        if self.mean_pixel_area <= 0.0:
            object.__setattr__(self, "mean_pixel_area", float(self.width * self.height))

    def camera_sets(self) -> tuple[CameraSet, CameraSet]:
        return split_camera_sets(self.colmapScene.images, self.test_indices, self.train_indices)


def split_camera_sets(images: Sequence[ColmapImageEntry], test_indices: Sequence[int],
                      train_indices: Sequence[int]) -> tuple[CameraSet, CameraSet]:
    """The held-out eval views, then the training views."""
    def named(indices: Sequence[int]) -> tuple[tuple[str, Camera], ...]:
        return tuple((images[i].image_name, images[i].camera) for i in indices)
    return CameraSet("eval", named(test_indices)), CameraSet("train", named(train_indices))


def holdout_split(camera_count: int, stride: int,
                  holdout: bool,
                  groups: Sequence[str | None] | None = None) -> tuple[list[int], list[int]]:
    """``(test, train)`` indices: every ``stride``-th camera (or source capture group) is
    held out (3DGS llffhold); without holdout every camera is both trained and evaluated."""
    if not holdout:
        return list(range(camera_count)), list(range(camera_count))
    if groups is None or all(g is None for g in groups):
        return ([i for i in range(camera_count) if i % stride == 0],
                [i for i in range(camera_count) if i % stride != 0])
    # Group-aware split: keep all virtual faces of the same 360 panorama in the same split.
    group_order: dict[object, int] = {}
    test: list[int] = []
    train: list[int] = []
    for i, group in enumerate(groups):
        key: object = group if group is not None else ("__unique__", i)
        rank = group_order.setdefault(key, len(group_order))
        (test if rank % stride == 0 else train).append(i)
    return test, train


def load_scene_context(args: argparse.Namespace, prepared: ColmapDataset | None = None) -> SceneContext:
    if prepared is None:
        colmap_scene = load_colmap(
            args.scene,
            width=args.width,
            height=args.height,
            downsample=args.downsample,
            init_opacity=args.init_opacity,
            fisheye_layout=getattr(args, "fisheye_layout", "single"),
            fisheye_auto_mask=getattr(args, "fisheye_auto_mask", True),
            pano_layout=getattr(args, "pano_layout", PanoramaLayout.CUBEMAP),
            pano_fov=getattr(args, "pano_fov", 90.0),
        )
    else:
        # Stereo appends by replacing arrays in this dictionary. Each run starts from the imported cloud.
        colmap_scene = replace(prepared, initial_points=prepared.initial_points.copy())
    camera_count = len(colmap_scene.images)
    initial_count = colmap_scene.initial_points["means"].shape[0]
    width, height = colmap_scene.max_image_size
    print(f"loaded {camera_count} cameras, {initial_count} init points, "
          f"scene_extent={colmap_scene.scene_extent:.3f}")

    stride = max(args.eval_holdout_stride, 1)
    groups = [e.source_group for e in colmap_scene.images]
    test_indices, train_indices = holdout_split(camera_count, stride, bool(args.eval_holdout), groups=groups)
    masked = any(e.remap is not None and e.remap.valid_mask is not None for e in colmap_scene.images)
    if masked:
        print("[fisheye] evaluation excludes invalid pixels; verify any inferred capture groups")
    if getattr(args, "stereo_init", False) and initial_count < args.max_splats:
        from trainer.data.stereo import DEFAULT_SEED_LIMIT, seed_from_stereo
        limit = min(DEFAULT_SEED_LIMIT, args.max_splats - initial_count)
        initial_count += seed_from_stereo(colmap_scene, train_indices, limit=limit)
    if args.eval_holdout:
        print(f"[eval] holdout protocol ON (stride={stride}): "
              f"{len(train_indices)} train / {len(test_indices)} test cameras. "
              f"Training samples train views only; PSNR reported on test views "
              f"as mean-of-per-image dB (paper metric).")
    else:
        print(f"[eval] holdout protocol OFF: training on all {camera_count} cameras, "
              f"reporting over all cameras (internal metric).")
    morton_min, morton_max = morton_bounds(colmap_scene.initial_points["means"])
    print(f"schedule: densify [{args.densify_from}, {args.densify_to}] every {args.densify_every}")

    area_indices = train_indices or list(range(camera_count))
    mean_area = float(np.mean([
        colmap_scene.images[i].camera.image_size[0] * colmap_scene.images[i].camera.image_size[1]
        for i in area_indices
    ]))

    return SceneContext(
        colmapScene=colmap_scene,
        width=width,
        height=height,
        camera_count=camera_count,
        initial_gaussian_count=initial_count,
        extent=colmap_scene.scene_extent,
        train_indices=train_indices,
        test_indices=test_indices,
        holdout_stride=stride,
        morton_min=morton_min,
        morton_max=morton_max,
        mean_pixel_area=mean_area,
    )
