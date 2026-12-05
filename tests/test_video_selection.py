# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for physical directional blur estimation, optical-flow camera motion,
trajectory-optimal DP keyframe selection, and end-to-end video extraction."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from trainer.data.video import (
    MANIFEST_FILENAME,
    SelectionConfig,
    VideoAnalysis,
    _interframe_motion_diag,
    directional_blur_sigma,
    extract_keyframes,
    is_video_file,
    probe_video,
    resolve_video_path,
    select_keyframes,
)


def _checker_and_shapes(width: int = 640, height: int = 360,
                        sparse: bool = False) -> np.ndarray:
    """Deterministic sharp structural edges (step boundaries at multiple orientations)."""
    img = np.full((height, width), 40, dtype=np.uint8)
    rng = np.random.default_rng(42)
    n_shapes = 6 if sparse else 45
    for _ in range(n_shapes):
        cx = int(rng.integers(40, width - 40))
        cy = int(rng.integers(40, height - 40))
        rx = int(rng.integers(14, 48))
        ry = int(rng.integers(14, 48))
        angle = float(rng.uniform(0.0, 180.0))
        val = int(rng.integers(150, 245))
        cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, val, -1, lineType=cv2.LINE_AA)
    return img


def _motion_blur(gray: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    if length <= 1:
        return gray
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    center = (length / 2.0 - 0.5, length / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(float(k.sum()), 1e-8)
    return cv2.filter2D(gray, -1, k, borderType=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------------------
# Directional blur estimator physics
# ---------------------------------------------------------------------------

def test_directional_blur_increases_monotonically_with_gaussian_blur() -> None:
    base = _checker_and_shapes()
    estimates = [
        directional_blur_sigma(
            base if s == 0 else cv2.GaussianBlur(base, (0, 0), s)
        )
        for s in (0.0, 1.0, 2.0, 3.5, 5.0)
    ]
    assert all(a < b for a, b in zip(estimates, estimates[1:])), estimates


@pytest.mark.parametrize("angle_deg", [0.0, 37.0, 90.0, 135.0])
def test_directional_blur_catches_single_axis_motion_smear_at_any_angle(angle_deg: float) -> None:
    """Unlike isotropic gradient sums, the minimum generalized eigenvalue catches 1D smear."""
    sharp = _checker_and_shapes()
    smeared_mild = _motion_blur(sharp, length=7, angle_deg=angle_deg)
    smeared_heavy = _motion_blur(sharp, length=17, angle_deg=angle_deg)

    s0 = directional_blur_sigma(sharp)
    s1 = directional_blur_sigma(smeared_mild)
    s2 = directional_blur_sigma(smeared_heavy)
    assert s0 < s1 < s2, (angle_deg, s0, s1, s2)
    assert s2 - s0 > 1.2


def test_directional_blur_is_invariant_to_contrast_and_sparse_texture() -> None:
    """Naive Laplacian variance drops >10x on dimmed or sparse scenes; sigma_b does not."""
    dense = _checker_and_shapes(sparse=False)
    sparse = _checker_and_shapes(sparse=True)
    dimmed = np.clip(dense.astype(np.float32) * 0.30 + 20.0, 0, 255).astype(np.uint8)

    lap_dense = cv2.Laplacian(dense.astype(np.float32) / 255.0, cv2.CV_32F).var()
    lap_dimmed = cv2.Laplacian(dimmed.astype(np.float32) / 255.0, cv2.CV_32F).var()
    lap_sparse = cv2.Laplacian(sparse.astype(np.float32) / 255.0, cv2.CV_32F).var()
    assert lap_dense / max(lap_dimmed, 1e-9) > 10.0
    assert lap_dense / max(lap_sparse, 1e-9) > 2.5

    sb_dense = directional_blur_sigma(dense)
    sb_sparse = directional_blur_sigma(sparse)
    sb_dimmed = directional_blur_sigma(dimmed)
    assert abs(sb_dense - sb_dimmed) < 0.12
    assert abs(sb_dense - sb_sparse) < 0.35


# ---------------------------------------------------------------------------
# Inter-frame camera motion
# ---------------------------------------------------------------------------

def test_interframe_motion_measures_known_translation_and_ignores_moving_outlier() -> None:
    canvas = _checker_and_shapes(width=400, height=240)
    f0 = canvas[:, :320].copy()
    shift_px = 12
    f1 = canvas[:, shift_px:320 + shift_px].copy()
    # Add a small moving distractor box on f1 (simulating a moving foreground object)
    cv2.rectangle(f1, (20, 20), (55, 55), 250, -1)

    diag = float(np.hypot(f0.shape[1], f0.shape[0]))
    assert _interframe_motion_diag(f0, f0) == pytest.approx(0.0, abs=1e-4)
    measured = _interframe_motion_diag(f0, f1)
    assert measured == pytest.approx(shift_px / diag, abs=0.01)


# ---------------------------------------------------------------------------
# Trajectory-optimal dynamic programming keyframe selector
# ---------------------------------------------------------------------------

def test_stationary_pause_produces_no_duplicate_frames() -> None:
    """A 40-frame pause between two moving segments must not emit stationary duplicates."""
    steps = np.array([0.0] + [0.02] * 15 + [0.0005] * 40 + [0.02] * 15, dtype=np.float64)
    sigmas = np.full(len(steps), 1.9, dtype=np.float64)
    sigmas[35] = 1.75  # sharpest frame inside the stationary pause
    analysis = VideoAnalysis(Path("x.mp4"), 1080, 1920, 30.0, sigmas, steps)

    res = select_keyframes(analysis, SelectionConfig(target_step_diag=0.04, max_frames=50))
    in_pause = [i for i in res.selected_indices if 16 <= i <= 54]
    assert len(in_pause) <= 1


def test_blurry_bursts_are_strictly_discarded_and_stepped_over() -> None:
    n = 90
    steps = np.full(n, 0.012, dtype=np.float64)
    steps[0] = 0.0
    sigmas = np.full(n, 1.90, dtype=np.float64)
    # Inject two severe motion-blur bursts
    blur_frames = list(range(24, 31)) + list(range(58, 66))
    for b in blur_frames:
        sigmas[b] = 3.40

    analysis = VideoAnalysis(Path("x.mp4"), 1080, 1920, 30.0, sigmas, steps)
    res = select_keyframes(analysis, SelectionConfig(target_step_diag=0.036, max_frames=60))

    assert not (set(res.selected_indices) & set(blur_frames))
    assert set(blur_frames) <= set(res.discarded_blurry_indices)
    assert len(res.selected_indices) >= 15


def test_max_frames_cap_bounds_output_count_on_long_trajectories() -> None:
    n = 300
    steps = np.full(n, 0.02, dtype=np.float64)
    steps[0] = 0.0
    sigmas = np.full(n, 1.95, dtype=np.float64)
    analysis = VideoAnalysis(Path("long.mp4"), 1920, 1080, 30.0, sigmas, steps)

    res = select_keyframes(analysis, SelectionConfig(max_frames=25))
    assert len(res.selected_indices) <= 25
    assert res.selected_indices[0] <= 5
    assert res.selected_indices[-1] >= n - 6


# ---------------------------------------------------------------------------
# End-to-end synthetic video extraction + cache validation
# ---------------------------------------------------------------------------

def _write_synthetic_video(path: Path, n_frames: int = 36) -> list[int]:
    """Write a real moving-camera video with injected blurred frames; return blurred indices."""
    pano = _checker_and_shapes(width=960, height=360)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (480, 360))
    assert writer.isOpened()
    blurred = [11, 12, 13, 24, 25]
    try:
        for i in range(n_frames):
            x0 = i * 12
            crop = pano[:, x0:x0 + 480].copy()
            if i in blurred:
                crop = _motion_blur(crop, length=19, angle_deg=0.0)
            bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()
    return blurred


def test_extract_keyframes_end_to_end_and_reuses_valid_cache(tmp_path: Path) -> None:
    sub = tmp_path / "scène_vidéo"
    sub.mkdir()
    vid = sub / "capture.avi"
    blurred = _write_synthetic_video(vid)

    assert is_video_file(vid)
    assert resolve_video_path(sub) == vid
    probe = probe_video(vid)
    assert (probe.width, probe.height, probe.frame_count) == (480, 360, 36)

    out_dir = sub / "frames"
    cfg = SelectionConfig(target_step_diag=0.04, max_frames=20)
    first = extract_keyframes(vid, out_dir, cfg)
    assert not first.reused_cached
    assert first.selection is not None
    assert len(first.frame_paths) >= 4
    assert all(p.is_file() for p in first.frame_paths)
    assert not (set(first.selection.selected_indices) & set(blurred))

    manifest = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert manifest["summary"]["selected_count"] == len(first.frame_paths)

    second = extract_keyframes(vid, out_dir, cfg)
    assert second.reused_cached
    assert second.frame_paths == first.frame_paths
