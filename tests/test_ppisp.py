# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photometric compensation gradients, allocation and canonical reconstruction."""

from __future__ import annotations

import json

import numpy as np
import pytest
from _gpu_testkit import get_slang_session
from PIL import Image
from plyfile import PlyData

from trainer.backend.compute.fixed_point import FIXED_POINT_INT32, INT32_DEFINE, fixed_point_format
from trainer.backend.memory.buffers import PPISP_PARAMS
from trainer.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
from trainer.common.color import srgb_to_linear
from trainer.common.metrics import psnr
from trainer.config.config import LossConfig, StbnConfig
from trainer.data.colmap import load_colmap
from trainer.data.ply import load_ply
from trainer.frontend.app import TrainingApplication
from trainer.frontend.cli import parse_args


@pytest.mark.parametrize("force_int32", [False, True], ids=["native", "cas"])
def test_ppisp_backward_matches_finite_differences(gpu_device, force_int32) -> None:
    width, height = 65, 69
    session = get_slang_session(gpu_device, {INT32_DEFINE: "1"} if force_int32 else None)
    pipeline = TrainingPipeline(gpu_device, width, height, max_splats=1, max_sort_pairs=128,
                                ppisp_views=(1, 3), slang_session=session)
    r = pipeline.buffers.ppisp
    output = pipeline.buffers.raster.output_image
    gradient = pipeline.buffers.loss.image_gradient
    isp = pipeline.ppisp
    args = dict(max_splats=1, max_sort_pairs=128, width=width, height=height, sh_degree=0)
    planned = estimate_pipeline_bytes(pipeline.shared_data_module, **args)
    assert estimate_pipeline_bytes(pipeline.shared_data_module, ppisp_view_count=0, **args) == planned
    assert estimate_pipeline_bytes(pipeline.shared_data_module, ppisp_view_count=2, **args) - planned == (
        width * height * 16 + sum(buf.storage.size for buf in (r.params, r.moments, r.gradients)))

    rng = np.random.default_rng(42)
    rgba = rng.uniform(-0.15, 1.15, (height, width, 4)).astype(np.float32)
    # Keep the finite-difference interval within each branch of the sRGB transfer.
    rgb = rgba[..., :3]
    rgb[(rgb > 0.02) & (rgb < 0.06)] = 0.02
    rgba[..., 3] = rng.uniform(0.1, 0.9, (height, width))
    seed = rng.uniform(-1.0, 1.0, rgba.shape).astype(np.float32)
    seed[rng.random((height, width)) < 0.6] = 0.0
    seed[::3, ::3, :3] = 0.0
    params = np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.34, 0.12, -0.02, 0.05, 0.04, -0.10],
        [0.08, 0.03, -0.02, 0.00, -0.08, 0.06],
    ], dtype=np.float32)
    slot = 1

    def forward(pixels, values):
        output.copy_from_numpy(pixels)
        r.params.copy_from_numpy(values.ravel())
        isp.record_forward(output, slot)
        return r.image.to_numpy()

    np.testing.assert_allclose(forward(rgba, np.zeros_like(params)), rgba, atol=3e-7)
    rendered = forward(rgba, params)
    np.testing.assert_array_equal(rendered[..., 3], rgba[..., 3])
    assert not np.array_equal(rendered[..., :3], rgba[..., :3])
    np.testing.assert_array_equal(output.to_numpy(), rgba)
    gradient.copy_from_numpy(seed)
    isp.record_backward(output, gradient, slot)
    canonical = gradient.to_numpy()
    fmt = fixed_point_format(session)
    raw = r.gradients.to_numpy()
    assert raw.dtype == fmt.dtype
    values = raw.view(np.float32) if fmt is FIXED_POINT_INT32 else raw / fmt.scale
    sums = values.reshape(-1, PPISP_PARAMS).sum(axis=0)
    np.testing.assert_array_equal(canonical[..., 3], seed[..., 3])
    np.testing.assert_array_equal(canonical[np.all(seed == 0.0, axis=-1)], 0.0)

    eps = 0.001
    for channel in range(4):
        delta = np.zeros_like(rgba)
        delta[..., channel] = eps
        hi = forward(rgba + delta, params)[..., channel]
        lo = forward(rgba - delta, params)[..., channel]
        expected = (hi - lo) * seed[..., channel] / (2 * eps)
        np.testing.assert_allclose(canonical[..., channel], expected, atol=4e-4, rtol=2e-3)

    for channel in range(PPISP_PARAMS):
        delta = np.zeros_like(params)
        delta[slot, channel] = eps
        hi = forward(rgba, params + delta)
        lo = forward(rgba, params - delta)
        expected = np.sum((hi - lo) * seed, dtype=np.float64) / (2 * eps)
        assert sums[channel] == pytest.approx(expected, abs=0.004, rel=0.003)


def _write_exposure_scene(device, root):
    size = 40
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    images_dir = root / "images"
    images_dir.mkdir()
    (sparse / "cameras.txt").write_text(f"1 PINHOLE {size} {size} 38 38 20 20\n")
    translations = [(-0.03, 0.0), (-0.20, 0.06), (0.13, 0.10), (0.06, -0.15),
                    (0.04, 0.02), (-0.13, -0.10), (0.17, -0.05), (0.03, 0.19)]
    (sparse / "images.txt").write_text("".join(
        f"{i + 1} 1 0 0 0 {x} {y} 0 1 {i:02}.png\n0 0 -1\n"
        for i, (x, y) in enumerate(translations)))

    rng = np.random.default_rng(14)
    x, y = np.meshgrid(np.linspace(-0.9, 0.9, 5), np.linspace(-0.9, 0.9, 5))
    points = np.column_stack((x.ravel(), y.ravel(), rng.uniform(2.6, 3.0, x.size)))
    colors = rng.integers(65, 165, size=points.shape)
    (sparse / "points3D.txt").write_text("".join(
        f"{i + 1} {x} {y} {z} {r} {g} {b} 0.1\n"
        for i, ((x, y, z), (r, g, b)) in enumerate(zip(points, colors))))
    scene = load_colmap(root)
    truth = dict(scene.initial_points, log_scales=np.log(rng.uniform(0.18, 0.28, points.shape)).astype(np.float32),
                 opacities=rng.uniform(0.65, 0.9, len(points)).astype(np.float32))
    renderer = TrainingPipeline(device, size, size, max_splats=32, max_sort_pairs=1024,
                                initial_state=truth, viewer_only=True)
    # Mean-zero EV and chromaticity stops across the training views. Views 0 and 4 are held out.
    stops = np.array([
        [0.0, 0.0, 0.0], [1.2, 0.40, -0.28], [-0.6, -0.25, 0.16], [-0.6, -0.12, 0.08],
        [0.0, 0.0, 0.0], [1.2, 0.24, -0.32], [-0.6, -0.08, 0.15], [-0.6, -0.19, 0.21],
    ])
    for entry, (ev, red, blue) in zip(scene.images, stops):
        renderer.render(entry.camera)
        linear = srgb_to_linear(renderer.read_output_image()[..., :3])
        linear *= np.exp2(ev + np.array([red, -red - blue, blue]))
        rgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        Image.fromarray(np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)).save(
            images_dir / entry.image_name)
    return stops


def test_ppisp_improves_canonical_heldout_and_exports_standard_ply(gpu_device, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("trainer.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("trainer.frontend.app.available_bytes", lambda *_: None)
    root = tmp_path / "exposure_scene"
    stops = _write_exposure_scene(gpu_device, root)
    scores = []
    for toggle in ("--no-ppisp", "--ppisp"):
        args = parse_args([
            "--scene", str(root), "--no-viewer", "--downsample", "1", "--no-stereo-init",
            "--no-auto-lens", "--no-mip-splatting", "--densify-mode", "none",
            "--sh-degree", "0", "--init-opacity", "0.55", "--iters", "650",
            "--max-splats", "32", "--max-sort-pairs", "1024", "--adam-moments", "fp32",
            "--stbn-pixel-fraction", "0.5", "--stbn-source", "white",
            "--eval-holdout-stride", "4", "--evaluation", "--eval-every", "650",
            "--final-test-psnr", "--run-report", "--save-ply", "--run-name", toggle[2:], toggle,
        ])
        app = TrainingApplication(args)
        app.prepare_training_context()
        app.run_training_and_post(hold_viewer=False)
        pipeline, scene = app.pipeline, app.scene_context
        score = json.loads((app.paths.root / "test_psnr.json").read_text())["psnr_srgb"]
        report = json.loads((app.paths.root / "run_report.json").read_text())
        sweep = json.loads((app.paths.root / "eval_curve.jsonl").read_text())
        assert score == report["quality"]["psnr_srgb"] == sweep["psnr_srgb"]
        scores.append(score)
        if not args.ppisp:
            assert pipeline.buffers.ppisp is None
            assert all("ppisp" not in path for path, _ in pipeline.kernels._kernels)
            continue

        assert scene.test_indices == [0, 4]
        np.testing.assert_allclose(stops[scene.train_indices].mean(axis=0), 0.0, atol=1e-8)
        params = pipeline.buffers.ppisp.params.to_numpy().reshape(-1, PPISP_PARAMS)
        centered = params[:-1] - params[-1]
        np.testing.assert_allclose(centered.mean(axis=0), 0.0, atol=2e-6)
        np.testing.assert_allclose(centered[:, :3], stops[scene.train_indices], atol=0.25)

        path = app.paths.root / "output.ply"
        assert PlyData.read(path).comments == []
        assert list(path.parent.glob("*.ply")) == [path]
        viewer = TrainingPipeline(gpu_device, scene.width, scene.height, max_splats=32,
                                  max_sort_pairs=1024, viewer_only=True, initial_state=load_ply(path))
        manual_scores = []
        for index in scene.test_indices:
            camera = scene.colmapScene.images[index].camera
            pipeline.render(camera)
            canonical = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0)
            target = app.targets.srgb[index]
            manual_scores.append(psnr(canonical, target))
            brightness_ev = np.log2(srgb_to_linear(canonical).mean() / srgb_to_linear(target).mean())
            assert abs(brightness_ev) < 0.15
            viewer.render(camera)
            np.testing.assert_allclose(viewer.read_output_image()[..., :3], canonical, atol=2e-6)
        assert score == pytest.approx(np.mean(manual_scores))
    assert scores[1] >= scores[0] + 4.0, scores


def _apply_exposure_wb_response(srgb: np.ndarray, ev: float, wb_r: float, wb_b: float,
                                response: tuple[float, float, float] = (0.0, 0.0, 0.0)
                                ) -> np.ndarray:
    linear = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    gain = np.exp2(ev + np.array([wb_r, -wb_r - wb_b, wb_b], dtype=np.float32))
    out = np.empty_like(linear)
    for c in range(3):
        x = linear[..., c] * gain[c]
        slope = float(np.exp2(response[c]))
        y = np.where(x < 0.0, x / slope,
                     np.where(x > 1.0, 1.0 + (x - 1.0) * slope,
                              x / (x + (1.0 - x) * slope)))
        out[..., c] = np.where(y <= 0.0031308, 12.92 * y,
                               1.055 * np.maximum(y, 0.0) ** (1.0 / 2.4) - 0.055)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@pytest.mark.parametrize(
    ("force_int32", "loss_cfg", "use_stbn"),
    [
        (False, LossConfig(ssim_weight=0.3, l2_weight=6.0), False),
        (True, LossConfig(ssim_weight=0.3, l2_weight=6.0), False),
        (False, LossConfig(ssim_weight=0.0, l2_weight=0.0), False),
        (False, LossConfig(ssim_weight=0.3, l2_weight=0.0), True),
    ],
    ids=["native_sad", "cas_sad", "native_l1", "native_stbn"],
)
def test_eval_ppisp_fits_shifted_frame_without_mutating_state(
    gpu_device, force_int32, loss_cfg, use_stbn
) -> None:
    width, height = 64, 48
    session = get_slang_session(gpu_device, {INT32_DEFINE: "1"} if force_int32 else None)
    stbn_cfg = (StbnConfig(pixel_fraction=0.25, source="white", backward_compacted=False)
                if use_stbn else StbnConfig())
    pipeline = TrainingPipeline(gpu_device, width, height, max_splats=1, max_sort_pairs=128,
                                loss_config=loss_cfg, stbn_config=stbn_cfg,
                                ppisp_views=(1, 3), slang_session=session)
    rng = np.random.default_rng(7)
    rgba = np.empty((height, width, 4), dtype=np.float32)
    rgba[..., :3] = rng.uniform(0.08, 0.72, (height, width, 3))
    rgba[..., 3] = 1.0
    train_params = np.array([
        [0.25, 0.10, -0.05, 0.03, -0.02, 0.01],
        [-0.15, -0.06, 0.04, -0.02, 0.01, 0.03],
        [0.05, 0.02, -0.005, 0.005, -0.005, 0.02],
    ], dtype=np.float32)
    train_moments = rng.uniform(0.0, 0.01, (2 * PPISP_PARAMS * 2,)).astype(np.float32)
    pipeline.buffers.raster.output_image.copy_from_numpy(rgba)
    pipeline.buffers.ppisp.params.copy_from_numpy(train_params.ravel())
    pipeline.buffers.ppisp.moments.copy_from_numpy(train_moments)
    pipeline.ppisp._visits = [11, 7]
    active_before = pipeline.targets.active
    pending_before = pipeline.targets._pending

    bright = _apply_exposure_wb_response(rgba[..., :3], 1.35, 0.28, -0.22, (0.08, -0.04, 0.06))
    dark = _apply_exposure_wb_response(rgba[..., :3], -1.25, -0.25, 0.20, (-0.06, 0.05, -0.05))
    raw_bright_psnr = psnr(rgba[..., :3], bright)
    raw_dark_psnr = psnr(rgba[..., :3], dark)
    assert raw_bright_psnr < 16.0 and raw_dark_psnr < 18.0

    fit_bright_1 = np.clip(pipeline.fit_ppisp(bright)[..., :3], 0.0, 1.0)
    fit_bright_1_psnr = psnr(fit_bright_1, bright)
    eval_params = pipeline.ppisp._eval_params.to_numpy().reshape(2, PPISP_PARAMS)
    np.testing.assert_array_equal(eval_params[1], 0.0)
    fit_dark = np.clip(pipeline.fit_ppisp(dark)[..., :3], 0.0, 1.0)
    fit_dark_psnr = psnr(fit_dark, dark)
    fit_bright_2 = np.clip(pipeline.fit_ppisp(bright)[..., :3], 0.0, 1.0)

    assert fit_bright_1_psnr > raw_bright_psnr + 15.0
    assert fit_dark_psnr > raw_dark_psnr + 15.0
    np.testing.assert_allclose(fit_bright_2, fit_bright_1, atol=1e-5)
    np.testing.assert_array_equal(pipeline.buffers.raster.output_image.to_numpy(), rgba)
    np.testing.assert_array_equal(pipeline.buffers.ppisp.params.to_numpy(), train_params.ravel())
    np.testing.assert_array_equal(pipeline.buffers.ppisp.moments.to_numpy(), train_moments)
    np.testing.assert_array_equal(pipeline.buffers.ppisp.gradients.to_numpy(), 0)
    assert pipeline.ppisp._visits == [11, 7]
    assert pipeline.targets.active is active_before
    assert pipeline.targets._pending is pending_before


def test_eval_ppisp_reports_adjusted_metrics_across_eval_outputs(
    gpu_device, tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("trainer.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("trainer.frontend.app.available_bytes", lambda *_: None)
    root = tmp_path / "exposure_eval_scene"
    _write_exposure_scene(gpu_device, root)
    images_dir = root / "images"
    # Apply distinct exposure/WB shifts to held-out views 0 and 4.
    heldout_shifts = {0: (1.15, 0.22, -0.18), 4: (-0.95, -0.20, 0.16)}
    for idx, (ev, wb_r, wb_b) in heldout_shifts.items():
        path = images_dir / f"{idx:02}.png"
        base = np.asarray(Image.open(path), dtype=np.float32) / 255.0
        shifted = _apply_exposure_wb_response(base, ev, wb_r, wb_b)
        Image.fromarray(np.rint(shifted * 255.0).astype(np.uint8)).save(path)

    args = parse_args([
        "--scene", str(root), "--no-viewer", "--downsample", "1", "--no-stereo-init",
        "--no-auto-lens", "--no-mip-splatting", "--densify-mode", "none",
        "--sh-degree", "0", "--init-opacity", "0.55", "--iters", "400",
        "--max-splats", "32", "--max-sort-pairs", "1024", "--adam-moments", "fp32",
        "--eval-holdout-stride", "4", "--ppisp", "--eval-ppisp",
        "--eval-every", "400", "--final-test-psnr", "--run-report",
        "--compute-final-metrics", "--run-name", "eval_ppisp_all",
    ])
    app = TrainingApplication(args)
    app.prepare_training_context()
    app.run_training_and_post(hold_viewer=False)

    test_psnr = json.loads((app.paths.root / "test_psnr.json").read_text())
    report = json.loads((app.paths.root / "run_report.json").read_text())
    sweep = json.loads((app.paths.root / "eval_curve.jsonl").read_text())
    final_psnr = json.loads((app.paths.root / "final_psnr.json").read_text())

    raw = report["quality"]["psnr_srgb"]
    fitted = report["quality"]["psnr_srgb_ppisp"]
    assert test_psnr["psnr_srgb"] == raw == sweep["psnr_srgb"] == final_psnr["psnr_srgb"]
    assert test_psnr["psnr_srgb_ppisp"] == fitted
    assert sweep["psnr_srgb_ppisp"] == pytest.approx(fitted, abs=1e-4)
    assert final_psnr["psnr_srgb_ppisp"] == pytest.approx(fitted, abs=1e-4)
    assert fitted >= raw + 5.0, (raw, fitted)
    assert report["quality"]["ssim_srgb_ppisp"] > report["quality"]["ssim_srgb"]
    for cam in final_psnr["per_cam"]:
        assert ("psnr_srgb_ppisp" in cam) == cam["in_test_split"]
    params = app.pipeline.buffers.ppisp.params.to_numpy().reshape(-1, PPISP_PARAMS)
    np.testing.assert_allclose((params[:-1] - params[-1]).mean(axis=0), 0.0, atol=2e-6)

    # Also cover the --final-test-psnr path without --run-report.
    args_only_psnr = parse_args([
        "--scene", str(root), "--no-viewer", "--downsample", "1", "--no-stereo-init",
        "--no-auto-lens", "--no-mip-splatting", "--densify-mode", "none",
        "--sh-degree", "0", "--init-opacity", "0.55", "--iters", "400",
        "--max-splats", "32", "--max-sort-pairs", "1024", "--adam-moments", "fp32",
        "--eval-holdout-stride", "4", "--ppisp", "--eval-ppisp",
        "--final-test-psnr", "--run-name", "eval_ppisp_only_psnr",
    ])
    app2 = TrainingApplication(args_only_psnr)
    app2.prepare_training_context()
    app2.run_training_and_post(hold_viewer=False)
    only_psnr = json.loads((app2.paths.root / "test_psnr.json").read_text())
    assert only_psnr["psnr_srgb_ppisp"] >= only_psnr["psnr_srgb"] + 5.0
    assert not (app2.paths.root / "run_report.json").exists()
