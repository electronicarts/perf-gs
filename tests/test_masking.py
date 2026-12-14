# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trainer.common.metrics import masked_psnr, masked_ssim
from trainer.data.colmap import ColmapDataset, ColmapImageEntry
from trainer.data.dataset import simple_camera
from trainer.data.targets import TargetDataset, _tile_mask


def _scene(root: Path) -> ColmapDataset:
    camera = simple_camera(4, 2, (0.0, 0.0, 2.0))
    return ColmapDataset(
        images=[ColmapImageEntry(1, "view.png", camera)],
        image_dir=root / "images",
        initial_points={},
    )


def test_mask_combines_alpha_and_sidecar(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    image = np.zeros((2, 4, 4), dtype=np.uint8)
    image[..., :3] = 255
    image[..., 3] = [[255, 255, 0, 255], [255, 255, 255, 255]]
    Image.fromarray(image, mode="RGBA").save(image_dir / "view.png")
    mask = np.array([[255, 255, 255, 0], [255, 0, 255, 255]], dtype=np.uint8)
    Image.fromarray(mask, mode="L").save(mask_dir / "view.png.png")

    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=True, mask_mode="ignore")

    np.testing.assert_array_equal(
        targets.srgb[0][..., 3],
        [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]],
    )
    assert targets.mask_scales == [8.0 / 5.0]


@pytest.mark.parametrize("size", [(8, 4), (4, 2), (16, 8)])
def test_sidecar_mask_follows_image_undistortion(tmp_path: Path, size) -> None:
    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    Image.fromarray(np.full((4, 8, 3), 127, dtype=np.uint8)).save(image_dir / "view.png")
    mask = np.tile(np.array([0, 0, 128, 128, 255, 255, 0, 0], dtype=np.uint8), (4, 1))
    Image.fromarray(mask).save(mask_dir / "view.png")
    x, y = np.meshgrid(np.arange(8, dtype=np.float32), np.arange(4, dtype=np.float32))
    entry = ColmapImageEntry(1, "view.png", simple_camera(8, 4, (0.0, 0.0, 2.0)),
                             undistort_maps=(x + 2, y))
    scene = ColmapDataset(images=[entry], image_dir=image_dir, initial_points={})

    target = TargetDataset(scene, *size, use_alpha=False, mask_mode="segment_and_ignore").srgb[0]
    shifted = np.concatenate((mask[:, 2:], mask[:, -1:].repeat(2, axis=1)), axis=1)
    expected = np.asarray(Image.fromarray(shifted).resize(size, Image.Resampling.NEAREST))
    np.testing.assert_array_equal(target[..., 3], np.where(expected == 255, 1.0, expected / 256.0))


def test_missing_sidecar_keeps_opaque_image(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = np.full((2, 4, 3), 127, dtype=np.uint8)
    Image.fromarray(image, mode="RGB").save(image_dir / "view.png")

    import pytest
    with pytest.warns(UserWarning, match="No mask found"):
        targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=False, mask_mode="segment")

    np.testing.assert_array_equal(targets.srgb[0][..., 3], np.ones((2, 4), dtype=np.float32))
    assert targets.mask_scales == [1.0]


def test_segment_and_ignore_preserves_three_mask_states(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    image = np.full((2, 4, 3), 127, dtype=np.uint8)
    Image.fromarray(image, mode="RGB").save(image_dir / "view.png")
    mask = np.array([[0, 100, 200, 255], [0, 127, 250, 251]], dtype=np.uint8)
    Image.fromarray(mask, mode="L").save(mask_dir / "view.png.png")

    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=False,
                            mask_mode="segment_and_ignore")

    np.testing.assert_array_equal(
        targets.srgb[0][..., 3],
        [[0.0, 0.0, 0.5, 1.0], [0.0, 0.0, 0.5, 1.0]],
    )
    assert targets.mask_scales == [8.0 / 2.0]
    assert targets.segment_scales == [8.0 / 2.0]


def test_masked_metrics_ignore_invalid_pixels() -> None:
    target = np.full((16, 16, 3), 0.25, dtype=np.float32)
    rendered = target.copy()
    rendered[:, :8] = 1.0
    mask = np.zeros((16, 16), dtype=bool)
    mask[:, 8:] = True

    assert masked_psnr(rendered, target, mask) == 99.0
    np.testing.assert_allclose(masked_ssim(rendered, target, mask), 1.0)


def test_tile_mask_keeps_only_tiles_with_valid_pixels() -> None:
    mask = np.zeros((9, 17), dtype=np.float32)
    mask[8, 16] = 1.0

    np.testing.assert_array_equal(_tile_mask(mask, 17, 9), [0, 0, 0, 0, 0, 1])


def test_sidecar_preserves_image_subdirectories(tmp_path: Path) -> None:
    from trainer.data.targets import _load_sidecar_mask

    nested = tmp_path / "camera_a"
    nested.mkdir()
    Image.fromarray(np.full((2, 4), 64, dtype=np.uint8)).save(nested / "view.png")
    Image.fromarray(np.full((2, 4), 255, dtype=np.uint8)).save(tmp_path / "view.png")
    result = _load_sidecar_mask(tmp_path, "camera_a/view.jpg", 4, 2)
    np.testing.assert_allclose(result, 64 / 255)


def test_ambiguous_sidecars_are_rejected(tmp_path: Path) -> None:
    import pytest
    from trainer.data.targets import _load_sidecar_mask

    image = Image.fromarray(np.zeros((2, 4), dtype=np.uint8))
    image.save(tmp_path / "view.png")
    image.save(tmp_path / "view.jpg.png")
    with pytest.raises(ValueError, match="Multiple masks"):
        _load_sidecar_mask(tmp_path, "view.jpg", 4, 2)


def test_ground_truth_retains_original_alpha(tmp_path: Path, monkeypatch) -> None:
    from trainer.data import targets as target_module

    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    image = np.full((2, 4, 4), 255, dtype=np.uint8)
    image[..., 3] = [[0, 64, 128, 255], [255, 128, 64, 0]]
    Image.fromarray(image).save(image_dir / "view.png")
    Image.fromarray(np.zeros((2, 4), dtype=np.uint8)).save(mask_dir / "view.png")
    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=True, mask_mode="ignore")
    def fail(*_args, **_kwargs):
        raise AssertionError("ground-truth export redecoded the image")
    monkeypatch.setattr(target_module, "load_colmap_image", fail)
    targets.write_ground_truths(tmp_path / "cams")
    result = Image.open(tmp_path / "cams/cam_00/gt.png")
    assert result.mode == "RGBA"
    np.testing.assert_array_equal(np.asarray(result), image)


def test_segment_scale_is_independent_of_valid_region(tmp_path: Path) -> None:
    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    Image.fromarray(np.full((2, 4, 3), 127, dtype=np.uint8)).save(image_dir / "view.png")
    Image.fromarray(np.array([[255, 128, 128, 128], [128, 0, 0, 0]], dtype=np.uint8)).save(
        mask_dir / "view.png")
    targets = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=False, mask_mode="segment_and_ignore")
    assert targets.mask_scales == [8.0]
    assert targets.segment_scales == [2.0]


def test_empty_and_full_mask_metrics() -> None:
    from trainer.common.metrics import ssim

    rng = np.random.default_rng(42)
    image = rng.random((13, 17, 3))
    other = rng.random((13, 17, 3))
    assert masked_psnr(image, other, np.zeros((13, 17), bool)) is None
    assert masked_ssim(image, other, np.zeros((13, 17), bool)) is None
    np.testing.assert_allclose(masked_ssim(image, other, np.ones((13, 17), bool)),
                               ssim(image, other), atol=1e-12)


def test_tile_masks_are_uploaded_once_and_reused() -> None:
    from types import SimpleNamespace
    from trainer.backend.render.rasterizer import Rasterizer

    class Buffer:
        def __init__(self):
            self.values = None
            self.uploads = 0

        def copy_from_numpy(self, values):
            self.values = values.copy()
            self.uploads += 1

    buffers = []
    def create_buffer(**_kwargs):
        buffer = Buffer()
        buffers.append(buffer)
        return buffer

    rasterizer = object.__new__(Rasterizer)
    rasterizer.num_tiles_x, rasterizer.num_tiles_y = 2, 1
    rasterizer._device = SimpleNamespace(create_buffer=create_buffer)
    rasterizer.raster = SimpleNamespace(bucket_count=SimpleNamespace(storage=object()))
    rasterizer._tile_mask_buffer = None
    rasterizer._masking_enabled = True
    rasterizer._mask_args = {}
    original = np.array([1, 0], np.uint32)
    mask = rasterizer.create_tile_mask(original)
    original[:] = 1
    rasterizer.set_tile_mask(mask)
    rasterizer.set_tile_mask(None)
    rasterizer.set_tile_mask(mask)
    assert rasterizer._tile_mask_buffer is mask
    np.testing.assert_array_equal(mask.values, [1, 0])
    assert mask.uploads == 1
    assert len(buffers) == 1


def test_tile_mask_matches_reference_with_partial_tiles() -> None:
    rng = np.random.default_rng(42)
    for height, width in [(1, 1), (8, 8), (9, 17), (31, 33)]:
        mask = rng.integers(0, 2, (height, width)).astype(np.float32)
        expected = [int(mask[y:y + 8, x:x + 8].any())
                    for y in range(0, height, 8) for x in range(0, width, 8)]
        np.testing.assert_array_equal(_tile_mask(mask, width, height), expected)


def test_mask_normalization_limits_small_regions(tmp_path: Path) -> None:
    import pytest
    from trainer.data.targets import MAX_MASK_SCALE

    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    Image.fromarray(np.full((16, 16, 3), 127, dtype=np.uint8)).save(image_dir / "view.png")
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[0, 0] = 255
    Image.fromarray(mask).save(mask_dir / "view.png")
    with pytest.warns(UserWarning, match="limit gradient amplification"):
        targets = TargetDataset(_scene(tmp_path), 16, 16, use_alpha=False, mask_mode="ignore")
    assert targets.mask_scales == [MAX_MASK_SCALE]


def test_iteration_prepares_all_mask_modes() -> None:
    from types import SimpleNamespace
    from trainer.frontend.app import TrainingLoop

    class Target:
        def __init__(self):
            self.calls = []

        def select(self, texture, **kwargs):
            self.calls.append((texture, kwargs))

    for mode in ("none", "ignore", "segment", "segment_and_ignore"):
        selected = []
        target = Target()
        pipeline = SimpleNamespace(targets=target,
            rasterizer=SimpleNamespace(set_tile_mask=selected.append))
        loop = object.__new__(TrainingLoop)
        loop.runtime = SimpleNamespace(pipeline=pipeline,
            queue_limiter=SimpleNamespace(before_submit=lambda: None))
        loop.mask_mode = mode
        loop.target_textures = {1: "texture"}
        loop.target_mask_tiles = {1: "mask"}
        loop.targets = SimpleNamespace(mask_scales=[1, 2], segment_scales=[1, 3])
        loop._prepare_iteration(SimpleNamespace(camera_index=1, step_number=2))
        expected = {} if mode == "none" else {"mask_scale": 2, "segment_scale": 3}
        assert target.calls == [("texture", expected)]
        assert selected == (["mask"] if mode == "ignore" else [])


def test_gpu_tile_walk_preserves_order(gpu_device) -> None:
    import slangpy as spy
    from _gpu_testkit import get_slang_session

    session = get_slang_session(gpu_device, {"MASKING_ENABLED": "1"})
    program = session.load_program(str(Path(__file__).parent / "shaders/masked_tiles.slang"),
                                   ["compareTileWalks"])
    kernel = gpu_device.create_compute_kernel(program)
    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
    mask = spy.NDBuffer(device=gpu_device, dtype="uint", shape=(64,), usage=usage)
    result = spy.NDBuffer(device=gpu_device, dtype="uint", shape=(16 * 65 * 4,), usage=usage)
    for enabled in (np.ones(64, np.uint32), (np.arange(64) % 3 != 0).astype(np.uint32)):
        mask.copy_from_numpy(enabled)
        kernel.dispatch(thread_count=[16 * 65, 1, 1], mask=mask.storage, result=result.storage)
        gpu_device.wait_for_idle()
        values = result.to_numpy().view(np.uint32).reshape(16, 65, 4)
        for shape in values:
            count, selected_count = int(shape[0, 0]), int(shape[0, 2])
            dense = shape[:count, 1]
            filtered = dense[enabled[dense] != 0]
            assert selected_count == len(filtered)
            np.testing.assert_array_equal(shape[:selected_count, 3], filtered)


def test_training_report_excludes_masked_pixels() -> None:
    import io
    import json
    import time
    from types import SimpleNamespace
    from trainer.frontend.reporting.training_reporter import TrainingReporter

    outputs = SimpleNamespace(log_txt=io.StringIO(), log_json=io.StringIO())
    state = SimpleNamespace(log=lambda *_: None, publish_training=lambda **_: None)
    reporter = TrainingReporter(outputs, SimpleNamespace(mask_mode="ignore"), None,
                                state=state, mask_enabled=True)
    reporter._started_at = time.time()
    rendered = np.zeros((2, 4, 4), dtype=np.float32)
    target = np.zeros((2, 4, 4), dtype=np.float32)
    rendered[:, :2, :3] = 1.0
    target[:, 2:, 3] = 1.0
    pipeline = SimpleNamespace(render=lambda *_: None,
        read_output_image=lambda: rendered, primitives=SimpleNamespace(count=lambda: 1))
    context = SimpleNamespace(step_number=2, camera_index=0,
        camera_entry=SimpleNamespace(camera=None), learning_rates=SimpleNamespace(mean=0.1))
    reporter.report_iteration(context=context, pipeline=pipeline, target=target, current_count=1)
    assert json.loads(outputs.log_json.getvalue())["psnr_instant"] == 99.0
    outputs.log_json = io.StringIO()
    target[..., 3] = 0.0
    reporter.report_iteration(context=context, pipeline=pipeline, target=target, current_count=1)
    assert json.loads(outputs.log_json.getvalue())["psnr_instant"] is None


def test_pipeline_rejects_mismatched_mask_specialization(gpu_device) -> None:
    import pytest
    from trainer.backend.render.pipeline import TrainingPipeline
    from trainer.config.config import LossConfig

    with pytest.raises(ValueError, match="shader specialization disagree"):
        TrainingPipeline(device=gpu_device, width=8, height=8, max_splats=1,
                         loss_config=LossConfig(mask_mode="ignore"))


def test_tile_mask_excludes_segmented_pixels() -> None:
    mask = np.full((8, 16), 0.5, dtype=np.float32)
    mask[0, 0] = 1.0
    np.testing.assert_array_equal(_tile_mask(mask, 16, 8), [1, 0])


def test_rgb_ground_truth_with_mask_is_not_redecoded(tmp_path, monkeypatch):
    from trainer.data import targets as target_module

    image_dir, mask_dir = tmp_path / "images", tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()
    image = np.full((2, 4, 3), 127, dtype=np.uint8)
    Image.fromarray(image).save(image_dir / "view.png")
    Image.fromarray(np.full((2, 4), 255, dtype=np.uint8)).save(mask_dir / "view.png")
    dataset = TargetDataset(_scene(tmp_path), 4, 2, use_alpha=False, mask_mode="ignore")
    def fail(*_args, **_kwargs):
        raise AssertionError("ground-truth export redecoded the image")
    monkeypatch.setattr(target_module, "load_colmap_image", fail)
    dataset.write_ground_truths(tmp_path / "cams")
    result = Image.open(tmp_path / "cams/cam_00/gt.png")
    assert result.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(result), image)


def test_target_selection_resets_mask_scales():
    from trainer.backend.render.targets import TargetImages

    images = object.__new__(TargetImages)
    images._owned = object()
    images._pending = None
    target = np.zeros((2, 2, 4), dtype=np.uint8)
    images.select(target, mask_scale=3.0, segment_scale=4.0)
    images.select(target)
    assert images.mask_scale == 1.0
    assert images.segment_scale == 1.0
    assert images._pending is target
