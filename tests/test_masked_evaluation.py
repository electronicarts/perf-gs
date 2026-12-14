# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import io
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from trainer.frontend.evaluation.evaluation import eval_test_psnr_srgb, run_eval_sweep
from trainer.frontend.evaluation.run_report import evaluate_test_views


class Pipeline:
    def __init__(self, rendered):
        self.rendered = rendered
        self.runtime = SimpleNamespace(wait_for_idle=lambda: None)
        self.primitives = SimpleNamespace(count=lambda: 3)

    def render(self, camera):
        pass

    def read_output_image(self):
        return self.rendered

    def read_bin_debug(self):
        return np.zeros(2), np.zeros((16, 16)), 0, 0


def test_all_evaluation_paths_use_validity_mask(tmp_path):
    rgb = np.full((16, 16, 3), .5, dtype=np.float32)
    mask = np.ones((16, 16), dtype=np.float32)
    mask[:, :8] = 0
    target = np.dstack((rgb, mask))
    rendered = np.dstack((rgb.copy(), np.ones_like(mask)))
    rendered[:, :8, :3] = 0
    pipeline = Pipeline(rendered)
    entry = SimpleNamespace(camera=0, image_name='frame.png',
                            remap=SimpleNamespace(valid_mask=np.ones_like(mask)))
    scene = SimpleNamespace(images=[entry])
    assert eval_test_psnr_srgb(pipeline, scene, [0], [target])[0] == 99.0
    stream = io.StringIO()
    run_eval_sweep(pipeline=pipeline, scene=scene, it=1, test_indices=[0],
                   targets_srgb=[target], targets_linear=lambda _: rgb,
                   cams_dir=tmp_path, eval_curve_json=stream, t_start=time.time(),
                   eval_time_total=0., eval_holdout=True)
    score = json.loads(stream.getvalue())
    assert score['psnr_srgb'] == 99.0
    assert score['ssim_srgb'] == pytest.approx(1.0, abs=1e-10)
    assert score['n_eval_cams'] == 1
    per_view, summary = evaluate_test_views(pipeline, scene, [0], [target], render_dir=None)
    assert per_view[0]['psnr_srgb'] == 99.0
    assert summary['ssim_srgb'] == pytest.approx(1.0, abs=1e-10)


def test_empty_validity_is_skipped_or_reported(tmp_path):
    rgba = np.zeros((16, 16, 4), dtype=np.float32)
    pipeline = Pipeline(rgba)
    scene = SimpleNamespace(images=[SimpleNamespace(camera=0, image_name='empty.png',
                                                     remap=SimpleNamespace(valid_mask=True))])
    with pytest.raises(ValueError, match='No valid pixels'):
        eval_test_psnr_srgb(pipeline, scene, [0], [rgba])
    with pytest.raises(ValueError, match='No valid pixels'):
        run_eval_sweep(pipeline=pipeline, scene=scene, it=1, test_indices=[0],
                       targets_srgb=[rgba], targets_linear=lambda _: rgba[..., :3],
                       cams_dir=tmp_path, eval_curve_json=io.StringIO(), t_start=time.time(),
                       eval_time_total=0., eval_holdout=True)


def test_final_metrics_use_validity_mask(tmp_path, monkeypatch):
    from trainer.frontend.evaluation import post_training

    rgb = np.full((16, 16, 3), .5, dtype=np.float32)
    mask = np.ones((16, 16), dtype=np.float32)
    mask[:, :8] = 0
    target = np.dstack((rgb, mask))
    rendered = np.dstack((rgb.copy(), np.ones_like(mask)))
    rendered[:, :8, :3] = 0
    pipeline = Pipeline(rendered)
    entry = SimpleNamespace(camera=0, image_name='frame.png',
                            remap=SimpleNamespace(valid_mask=np.ones_like(mask)))
    scene = SimpleNamespace(images=[entry])
    monkeypatch.setattr(post_training, 'save_ply', lambda *_: None)
    args = SimpleNamespace(profile_run=False, compute_final_metrics=True, evaluation=True,
                           psnr_curve=False, mip_splatting=False, eval_holdout=True, save_ply=False)
    post_training.run_post_training(
        pipeline=pipeline, scene=scene, args=args, run_dir=tmp_path, cams_dir=tmp_path / 'cams',
        targets_srgb=[target], targets_linear=lambda _: rgb, test_indices=[0], stride=8,
        n_cams=1, train_wall_s=1., completed_iters=1, t_start=time.time())
    summary = json.loads((tmp_path / 'final_psnr.json').read_text())
    assert summary['psnr_srgb'] == 99.0
    assert summary['ssim_srgb'] == pytest.approx(1.0, abs=1e-10)


def test_lpips_skips_partially_masked_views(tmp_path, monkeypatch):
    from trainer.common import perceptual

    called = []
    monkeypatch.setattr(perceptual, 'load', lambda: True)
    monkeypatch.setattr(perceptual, 'lpips', lambda *_: called.append(True) or .5)
    rgb = np.full((16, 16, 3), .5, dtype=np.float32)
    mask = np.ones((16, 16), dtype=np.float32)
    mask[:, :8] = 0
    target = np.dstack((rgb, mask))
    pipeline = Pipeline(np.dstack((rgb, np.ones_like(mask))))
    scene = SimpleNamespace(images=[SimpleNamespace(camera=0, image_name='frame.png',
                                                     remap=SimpleNamespace(valid_mask=True))])
    stream = io.StringIO()
    run_eval_sweep(pipeline=pipeline, scene=scene, it=1, test_indices=[0],
                   targets_srgb=[target], targets_linear=lambda _: rgb,
                   cams_dir=tmp_path, eval_curve_json=stream, t_start=time.time(),
                   eval_time_total=0., eval_holdout=True, with_lpips=True)
    assert json.loads(stream.getvalue())['lpips'] is None
    per_view, summary = evaluate_test_views(pipeline, scene, [0], [target],
                                             render_dir=None, with_lpips=True)
    assert per_view[0]['lpips'] is None and summary['n_lpips_views'] == 0
    assert called == []
