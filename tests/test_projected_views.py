# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trainer.data.camera_models import RemapTransform
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap_image
from trainer.data.dataset import Camera
from trainer.data.projected_views import export_projected_views


def _scene(tmp_path):
    height, width = 8, 10
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    geometry = np.ones((height, width), dtype=bool)
    geometry[:, :2] = False
    entries = []
    camera = Camera(np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32), (width, height))
    for folder in ('first', 'second'):
        image_dir = tmp_path / 'images' / folder
        image_dir.mkdir(parents=True)
        rgba = np.full((height, width, 4), 255, dtype=np.uint8)
        rgba[..., :3] = (32, 96, 160)
        rgba[0, 3, 3] = 0
        Image.fromarray(rgba, 'RGBA').save(image_dir / 'frame.png')
        remap = RemapTransform((width, height), xx, yy, valid_mask=geometry)
        for face in ('front', 'right'):
            entries.append(ColmapImageEntry(
                image_id=len(entries) + 1, image_name=f'{folder}/frame_{face}.png',
                source_name=f'{folder}/frame.png', camera=camera, remap=remap))
    # An unmasked panorama-like view has a fully valid training mask.
    entries.append(ColmapImageEntry(
        image_id=5, image_name='second/frame_back.png', source_name='second/frame.png', camera=camera,
        remap=RemapTransform((width, height), xx, yy)))
    return ColmapDataset(entries, tmp_path / 'images', {}), geometry


def test_export_contains_geometric_and_actual_training_masks(tmp_path, monkeypatch):
    from trainer.data import projected_views

    scene, geometry = _scene(tmp_path)
    read = projected_views.read_image_float32
    decoded = []

    def counted(path, **kwargs):
        decoded.append(Path(path))
        return read(path, **kwargs)

    monkeypatch.setattr(projected_views, 'read_image_float32', counted)
    output = tmp_path / 'out'
    assert export_projected_views(scene, output) == 5
    assert len(decoded) == 2  # Each source is decoded once for all of its faces.
    records = json.loads((output / 'manifest.json').read_text())['views']
    assert len(records) == 5
    for record in records:
        source = Path(record['source'])
        assert source.parts[0] in ('first', 'second')
        image = np.asarray(Image.open(output / record['view_path']))
        geom = np.asarray(Image.open(output / record['geometric_mask_path']))
        train = np.asarray(Image.open(output / record['training_mask_path']))
        np.testing.assert_array_equal(image[..., 3], geom)
        if record['view'].endswith('_back.png'):
            assert np.all(geom == 255) and np.all(train == 255)
        else:
            np.testing.assert_array_equal(geom > 0, geometry)
            assert train[0, 3] == 0  # Source alpha affects training, not geometry.
            assert geom[0, 3] == 255
            expected = load_colmap_image(next(e for e in scene.images if e.image_name == record['view']),
                                         scene.image_dir, 10, 8)
            np.testing.assert_array_equal(train > 0, expected[..., 3] >= .5)


def test_export_loaded_targets_matches_standalone(tmp_path):
    scene, _ = _scene(tmp_path)
    images = [load_colmap_image(entry, scene.image_dir, *entry.camera.image_size) for entry in scene.images]
    output = tmp_path / 'out'
    assert export_projected_views(scene, output, images=images) == 5
    manifest = json.loads((output / 'manifest.json').read_text())['views']
    for entry, image, record in zip(scene.images, images, manifest):
        train = np.asarray(Image.open(output / record['training_mask_path'])) > 0
        expected = image[..., 3] >= .5 if entry.remap.valid_mask is not None else np.ones(train.shape, bool)
        np.testing.assert_array_equal(train, expected)


def test_export_rejects_parent_paths(tmp_path):
    scene, _ = _scene(tmp_path)
    scene.images[0].source_name = '../outside.png'
    images = [np.zeros((8, 10, 4), dtype=np.float32) for _ in scene.images]
    with pytest.raises(ValueError, match='invalid source image path'):
        export_projected_views(scene, tmp_path / 'out', images=images)


def test_export_only_uses_cpu_loader_without_starting_training(tmp_path, monkeypatch):
    from argparse import Namespace
    from types import SimpleNamespace
    from trainer.data import colmap, projected_views
    from trainer.frontend.app import TrainingApplication

    scene, _ = _scene(tmp_path)
    observed = {}

    def load(path, **kwargs):
        observed['load'] = (path, kwargs)
        return scene

    def export(dataset, path, *, use_alpha):
        observed['export'] = (dataset, path, use_alpha)

    monkeypatch.setattr(colmap, 'load_colmap', load)
    monkeypatch.setattr(projected_views, 'export_projected_views', export)
    app = TrainingApplication.__new__(TrainingApplication)
    app.args = Namespace(scene='scene', width=640, height=640, downsample=2, init_opacity=.1,
                         fisheye_layout='five', fisheye_auto_mask=True,
                         pano_layout='cubemap', pano_fov=90., w_alpha=0.)
    app.paths = SimpleNamespace(root=tmp_path / 'run')
    app.export_projected_views_only()
    assert observed['load'][0] == 'scene'
    assert observed['load'][1]['fisheye_layout'] == 'five'
    assert observed['export'] == (scene, tmp_path / 'run' / 'projected_views', False)


def test_masks_follow_final_view_resize(tmp_path):
    scene, _ = _scene(tmp_path)
    entry = scene.images[0]
    entry.camera = Camera(entry.camera.view_matrix, entry.camera.proj_matrix, (5, 4))
    scene.images = [entry]
    output = tmp_path / 'out'
    export_projected_views(scene, output)
    record = json.loads((output / 'manifest.json').read_text())['views'][0]
    image = np.asarray(Image.open(output / record['view_path']))
    geometry = np.asarray(Image.open(output / record['geometric_mask_path']))
    training = np.asarray(Image.open(output / record['training_mask_path']))
    assert image.shape == (4, 5, 4) and geometry.shape == training.shape == (4, 5)
    expected = load_colmap_image(entry, scene.image_dir, 5, 4)
    np.testing.assert_array_equal(training > 0, expected[..., 3] >= .5)
    np.testing.assert_array_equal(image[..., 3], geometry)
