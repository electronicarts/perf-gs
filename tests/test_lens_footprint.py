# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trainer.data.camera_models import ColmapCameraModel, five_fisheye_views
from trainer.data.lens_footprint import detect_lens_footprint


def _write_samples(directory: Path, kind: str) -> list[Path]:
    directory.mkdir()
    n = 512
    yy, xx = np.mgrid[:n, :n]
    result = []
    for i in range(5):
        image = np.zeros((n, n, 3), dtype=np.uint8)
        if kind == 'ellipse':
            inside = ((xx - 253) / 280) ** 2 + ((yy - 257) / 284) ** 2 < 1
            image[inside] = (120, 140, 160)
            # A dark object is not automatically excluded from the lens footprint.
            image[200:240, 150 + 20*i:190 + 20*i] = 0
        elif kind == 'full':
            image[:] = (120, 140, 160)
        elif kind == 'square':
            image[100:412, 100:412] = (120, 140, 160)
        path = directory / f'{i}.png'
        Image.fromarray(image).save(path)
        result.append(path)
    return result


def test_detects_consistent_lens_boundary_without_masking_dark_objects(tmp_path):
    paths = _write_samples(tmp_path / 'sources', 'ellipse')
    footprint = detect_lens_footprint(paths)
    assert footprint is not None
    x = np.array([253, 170, 0, 511], np.float32)
    y = np.array([257, 220, 0, 511], np.float32)
    np.testing.assert_array_equal(footprint.contains(x, y, 512, 512), [True, True, False, False])


@pytest.mark.parametrize('kind', ['full', 'square'])
def test_ambiguous_frames_do_not_create_lens_mask(tmp_path, kind):
    assert detect_lens_footprint(_write_samples(tmp_path / 'sources', kind)) is None


def test_few_frames_do_not_create_lens_mask(tmp_path):
    assert detect_lens_footprint(_write_samples(tmp_path / 'sources', 'ellipse')[:2]) is None


def test_footprint_removes_unphysical_rear_face_for_calibration(tmp_path):
    footprint = detect_lens_footprint(_write_samples(tmp_path / 'sources', 'ellipse'))
    params = (998.7, 1006.5, 1612., 1617., .03435819, -.0178011, -.0007984, .00036178)
    model = ColmapCameraModel(1, 5, 'OPENCV_FISHEYE', 3264, 3264, params)
    old = five_fisheye_views(model, 4, (None, None), None)
    corrected = five_fisheye_views(model, 4, (None, None), None, lens_footprint=footprint)
    assert [v.suffix for v in old][-1] == '_back'
    assert [v.suffix for v in corrected] == ['_front', '_right', '_left', '_up', '_down']
    assert corrected[1].remap.valid_mask.sum() < old[1].remap.valid_mask.sum()
    assert corrected[0].remap.valid_mask.all()


def test_refines_nonelliptical_border_but_preserves_disconnected_dark_content(tmp_path):
    paths = _write_samples(tmp_path / 'sources', 'ellipse')
    for path in paths:
        image = np.array(Image.open(path).convert('RGB'))
        # The dark indentation touches the top edge; the dark object does not.
        image[:55, 80:86] = 0
        image[250:270, 230:250] = 0
        Image.fromarray(image).save(path)
    footprint = detect_lens_footprint(paths)
    assert footprint is not None and footprint.source_validity is not None
    x = np.array([82, 240, 253], dtype=np.float32)
    y = np.array([40, 260, 100], dtype=np.float32)
    np.testing.assert_array_equal(footprint.contains(x, y, 512, 512), [False, True, True])


def test_ambiguous_dark_region_reaching_center_disables_boundary_refinement(tmp_path):
    paths = _write_samples(tmp_path / 'sources', 'ellipse')
    for path in paths:
        image = np.array(Image.open(path).convert('RGB'))
        image[:260, 80:85] = 0
        image[245:260, 80:255] = 0
        Image.fromarray(image).save(path)
    footprint = detect_lens_footprint(paths)
    # Reject the detection completely or keep the ellipse without refinement.
    assert footprint is None or footprint.source_validity is None


def test_angular_boundary_is_inferred_independently_for_each_camera():
    from trainer.data.camera_models import _observed_fisheye_angular_limit
    from trainer.data.lens_footprint import LensFootprint

    model_a = ColmapCameraModel(1, 14, 'SIMPLE_FISHEYE', 400, 400, (90., 200., 200.))
    model_b = ColmapCameraModel(2, 14, 'SIMPLE_FISHEYE', 400, 400, (90., 200., 200.))
    source_valid = np.full((256, 256), 255, dtype=np.uint8)
    footprint_a = LensFootprint(.5, .5, .35, .35, 0., source_valid)
    footprint_b = LensFootprint(.5, .5, .45, .45, 0., source_valid)
    limit_a = _observed_fisheye_angular_limit(model_a, footprint_a)
    limit_b = _observed_fisheye_angular_limit(model_b, footprint_b)
    assert limit_a is not None and limit_b is not None
    assert abs(np.rad2deg(limit_a) - np.rad2deg(140 / 90)) < 1.
    assert abs(np.rad2deg(limit_b) - np.rad2deg(180 / 90)) < 1.
    assert limit_b - limit_a > np.deg2rad(20)
    views_a = five_fisheye_views(model_a, 1, (None, None), None, lens_footprint=footprint_a)
    views_b = five_fisheye_views(model_b, 1, (None, None), None, lens_footprint=footprint_b)
    assert views_a[1].remap.valid_mask.sum() < views_b[1].remap.valid_mask.sum()


def test_no_angular_limit_without_observed_lens_boundary():
    from trainer.data.camera_models import _observed_fisheye_angular_limit
    from trainer.data.lens_footprint import LensFootprint

    model = ColmapCameraModel(1, 14, 'SIMPLE_FISHEYE', 400, 400, (90., 200., 200.))
    valid = np.full((256, 256), 255, dtype=np.uint8)
    # The ellipse is beyond the rectangular image; no source ray reaches it.
    clipped = LensFootprint(.5, .5, 1.5, 1.5, 0., valid)
    assert _observed_fisheye_angular_limit(model, clipped) is None
    # An ambiguous source boundary must not be used to infer a global FOV.
    ambiguous = LensFootprint(.5, .5, .45, .45, 0., None)
    assert _observed_fisheye_angular_limit(model, ambiguous) is None


@pytest.mark.parametrize('case', ['one_quadrant', 'inconsistent_angles'])
def test_angular_limit_requires_well_distributed_consistent_boundary(case):
    from trainer.data.camera_models import _observed_fisheye_angular_limit

    model = ColmapCameraModel(1, 14, 'SIMPLE_FISHEYE', 400, 400, (90., 200., 200.))

    class SimulatedBoundary:
        source_validity = np.ones((1, 1), dtype=np.uint8)

        def contains(self, map_x, map_y, width, height):
            x, y = map_x + .5 - 200., map_y + .5 - 200.
            if case == 'one_quadrant':
                radius = np.where((x > 0) & (y > 0), 120., 1000.)
            else:
                radius = np.where(x > 0, 110., 150.)
            return np.hypot(x, y) <= radius

    assert _observed_fisheye_angular_limit(model, SimulatedBoundary()) is None
