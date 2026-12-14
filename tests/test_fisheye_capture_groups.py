# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from pathlib import Path

import numpy as np
import pytest

from trainer.data.camera_models import ColmapCameraModel
from trainer.data.colmap import _infer_synchronized_fisheye_groups
from trainer.frontend.scene import holdout_split


def _records(*, unsynchronized=False, same_basename=False):
    cameras = {i: ColmapCameraModel(i, 5, 'OPENCV_FISHEYE', 32, 32,
                                     (12., 12., 16., 16., 0., 0., 0., 0.)) for i in (1, 2)}
    records = []
    for sensor in (1, 2):
        for frame in range(8):
            name = f'{frame:04d}.jpg' if same_basename else f'frame_{frame:04d}_lens{sensor}.jpg'
            offset = 0.1 * (sensor - 1)
            if unsynchronized and sensor == 2:
                offset += frame * .3
            records.append(dict(name=f'camera{sensor}/{name}', camera_id=sensor,
                                qw=1., qx=0., qy=0., qz=0.,
                                tx=float(frame) + offset, ty=0., tz=0.))
    return records, cameras


@pytest.mark.parametrize('same_basename', [False, True])
def test_fisheye_capture_groups_keep_both_sensors_and_all_faces_together(same_basename):
    records, cameras = _records(same_basename=same_basename)
    groups = _infer_synchronized_fisheye_groups(records, cameras)
    assert len(groups) == 16 and len(set(groups.values())) == 8
    for a, b in zip(records[:8], records[8:]):
        assert groups[a['name']] == groups[b['name']]
    all_groups = [groups[rec['name']] for rec in records for _ in range(5)]
    test, train = holdout_split(len(all_groups), 4, True, groups=all_groups)
    assert {all_groups[i] for i in test}.isdisjoint({all_groups[i] for i in train})
    assert len(test) == 20 and len(train) == 60


def test_inconsistent_relative_poses_are_not_assumed_synchronized():
    records, cameras = _records(unsynchronized=True)
    assert _infer_synchronized_fisheye_groups(records, cameras) == {}


def test_partial_or_ambiguous_names_do_not_get_grouped():
    records, cameras = _records()
    for rec in records[11:]:
        rec['name'] = 'other/' + Path(rec['name']).name
        rec['name'] = rec['name'].replace('frame_', 'unrelated_')
    assert _infer_synchronized_fisheye_groups(records, cameras) == {}
