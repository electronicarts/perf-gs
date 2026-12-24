# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""FlyCamera mouse-look must be screen-relative at ANY roll.

The bug: rotate() fed the mouse delta into world-referenced yaw/pitch with a
roll compensation that rotated by the wrong sign, so look-around was correct
at roll=0 but skewed/tumbled as roll grew (worse with the r/t roll keys).

The invariant (convention-free): a given mouse drag (dx, dy), expressed in the
camera's CURRENT screen basis (rolled right/up), must produce the same forward
motion regardless of roll. We measure it at roll=0 (the known-good reference)
and require every rolled camera to reproduce the same screen-space response.
"""

from __future__ import annotations

import numpy as np
import pytest

from _gpu_testkit import require_or_skip_backend
from trainer.backend.compute.device import create_device
from trainer.data.dataset import Camera
from trainer.frontend.scene import CameraSet
from trainer.frontend.viewer.viewer import FlyCamera, Viewer, _CameraRig


def _screen_response(roll_deg: float, dx: float, dy: float) -> tuple[float, float]:
    """Apply rotate(dx, dy) to a camera at the given roll and return the change
    in the forward vector projected onto that camera's (right, up) screen
    basis. Small deltas keep the forward(yaw,pitch) map ~linear."""
    cam = FlyCamera(yaw=20.0, pitch=-10.0, roll=roll_deg)
    r = cam.right.copy()
    u = cam.up.copy()
    f0 = cam.forward.copy()
    cam.rotate(dx, dy)
    df = cam.forward - f0
    return float(np.dot(df, r)), float(np.dot(df, u))


@pytest.mark.parametrize("roll", [0.0, 30.0, 45.0, 90.0, -60.0, 150.0])
@pytest.mark.parametrize("drag", [(1.0, 0.0), (0.0, 1.0), (0.7, -0.5)])
def test_look_is_screen_relative_under_roll(roll: float, drag: tuple) -> None:
    dx, dy = drag
    # Reference: the response in the roll=0 screen frame (the behavior the user
    # confirms is correct for level cameras).
    ref = _screen_response(0.0, dx, dy)
    got = _screen_response(roll, dx, dy)
    assert got[0] == pytest.approx(ref[0], abs=2e-3), (
        f"roll={roll} drag={drag}: screen-right response {got[0]:.4f} "
        f"!= reference {ref[0]:.4f}")
    assert got[1] == pytest.approx(ref[1], abs=2e-3), (
        f"roll={roll} drag={drag}: screen-up response {got[1]:.4f} "
        f"!= reference {ref[1]:.4f}")


def test_basis_orthonormal_and_rolls() -> None:
    """Sanity: right/up/forward stay orthonormal as roll varies."""
    for roll in [0.0, 37.0, 90.0, -120.0]:
        cam = FlyCamera(yaw=15.0, pitch=25.0, roll=roll)
        r, u, f = cam.right, cam.up, cam.forward
        for v in (r, u, f):
            assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-6)
        assert np.dot(r, u) == pytest.approx(0.0, abs=1e-6)
        assert np.dot(r, f) == pytest.approx(0.0, abs=1e-6)
        assert np.dot(u, f) == pytest.approx(0.0, abs=1e-6)


def _fake_camera(index: int):
    """A Camera whose view matrix is a pure translation along +x."""
    view = np.eye(4, dtype=np.float32)
    view[0, 3] = float(index)
    proj = np.eye(4, dtype=np.float32)
    return Camera(view_matrix=view, proj_matrix=proj, image_size=(100, 80))


def test_attaching_a_scene_stays_in_free_fly_by_default() -> None:
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))

    rig.set_camera_sets(_sets(eval_=("a", "b")))

    assert rig.index == -1
    assert rig.selection() == 0
    assert rig.exact is None


def test_the_point_cloud_preview_parks_on_the_first_camera() -> None:
    """Without this the preview is invisible: the fly camera sits at the origin
    and a scene reconstructed anywhere else renders off-screen, which reads as
    "the dataset failed to load"."""
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))

    rig.set_camera_sets(_sets(eval_=("a", "b")), snap=True)

    assert rig.index == 0
    assert rig.selection() == 1
    assert "a" in rig.label()


def test_snapping_an_empty_scene_falls_back_to_free_fly() -> None:
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))

    rig.set_camera_sets((), snap=True)

    assert rig.index == -1


@pytest.mark.gpu
def test_point_cloud_preview_after_shader_reload() -> None:
    try:
        device = create_device(enable_hot_reload=True)
    except Exception as exc:  # noqa: BLE001
        require_or_skip_backend("vulkan", exc)

    viewer = Viewer(
        device, width=16, height=16, max_splats=8, max_sort_pairs=2048, sh_degree=1,
    )
    points = {
        "means": np.array([[0, 0, 3]], dtype=np.float32),
        "log_scales": np.zeros((1, 3), dtype=np.float32),
        "rot_quats": np.array([[1, 0, 0, 0]], dtype=np.float32),
        "opacities": np.array([0.1], dtype=np.float32),
        "color_logits": np.zeros((1, 3), dtype=np.float32),
    }
    assert viewer.preview_points(points) == 1

    reloads = []
    device.register_shader_hot_reload_callback(reloads.append)
    device.wait_for_idle()
    device.reload_all_programs()
    assert reloads
    viewer._pipeline.on_hot_reload()
    points["means"][0, 0] = 1.0
    assert viewer.preview_points(points) == 1
    primitives = viewer._pipeline.primitives
    np.testing.assert_array_equal(primitives.read()["mean"], points["means"])
    features = np.full((1, 9), 0.125, dtype=np.float32)
    primitives.write_features_rest(features)
    np.testing.assert_array_equal(primitives.read_features_rest(1), features)


def test_switching_sets_lists_the_other_split_and_keeps_the_view() -> None:
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))
    rig.set_camera_sets(_sets(eval_=("e1",), train=("t1", "t2")), snap=True)
    pose = rig.cam.eye.copy()

    rig.select_set(1)

    assert rig.set_names() == ["eval  (1)", "train  (2)"]
    assert rig.names() == ["Free-fly", "01  t1", "02  t2"]
    assert rig.index == -1, "an index into the old set must not carry over"
    np.testing.assert_array_equal(rig.cam.eye, pose)
    rig.step(+1)
    assert rig.current_name() == "t1"
    assert rig.label().startswith("train cam 1/2")


def test_a_new_scene_keeps_the_chosen_set_listed() -> None:
    """The hub re-attaches at Train; a user who picked training views keeps them."""
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))
    rig.set_camera_sets(_sets(eval_=("e1",), train=("t1",)))
    rig.select_set(1)

    rig.set_camera_sets(_sets(eval_=("e2",), train=("t2", "t3")))

    assert rig.names() == ["Free-fly", "01  t2", "02  t3"]


def _sets(*, eval_=(), train=()) -> tuple[CameraSet, CameraSet]:
    def named(names):
        return tuple((name, _fake_camera(i)) for i, name in enumerate(names))
    return CameraSet("eval", named(eval_)), CameraSet("train", named(train))


def test_snapped_camera_preserves_off_center_projection_at_viewer_resolution():
    target = Camera(
        view_matrix=np.eye(4, dtype=np.float32),
        proj_matrix=np.eye(4, dtype=np.float32),
        image_size=(160, 90),
    )
    target.proj_matrix[0, 2] = 0.21
    target.proj_matrix[1, 2] = -0.17
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))
    rig.set_camera_sets((CameraSet("eval", (("a", target),)),), snap=True)

    camera = rig.camera(960, 540, 16 / 9)
    assert camera.image_size == (960, 540)
    np.testing.assert_array_equal(camera.proj_matrix, target.proj_matrix)


@pytest.mark.parametrize(
    "src_size,dst_size,fx,fy,cx,cy",
    [
        ((800, 600), (1280, 540), 800.0, 800.0, 440.0, 270.0),
        ((1600, 600), (800, 600), 800.0, 800.0, 880.0, 270.0),
    ],
)
def test_snapped_camera_preserves_square_pixels_on_aspect_mismatch(
    src_size, dst_size, fx, fy, cx, cy,
) -> None:
    from trainer.data.colmap import _projection_matrix

    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    proj = _projection_matrix(fx, fy, cx, cy, src_w, src_h)
    target = Camera(np.eye(4, dtype=np.float32), proj, src_size)
    rig = _CameraRig(fovy=45.0, render_size=dst_size)
    rig.set_camera_sets((CameraSet("train", (("cam0", target),)),), snap=True)

    out = rig.camera(dst_w, dst_h, dst_w / dst_h)
    assert out.image_size == dst_size
    fx_out = float(out.proj_matrix[0, 0]) * dst_w / 2.0
    fy_out = float(out.proj_matrix[1, 1]) * dst_h / 2.0
    assert fx_out / fy_out == pytest.approx(1.0, abs=1e-5)
    # Off-center principal-point angular offset stays invariant.
    cx_out = (float(out.proj_matrix[0, 2]) + 1.0) * dst_w / 2.0
    cy_out = (float(out.proj_matrix[1, 2]) + 1.0) * dst_h / 2.0
    assert (cx_out - dst_w / 2.0) / fx_out == pytest.approx((cx - src_w / 2.0) / fx, abs=1e-5)
    assert (cy_out - dst_h / 2.0) / fy_out == pytest.approx((cy - src_h / 2.0) / fy, abs=1e-5)


def test_snapped_camera_preserves_square_pixels_after_window_resize() -> None:
    from trainer.data.colmap import _projection_matrix

    src_w, src_h, fx, fy, cx, cy = 800, 600, 800.0, 800.0, 440.0, 270.0
    proj = _projection_matrix(fx, fy, cx, cy, src_w, src_h)
    target = Camera(np.eye(4, dtype=np.float32), proj, (src_w, src_h))
    rig = _CameraRig(fovy=45.0, render_size=(960, 540))
    rig.set_camera_sets((CameraSet("train", (("cam0", target),)),), snap=True)

    for surf_w, surf_h in ((960, 540), (1280, 540), (400, 900)):
        out = rig.camera(960, 540, surf_w / surf_h)
        assert out.image_size == (960, 540)
        fx_disp = float(out.proj_matrix[0, 0]) * surf_w / 2.0
        fy_disp = float(out.proj_matrix[1, 1]) * surf_h / 2.0
        assert fx_disp / fy_disp == pytest.approx(1.0, abs=1e-5)
        cx_disp = (float(out.proj_matrix[0, 2]) + 1.0) * surf_w / 2.0
        cy_disp = (float(out.proj_matrix[1, 2]) + 1.0) * surf_h / 2.0
        assert (cx_disp - surf_w / 2.0) / fx_disp == pytest.approx((cx - src_w / 2.0) / fx, abs=1e-5)
        assert (cy_disp - surf_h / 2.0) / fy_disp == pytest.approx((cy - src_h / 2.0) / fy, abs=1e-5)
