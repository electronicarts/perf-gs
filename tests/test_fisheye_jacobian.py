# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Check the full thin-prism fold guard against numerical derivatives."""
import numpy as np
import pytest

from trainer.data.camera_models import (
    ColmapCameraModel,
    _project_fisheye_normalized,
    _thin_prism_distortion_and_jacobian,
    _thin_prism_validity,
    five_fisheye_views,
)


def _distort(u, v, p):
    k1, k2, p1, p2, k3, k4, sx, sy = p
    r2 = u*u + v*v
    radial = 1 + k1*r2 + k2*r2**2 + k3*r2**3 + k4*r2**4
    return (u*radial + 2*p1*u*v + p2*(3*u*u + v*v) + sx*r2,
            v*radial + p1*(u*u + 3*v*v) + 2*p2*u*v + sy*r2)


@pytest.mark.parametrize('seed', range(5))
def test_full_jacobian_matches_independent_finite_difference(seed):
    rng = np.random.default_rng(seed)
    u, v = rng.uniform(-1.8, 1.8, (2, 200))
    p = tuple(rng.uniform(-0.1, 0.1, 8))
    xd, yd, j00, j01, j10, j11 = _thin_prism_distortion_and_jacobian(u, v, p)
    eps = 1e-6
    xp, yp = _distort(u + eps, v, p)
    xm, ym = _distort(u - eps, v, p)
    xpv, ypv = _distort(u, v + eps, p)
    xmv, ymv = _distort(u, v - eps, p)
    np.testing.assert_allclose((xd, yd), _distort(u, v, p), atol=1e-12)
    for actual, expected in zip((j00, j10, j01, j11),
                                ((xp-xm)/(2*eps), (yp-ym)/(2*eps),
                                 (xpv-xmv)/(2*eps), (ypv-ymv)/(2*eps))):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)


def test_full_jacobian_rejects_tangential_fold_missed_by_radial_check():
    params = (0., 0., .5, 0., 0., 0., 0., 0.)
    u, v = np.array([0.]), np.array([-.4])
    _, _, valid = _thin_prism_validity(u, v, params)
    assert not valid[0]
    assert 1.0 > 0.05  # The old radial-only derivative is identically one.


def test_forward_hemisphere_agrees_with_existing_colmap_formula():
    rng = np.random.default_rng(12)
    x, y = rng.uniform(-2., 2., (2, 300))
    params = (-.03, .01, .004, -.005, .002, -.0002, .001, -.003)
    theta = np.arctan(np.hypot(x, y))
    scale = np.divide(theta, np.hypot(x, y), out=np.ones_like(theta), where=theta > 1e-12)
    xd, yd, _ = _thin_prism_validity(x*scale, y*scale, params)
    ox, oy, _ = _project_fisheye_normalized('THIN_PRISM_FISHEYE', params, x, y)
    np.testing.assert_allclose((xd, yd), (ox, oy), rtol=1e-12, atol=1e-12)


def test_five_view_validity_masks_out_folded_projection():
    params = (0., 0., .5, 0., 0., 0., 0., 0.)
    model = ColmapCameraModel(1, 10, 'THIN_PRISM_FISHEYE', 256, 256,
                              (35., 35., 128., 128., *params))
    views = five_fisheye_views(model, 1, (None, None), None)
    face = views[0]
    x, y = np.meshgrid((np.arange(face.width)+.5-face.cx)/face.fx,
                       (np.arange(face.height)+.5-face.cy)/face.fy)
    theta = np.arctan(np.hypot(x, y))
    scale = np.divide(theta, np.hypot(x, y), out=np.ones_like(theta), where=theta > 1e-12)
    _, _, valid = _thin_prism_validity(x*scale, y*scale, params)
    assert np.any(~valid)
    assert not np.any(face.remap.valid_mask & ~valid)


def test_validity_matches_numerical_jacobian():
    rng = np.random.default_rng(19)
    u, v = rng.uniform(-1.7, 1.7, (2, 4000))
    params = (.02, -.03, .08, -.07, .01, -.001, .08, -.04)
    eps = 1e-6
    xd, yd = _distort(u, v, params)
    xp, yp = _distort(u + eps, v, params)
    xm, ym = _distort(u - eps, v, params)
    xpv, ypv = _distort(u, v + eps, params)
    xmv, ymv = _distort(u, v - eps, params)
    j00, j10 = (xp-xm)/(2*eps), (yp-ym)/(2*eps)
    j01, j11 = (xpv-xmv)/(2*eps), (ypv-ymv)/(2*eps)
    jacobians = np.stack((j00, j01, j10, j11), axis=-1).reshape(-1, 2, 2)
    singular = np.linalg.svd(jacobians, compute_uv=False)
    determinant = np.linalg.det(jacobians)
    expected = ((determinant > 0.) & (singular[:, 1] >= 1e-3)
                & (singular[:, 1] * 100. >= singular[:, 0]))
    _, _, actual = _thin_prism_validity(u, v, params)
    np.testing.assert_array_equal(actual, expected)
    assert actual.any() and (~actual).any()


def test_identity_distortion_is_valid_at_fisheye_angles():
    angles = np.linspace(-2.2, 2.2, 31)
    u, v = np.meshgrid(angles, angles)
    xd, yd, valid = _thin_prism_validity(u, v, (0.,) * 8)
    np.testing.assert_array_equal(valid, True)
    np.testing.assert_array_equal(xd, u)
    np.testing.assert_array_equal(yd, v)


def test_near_singular_mapping_is_rejected():
    # p1 modifies both diagonal entries along the vertical axis.
    u = np.array([0.])
    v = np.array([-0.332])
    params = (0., 0., .5, 0., 0., 0., 0., 0.)
    _, _, valid = _thin_prism_validity(u, v, params)
    assert not valid[0]


@pytest.mark.parametrize('name,params', [
    ('SIMPLE_FISHEYE', (50., 64., 64.)),
    ('FISHEYE', (50., 51., 64., 64.)),
    ('SIMPLE_RADIAL_FISHEYE', (50., 64., 64., -.01)),
    ('RADIAL_FISHEYE', (50., 64., 64., -.01, .001)),
    ('OPENCV_FISHEYE', (50., 51., 64., 64., -.01, .001, 0., 0.)),
    ('THIN_PRISM_FISHEYE', (50., 51., 64., 64., -.01, .001, .001, -.001, 0., 0., 0., 0.)),
    ('RAD_TAN_THIN_PRISM_FISHEYE', (50., 51., 64., 64., -.01, .001, 0., 0., 0., 0., .001, -.001, 0., 0., 0., 0.)),
    ('FOV', (50., 51., 64., 64., .8)),
])
def test_multi_view_projection_matches_forward_colmap_model(name, params):
    from trainer.data.camera_models import CAMERA_MODELS_BY_NAME, _project_wide_ray
    model = ColmapCameraModel(1, CAMERA_MODELS_BY_NAME[name].model_id, name, 128, 128, params)
    u = np.array([-.7, -.1, 0., .3, .8])
    v = np.array([.5, .2, 0., -.4, .6])
    rays = np.stack((u, v, np.ones_like(u)), axis=-1)
    a, b, _ = _project_wide_ray(model, rays)
    start = 3 if name in ('SIMPLE_FISHEYE', 'SIMPLE_RADIAL_FISHEYE', 'RADIAL_FISHEYE') else 4
    x, y, _ = _project_fisheye_normalized(name, params[start:], u, v)
    np.testing.assert_allclose((a, b), (x, y), rtol=1e-12, atol=1e-12)
    views = five_fisheye_views(model, 1, (None, None), None)
    assert len(views) >= 5
    assert all(view.remap.valid_mask is not None for view in views)


def test_sensor_covering_rear_hemisphere_adds_view():
    model = ColmapCameraModel(1, 15, 'FISHEYE', 256, 256, (35., 35., 128., 128.))
    views = five_fisheye_views(model, 1, (None, None), None)
    assert len(views) == 6
    assert views[-1].suffix == '_back'
    assert views[-1].remap.valid_mask.any()


def test_rad_tan_thin_prism_matches_colmap_parameter_order():
    from trainer.data.camera_models import _project_wide_ray
    extra = (.03, -.01, .001, 0., 0., 0., .02, -.03, .004, .002, -.006, .001)
    model = ColmapCameraModel(1, 11, 'RAD_TAN_THIN_PRISM_FISHEYE', 128, 128,
                              (50., 50., 64., 64., *extra))
    ray = np.array([[.4, -.2, 1.]])
    x, y, valid = _project_wide_ray(model, ray)
    theta = np.arctan(np.hypot(.4, -.2))
    u, v = theta * np.array([.4, -.2]) / np.hypot(.4, -.2)
    radial = 1 + sum(extra[i] * theta ** (2 * (i + 1)) for i in range(6))
    a, b = u * radial, v * radial
    r2 = a*a + b*b
    p0, p1, s0, s1, s2, s3 = extra[6:]
    expected_x = a + 2*p1*a*b + p0*(r2 + 2*a*a) + s0*r2 + s1*r2*r2
    expected_y = b + 2*p0*a*b + p1*(r2 + 2*b*b) + s2*r2 + s3*r2*r2
    assert valid[0]
    np.testing.assert_allclose([x[0], y[0]], [expected_x, expected_y], atol=1e-12)
