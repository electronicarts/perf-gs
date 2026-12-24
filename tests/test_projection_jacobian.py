# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Regression tests for projectionJacobian frustum-centered clamping."""

from __future__ import annotations

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute.device import SHADERS_DIR
from trainer.data.colmap import _projection_matrix

_TEST_SHADER = """
#include "{project_slang}"

[shader("compute")]
[numthreads(1, 1, 1)]
void evalJacobian(
    StructuredBuffer<float3> means_vs,
    StructuredBuffer<float4x4> projs,
    RWStructuredBuffer<float4> out_j,
    RWStructuredBuffer<float3> out_grad_z,
    uniform float2 frame_dim,
    uniform uint count)
{{
    for (uint i = 0u; i < count; ++i)
    {{
        float3x3 J = projectionJacobian(means_vs[i], projs[i], frame_dim);
        out_j[i] = float4(J[0][0], J[0][2], J[1][1], J[1][2]);

        var d_mean = diffPair(means_vs[i]);
        float3x3 dJ = float3x3(0.0);
        dJ[0][2] = 1.0;
        dJ[1][2] = 1.0;
        bwd_diff(projectionJacobian)(d_mean, projs[i], frame_dim, dJ);
        out_grad_z[i] = d_mean.d;
    }}
}}
"""


def _ref_jacobian(mean_vs: np.ndarray, proj: np.ndarray, frame_dim: tuple[float, float]) -> np.ndarray:
    w, h = frame_dim
    fx = float(proj[0, 0]) * w * 0.5
    fy = float(proj[1, 1]) * h * 0.5
    limx = 1.3 * (0.5 * w / abs(fx))
    limy = 1.3 * (0.5 * h / abs(fy))
    cx = -float(proj[0, 2]) / float(proj[0, 0])
    cy = -float(proj[1, 2]) / float(proj[1, 1])
    txtz = np.clip(mean_vs[0] / mean_vs[2], cx - limx, cx + limx)
    tytz = np.clip(mean_vs[1] / mean_vs[2], cy - limy, cy + limy)
    z = float(mean_vs[2])
    return np.array([fx / z, -fx * txtz / z, fy / z, -fy * tytz / z], dtype=np.float32)


def _run_eval(device, tmp_path, means_vs: np.ndarray, projs: np.ndarray,
              frame_dim: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    shader_path = tmp_path / "test_proj_jac.slang"
    project_path = (SHADERS_DIR / "primitives" / "gaussian" / "project.slang").as_posix()
    shader_path.write_text(_TEST_SHADER.format(project_slang=project_path), encoding="utf-8")
    kernel = device.create_compute_kernel(device.load_program(str(shader_path), ["evalJacobian"]))

    count = len(means_vs)
    means_buf = device.create_buffer(
        size=means_vs.nbytes, usage=spy.BufferUsage.shader_resource, data=means_vs)
    projs_buf = device.create_buffer(
        size=projs.nbytes, usage=spy.BufferUsage.shader_resource, data=projs)
    out_j = device.create_buffer(
        size=count * 16, usage=spy.BufferUsage.unordered_access)
    out_g = device.create_buffer(
        size=count * 12, usage=spy.BufferUsage.unordered_access)

    enc = device.create_command_encoder()
    kernel.dispatch(
        command_encoder=enc,
        thread_count=[1, 1, 1],
        means_vs=means_buf,
        projs=projs_buf,
        out_j=out_j,
        out_grad_z=out_g,
        frame_dim=spy.float2(*frame_dim),
        count=count,
    )
    device.wait_for_submit(device.submit_command_buffer(enc.finish()))
    got_j = out_j.to_numpy().view(np.float32).reshape(count, 4)
    got_g = out_g.to_numpy().view(np.float32).reshape(count, 3)
    return got_j, got_g


@pytest.mark.gpu
def test_projection_jacobian_clamps_around_frustum_center(gpu_device, tmp_path) -> None:
    width, height = 100.0, 80.0
    centered = _projection_matrix(fx=100.0, fy=80.0, cx=50.0, cy=40.0,
                                  width=int(width), height=int(height)).astype(np.float32)
    shifted = _projection_matrix(fx=100.0, fy=80.0, cx=75.0, cy=20.0,
                                 width=int(width), height=int(height)).astype(np.float32)
    flipped_y = shifted.copy()
    flipped_y[1, 1] *= -1.0
    flipped_y[1, 2] *= -1.0

    # Shifted camera center is (cx_ray, cy_ray) = (-0.25, +0.25) with lim = (0.65, 0.65).
    # Ray (-0.75, 0.75) projects to pixel (0, 80), inside the image, but old symmetric
    # clamp [-0.65, 0.65] clipped it and zeroed its x/y gradient.
    cases = [
        (centered, np.array([0.0, 0.0, 2.0], np.float32)),
        (centered, np.array([2.0, -2.0, 2.0], np.float32)),
        (shifted, np.array([-1.5, 1.5, 2.0], np.float32)),    # inside shifted frustum
        (shifted, np.array([1.2, -1.2, 2.0], np.float32)),    # outside shifted frustum
        (shifted, np.array([-2.2, 2.2, 2.0], np.float32)),    # outside far edge
        (flipped_y, np.array([-1.5, 1.5, 2.0], np.float32)),  # flipped Y axis, off-center
        (flipped_y, np.array([1.2, -1.2, 2.0], np.float32)),
    ]
    projs = np.stack([p for p, _ in cases], axis=0)
    means = np.stack([m for _, m in cases], axis=0)
    got_j, got_g = _run_eval(gpu_device, tmp_path, means, projs, (width, height))

    eps = 1e-3
    for i, (proj, mean) in enumerate(cases):
        expected = _ref_jacobian(mean, proj, (width, height))
        np.testing.assert_allclose(got_j[i], expected, rtol=1e-5, atol=1e-5)

        fd = np.zeros(3, dtype=np.float32)
        for axis in range(3):
            dp = np.zeros(3, dtype=np.float32)
            dp[axis] = eps
            jp = _ref_jacobian(mean + dp, proj, (width, height))
            jm = _ref_jacobian(mean - dp, proj, (width, height))
            fd[axis] = ((jp[1] + jp[3]) - (jm[1] + jm[3])) / (2.0 * eps)
        np.testing.assert_allclose(got_g[i], fd, rtol=2e-3, atol=2e-3)

    # Specifically confirm the interior shifted-frustum ray is unclamped (not -0.65).
    # For shifted camera at z=2, (-1.5, 1.5, 2.0) -> txtz = -0.75, tytz = +0.75.
    assert got_j[2, 1] == pytest.approx(-100.0 * (-0.75) / 2.0, abs=1e-4)
    assert got_j[2, 3] == pytest.approx(-80.0 * 0.75 / 2.0, abs=1e-4)
    assert abs(got_g[2, 0]) > 10.0 and abs(got_g[2, 1]) > 10.0
