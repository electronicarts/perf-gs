# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Parity checks for the single-workgroup SfM PCG reduction path."""

import numpy as np
from trainer.backend.sfm import BundleAdjuster, GlobalPositioner, RotationAverager
from trainer.backend.sfm.buffers import (
    GP_MAX_REDUCE_BLOCKS,
    allocate_global_positioning_buffers,
    reduction_block_count,
)


def test_single_workgroup_pcg_reduction_matches_two_pass(gpu_device) -> None:
    solver = GlobalPositioner.create(gpu_device)
    rng = np.random.default_rng(42)
    tol_sq = 1e-4

    for count in (1, 128, 256, 257):
        buffers = allocate_global_positioning_buffers(gpu_device, count, 1, 1)
        a = rng.normal(size=(count, 4)).astype(np.float32)
        b = rng.normal(size=(count, 4)).astype(np.float32)
        a[:, 3] = b[:, 3] = 0
        blocks_key, count_key = "num_blocks", "num_cameras"
        blocks = reduction_block_count(count)

        for mode, scenario in ((0, "active"), (1, "active"), (2, "active"),
                               (1, "converged"), (2, "converged"),
                               (1, "tiny_rz"), (2, "tiny_rz"),
                               (1, "breakdown"), (2, "breakdown"),
                               (1, "negative"), (1, "nonfinite"),
                               (1, "stale_inf"), (2, "stale_nan")):
            vec_b = b.copy()
            if scenario == "negative":
                vec_b = -a
            elif scenario == "nonfinite":
                vec_b[0, 0] = np.nan
            state = np.array([2., 3., 0., 0., 0., 0., 0., 0.], dtype=np.float32)
            if scenario in ("converged", "stale_inf", "stale_nan"):
                state[0] = 1e-8
            elif scenario == "tiny_rz":
                state[0] = 5e-31
                state[1] = 1e-26
            elif scenario == "breakdown":
                state[5] = 1.

            def execute(fused: bool) -> np.ndarray:
                buffers.pcg_p.copy_from_numpy(a.reshape(-1))
                buffers.pcg_q.copy_from_numpy(vec_b.reshape(-1))
                buffers.pcg_scalars.copy_from_numpy(state)
                partials = np.zeros(GP_MAX_REDUCE_BLOCKS, dtype=np.float32)
                partials[0] = (np.inf if scenario == "stale_inf"
                               else np.nan if scenario == "stale_nan" else 0.25)
                buffers.dot_partials.copy_from_numpy(partials)

                def record() -> None:
                    if fused:
                        solver._record_pcg_dot_and_scalar(
                            buffers, buffers.pcg_p, buffers.pcg_q, blocks, tol_sq, mode=mode,
                        )
                        return
                    solver._dispatch(
                        solver._k.pcg_dot_blocks, "test_dot",
                        thread_count=[blocks * 256, 1, 1],
                        vec_a=buffers.pcg_p.storage, vec_b=buffers.pcg_q.storage,
                        dot_partials=buffers.dot_partials.storage,
                        pcg_scalars=buffers.pcg_scalars.storage,
                        tol_sq=-1.0 if mode == 0 else tol_sq,
                        **{count_key: count, blocks_key: blocks},
                    )
                    solver._dispatch(
                        solver._k.pcg_reduce_scalar, "test_reduce",
                        thread_count=[256, 1, 1], dot_partials=buffers.dot_partials.storage,
                        pcg_scalars=buffers.pcg_scalars.storage,
                        mode=mode, tol_sq=tol_sq, **{blocks_key: blocks},
                    )

                solver._submit_and_wait("test_pcg_reduction", record)
                return np.asarray(buffers.pcg_scalars.to_numpy(), dtype=np.float32).copy().ravel()

            np.testing.assert_array_equal(execute(True), execute(False),
                                          err_msg=f"count={count} mode={mode} {scenario}")


def test_pcg_scalar_noise_floor_avoids_false_breakdown_and_keeps_real_breakdown(gpu_device) -> None:
    """Tiny rz0/rz noise floors do not flag breakdown while true breakdowns do."""
    gp = GlobalPositioner.create(gpu_device)
    ba = BundleAdjuster.create(gpu_device)
    ra = RotationAverager.create(gpu_device)
    buffers = allocate_global_positioning_buffers(gpu_device, 1, 1, 1)

    solvers = (
        ("gp", gp, gp._k.pcg_reduce_scalar, "num_blocks"),
        ("ba", ba, ba._k.pcg_reduce_scalar, "num_reduce_blocks"),
        ("ra", ra, ra._k.pcg_reduce_scalar, "num_blocks"),
    )

    def run_scalar(solver, kernel, count_key: str, state: np.ndarray, partial: float, mode: int, tol_sq: float) -> np.ndarray:
        buffers.pcg_scalars.copy_from_numpy(state.astype(np.float32))
        partials = np.zeros(GP_MAX_REDUCE_BLOCKS, dtype=np.float32)
        partials[0] = partial
        buffers.dot_partials.copy_from_numpy(partials)
        solver._submit_and_wait(
            "test_scalar_state",
            lambda: solver._dispatch(
                kernel,
                "test_scalar_state",
                thread_count=[256, 1, 1],
                dot_partials=buffers.dot_partials.storage,
                pcg_scalars=buffers.pcg_scalars.storage,
                mode=mode,
                tol_sq=tol_sq,
                **{count_key: 1},
            ),
        )
        return np.asarray(buffers.pcg_scalars.to_numpy(), dtype=np.float32).copy().ravel()

    tol_sq = 1e-10
    for name, solver, kernel, count_key in solvers:
        # Case A: 0 < rz0 <= 1e-30 after mode=0 followed by mode=1 with pq = 0.0 -> clean no-op, status = 0.
        s0 = run_scalar(solver, kernel, count_key, np.zeros(8), 5e-31, mode=0, tol_sq=-1.0)
        assert s0[5] == 0.0, f"{name} mode=0 failed"
        s1 = run_scalar(solver, kernel, count_key, s0, 0.0, mode=1, tol_sq=tol_sq)
        assert s1[5] == 0.0 and s1[3] == 0.0 and s1[6] == 0.0, f"{name} triggered false breakdown: {s1}"

        # Case B: noise-floor gradient (rz = 1e-26 <= 1e-24) with non-negative underflowed curvature -> clean exit.
        s_noise = np.array([1e-26, 1e-20, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        s_noise_out = run_scalar(solver, kernel, count_key, s_noise, 0.0, mode=1, tol_sq=tol_sq)
        assert s_noise_out[5] == 0.0 and s_noise_out[3] == 0.0 and s_noise_out[0] == 0.0, f"{name} noise fail: {s_noise_out}"

        # Case C: real zero or negative curvature at macro gradient -> breakdown status = 1.
        s_macro = np.array([2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        s_zero_curv = run_scalar(solver, kernel, count_key, s_macro, 0.0, mode=1, tol_sq=tol_sq)
        assert s_zero_curv[5] == 1.0 and s_zero_curv[3] == 0.0, f"{name} missed zero-curvature breakdown"
        s_neg_curv = run_scalar(solver, kernel, count_key, s_macro, -0.5, mode=1, tol_sq=tol_sq)
        assert s_neg_curv[5] == 1.0 and s_neg_curv[3] == 0.0, f"{name} missed negative-curvature breakdown"

        # Both inputs are finite, yet their quotient exceeds float32 range.
        for mode, rz, partial, slot in ((1, 1e20, 1e-20, 3), (2, 1e-20, 1e20, 4)):
            state = np.array([rz, rz, 0, 0, 0, 0, 0, 0], np.float32)
            result = run_scalar(solver, kernel, count_key, state, partial, mode, tol_sq)
            assert result[5] == 2 and result[slot] == 0
            assert np.all(np.isfinite(result))
