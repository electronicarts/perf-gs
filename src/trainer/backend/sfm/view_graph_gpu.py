# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""SlangPy compute acceleration for two-view Essential matrix verification."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from threading import Event

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import _DEFAULT_BUFFER_USAGE, _make_labeled_ndbuffer
from trainer.backend.sfm.buffers import GP_LINEAR_DISPATCH_WIDTH
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.colmap_io import SfMCamera, SfMImage, SfMPair, TwoViewConfig
from trainer.backend.sfm.view_graph import _looks_like_pure_rotation, _recover_homography_pose

_MAX_BATCH_MATCHES = 1_000_000
_MAX_BATCH_PAIRS = 4096

_E_W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _skew_np(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _batch_decompose_essential(e_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3, 3) matrices onto the Essential manifold and decompose into (R0, R1, t_pos)."""
    norms = np.linalg.norm(e_mats.reshape(-1, 9), axis=1)
    safe_norms = np.where(norms > 1e-15, norms, 1.0)
    u_mat, s_vals, vt_mat = np.linalg.svd(e_mats / safe_norms[:, None, None])

    det_u = np.linalg.det(u_mat) < 0.0
    u_mat[det_u, :, 2] *= -1.0
    det_vt = np.linalg.det(vt_mat) < 0.0
    vt_mat[det_vt, 2, :] *= -1.0

    s_avg = 0.5 * (s_vals[:, 0] + s_vals[:, 1])
    valid = (norms > 1e-15) & (s_avg > 1e-15)

    diag_s = np.zeros((e_mats.shape[0], 3, 3), dtype=np.float64)
    diag_s[:, 0, 0] = s_avg
    diag_s[:, 1, 1] = s_avg
    e_proj = np.einsum("nij,njk,nkl->nil", u_mat, diag_s, vt_mat)

    r0 = np.einsum("nij,jk,nkl->nil", u_mat, _E_W, vt_mat)
    r1 = np.einsum("nij,jk,nkl->nil", u_mat, _E_W.T, vt_mat)
    t_pos = u_mat[:, :, 2].copy()
    t_norms = np.linalg.norm(t_pos, axis=1, keepdims=True)
    valid &= t_norms[:, 0] > 1e-12
    t_pos = np.where(t_norms > 1e-12, t_pos / np.maximum(t_norms, 1e-12), 0.0)
    return e_proj, r0, r1, np.column_stack((t_pos, valid.astype(np.float64)))


class ViewGraphVerifier(ComputePass):
    """GPU batch verifier for stored two-view Essential matrices (Sampson + 4-branch cheirality)."""

    KERNELS = {
        "verify_stored_e": ("sfm/view_graph.slang", "vgVerifyStoredEPairs"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary) -> None:
        super().__init__(commands, kernels)
        self._cache: dict[str, tuple[int, spy.NDBuffer]] = {}

    @classmethod
    def create(
        cls,
        device: spy.Device,
        *,
        gpu_lock: contextlib.AbstractContextManager | None = None,
    ) -> ViewGraphVerifier:
        runtime = GpuRuntime(device, gpu_lock=gpu_lock)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device)
        return cls(commands, kernels)

    def _get_buffer(self, name: str, dtype, count: int) -> spy.NDBuffer:
        alloc_count = max(1, int(count))
        entry = self._cache.get(name)
        if entry is not None and entry[0] >= alloc_count:
            return entry[1]
        buf = _make_labeled_ndbuffer(
            self._commands.runtime.device,
            dtype,
            (alloc_count,),
            f"sfm.vg.{name}",
            _DEFAULT_BUFFER_USAGE,
        )
        self._cache[name] = (alloc_count, buf)
        return buf

    def _upload(self, buf: spy.NDBuffer, data: np.ndarray) -> None:
        arr = np.ascontiguousarray(data)
        if arr.size > 0:
            batch = self._commands.batch
            assert batch is not None
            batch.encoder.upload_buffer_data(buf.storage, 0, arr)

    def verify_stored_essential_pairs(
        self,
        cameras: Sequence[SfMCamera],
        images: Sequence[SfMImage],
        pairs: list[SfMPair],
        candidate_indices: Sequence[int],
        undist_xy: list[np.ndarray],
        undist_valid: list[np.ndarray],
        *,
        max_epipolar_error_px: float,
        min_inlier_num: int,
        cancel_event: Event | None = None,
    ) -> set[int]:
        resolved: set[int] = set()
        batch: list[int] = []
        count = 0

        def flush() -> None:
            check_cancelled(cancel_event)
            resolved.update(self._verify_batch(
                cameras, images, pairs, batch, undist_xy, undist_valid,
                max_epipolar_error_px=max_epipolar_error_px, min_inlier_num=min_inlier_num,
                cancel_event=cancel_event,
            ))

        for index in candidate_indices:
            check_cancelled(cancel_event)
            pair = pairs[index]
            size = len(pair.inliers) if pair.inliers.size else len(pair.matches)
            if size > _MAX_BATCH_MATCHES:
                continue  # Let the CPU verifier handle oversized individual pairs.
            if batch and (count + size > _MAX_BATCH_MATCHES or len(batch) >= _MAX_BATCH_PAIRS):
                flush()
                batch.clear()
                count = 0
            batch.append(index)
            count += size
        if batch:
            flush()
        check_cancelled(cancel_event)
        return resolved

    def _verify_batch(
        self,
        cameras: Sequence[SfMCamera],
        images: Sequence[SfMImage],
        pairs: list[SfMPair],
        candidate_indices: list[int],
        undist_xy: list[np.ndarray],
        undist_valid: list[np.ndarray],
        *,
        max_epipolar_error_px: float,
        min_inlier_num: int,
        cancel_event: Event | None = None,
    ) -> set[int]:
        """Verify candidate pairs with stored E (or verified K2^T F K1) on GPU.

        Populates resolved pairs in place and returns the set of resolved pair indices.
        """
        resolved: set[int] = set()
        if not candidate_indices:
            return resolved

        k_mats = [cam.intrinsic_matrix() for cam in cameras]
        distorted_cams = [cam.has_nonzero_distortion for cam in cameras]
        min_focals = [max(cam.min_focal, 1.0) for cam in cameras]

        job_indices: list[int] = []
        job_e_raw: list[np.ndarray] = []
        job_matches: list[np.ndarray] = []
        job_uv12: list[np.ndarray] = []
        job_required: list[int] = []
        job_thresh_sq: list[float] = []

        for p_idx in candidate_indices:
            pair = pairs[p_idx]
            if not pair.valid or pair.config not in (
                int(TwoViewConfig.CALIBRATED),
                int(TwoViewConfig.UNCALIBRATED),
            ):
                continue
            if not pair.has_verified_geometry:
                continue

            c1_idx = images[pair.idx1].camera_idx
            c2_idx = images[pair.idx2].camera_idx
            e_raw = pair.E
            if e_raw is None:
                if (
                    pair.F is not None
                    and pair.F.shape == (3, 3)
                    and not (distorted_cams[c1_idx] or distorted_cams[c2_idx])
                ):
                    e_raw = k_mats[c2_idx].T @ pair.F @ k_mats[c1_idx]
                else:
                    continue
            if e_raw.shape != (3, 3) or not np.all(np.isfinite(e_raw)):
                continue

            raw_corr = pair.inliers if pair.inliers.size else pair.matches
            if raw_corr.shape[0] < max(8, min_inlier_num):
                continue
            ok_kp = undist_valid[pair.idx1][raw_corr[:, 0]] & undist_valid[pair.idx2][raw_corr[:, 1]]
            matches = raw_corr[ok_kp]
            required = max(min_inlier_num, (9 * len(raw_corr) + 9) // 10)
            if matches.shape[0] < required:
                continue

            min_f = min(min_focals[c1_idx], min_focals[c2_idx])
            thresh = max_epipolar_error_px / min_f
            uv12 = np.column_stack(
                (undist_xy[pair.idx1][matches[:, 0]], undist_xy[pair.idx2][matches[:, 1]])
            ).astype(np.float32)

            job_indices.append(p_idx)
            job_e_raw.append(np.asarray(e_raw, dtype=np.float64))
            job_matches.append(matches)
            job_uv12.append(uv12)
            job_required.append(required)
            job_thresh_sq.append(float(thresh * thresh))

        n_jobs = len(job_indices)
        if n_jobs == 0:
            return resolved

        e_stack = np.stack(job_e_raw, axis=0)
        e_proj, r0_all, r1_all, t_valid = _batch_decompose_essential(e_stack)
        valid_mask = t_valid[:, 3] > 0.5
        if not np.any(valid_mask):
            return resolved

        # Keep only manifold-valid decompositions before uploading.
        keep_ids = np.flatnonzero(valid_mask).tolist()
        if len(keep_ids) < n_jobs:
            job_indices = [job_indices[i] for i in keep_ids]
            job_matches = [job_matches[i] for i in keep_ids]
            job_uv12 = [job_uv12[i] for i in keep_ids]
            job_required = [job_required[i] for i in keep_ids]
            job_thresh_sq = [job_thresh_sq[i] for i in keep_ids]
            e_proj = e_proj[keep_ids]
            r0_all = r0_all[keep_ids]
            r1_all = r1_all[keep_ids]
            t_valid = t_valid[keep_ids]
            n_jobs = len(job_indices)

        def pack_mat3_rows(mats: np.ndarray) -> np.ndarray:
            out = np.zeros((n_jobs * 3, 4), dtype=np.float32)
            out[:, :3] = mats.reshape(n_jobs * 3, 3)
            return out

        e_rows_f4 = pack_mat3_rows(e_proj)
        r0_rows_f4 = pack_mat3_rows(r0_all)
        r1_rows_f4 = pack_mat3_rows(r1_all)
        t_thresh_f4 = np.column_stack(
            (t_valid[:, :3].astype(np.float32), np.asarray(job_thresh_sq, dtype=np.float32))
        )

        total_matches = sum(len(m) for m in job_matches)
        if total_matches > np.iinfo(np.uint32).max:
            raise ValueError("view graph match offsets exceed uint32")
        counts = np.array([m.shape[0] for m in job_matches], dtype=np.uint32)
        offsets = np.zeros(n_jobs + 1, dtype=np.uint32)
        np.cumsum(counts, dtype=np.uint32, out=offsets[1:])
        n_matches = int(offsets[-1])
        uv12_cat = np.concatenate(job_uv12, axis=0)

        groups_x = min(n_jobs, GP_LINEAR_DISPATCH_WIDTH)
        groups_y = (n_jobs + GP_LINEAR_DISPATCH_WIDTH - 1) // GP_LINEAR_DISPATCH_WIDTH
        thread_count = [groups_x * 128, groups_y, 1]

        with self._commands.runtime.gpu_lock:
            b_e = self._get_buffer("pair_E", "float4", n_jobs * 3)
            b_r0 = self._get_buffer("pair_R0", "float4", n_jobs * 3)
            b_r1 = self._get_buffer("pair_R1", "float4", n_jobs * 3)
            b_tt = self._get_buffer("pair_tt", "float4", n_jobs)
            b_off = self._get_buffer("pair_off", "uint", n_jobs + 1)
            b_uv = self._get_buffer("match_uv", "float4", n_matches)
            b_mask = self._get_buffer("match_mask", "uint", n_matches)
            b_best = self._get_buffer("pair_best", "uint2", n_jobs)

        with self._commands.recording("vg_verify_stored_e"):
            self._upload(b_e, e_rows_f4)
            self._upload(b_r0, r0_rows_f4)
            self._upload(b_r1, r1_rows_f4)
            self._upload(b_tt, t_thresh_f4)
            self._upload(b_off, offsets)
            self._upload(b_uv, uv12_cat)
            self._dispatch(
                self._k.verify_stored_e,
                "vg_verify_stored_e",
                thread_count=thread_count,
                pair_E_rows=b_e.storage,
                pair_R0_rows=b_r0.storage,
                pair_R1_rows=b_r1.storage,
                pair_t_thresh=b_tt.storage,
                pair_offsets=b_off.storage,
                match_uv12=b_uv.storage,
                match_branch_mask=b_mask.storage,
                pair_best_result=b_best.storage,
                num_pairs=n_jobs,
            )
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)
        check_cancelled(cancel_event)

        with self._commands.runtime.gpu_lock:
            raw_best = np.frombuffer(b_best.to_numpy().tobytes(), dtype=np.uint32)
            raw_mask = np.frombuffer(b_mask.to_numpy().tobytes(), dtype=np.uint32)

        best = raw_best[: n_jobs * 2].reshape(n_jobs, 2)
        masks = raw_mask[:n_matches]

        for j, p_idx in enumerate(job_indices):
            check_cancelled(cancel_event)
            best_b = int(best[j, 0])
            best_cnt = int(best[j, 1])
            if best_cnt < job_required[j]:
                continue
            start, end = int(offsets[j]), int(offsets[j + 1])
            bit = 1 << best_b
            inl_sel = (masks[start:end] & bit) != 0
            surviving = job_matches[j][inl_sel]
            if len(surviving) < job_required[j]:
                continue

            r_mat = r0_all[j] if best_b < 2 else r1_all[j]
            t_vec = t_valid[j, :3] if (best_b & 1) == 0 else -t_valid[j, :3]
            pair = pairs[p_idx]
            if _looks_like_pure_rotation(
                undist_xy[pair.idx1][surviving[:, 0]], undist_xy[pair.idx2][surviving[:, 1]],
                r_mat, float(np.sqrt(job_thresh_sq[j])),
            ):
                matches = job_matches[j]
                hr, _, hi, pure, hm = _recover_homography_pose(
                    undist_xy[pair.idx1][matches[:, 0]], undist_xy[pair.idx2][matches[:, 1]],
                    matches, float(np.sqrt(job_thresh_sq[j])),
                )
                if pure and hi is not None and len(hi) >= int(0.95 * len(surviving)):
                    pair.rel_rotation = hr
                    pair.rel_translation = None
                    pair.is_pure_rotation = True
                    pair.inliers = hi
                    pair.E = None
                    pair.H = hm
                    pair.config = int(TwoViewConfig.PANORAMIC)
                    resolved.add(p_idx)
                    continue
            pair.rel_rotation = np.ascontiguousarray(r_mat, dtype=np.float64)
            pair.rel_translation = np.ascontiguousarray(t_vec, dtype=np.float64)
            pair.is_pure_rotation = False
            pair.inliers = surviving
            pair.has_verified_geometry = True
            pair.E = _skew_np(pair.rel_translation) @ pair.rel_rotation
            pair.config = int(TwoViewConfig.CALIBRATED)
            resolved.add(p_idx)

        return resolved
