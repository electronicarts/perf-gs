# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""End-to-end Slang Global Structure-from-Motion Mapper.

Global SfM pipeline design and staged schedule rationale:
1. Database ingestion & view-graph calibration:
   Validate COLMAP SQLite blobs/provenance and self-calibrate unknown focal lengths via
   pole-free 2x2 projected epipolar Gram proportionality (preserving prior fx/fy aspect ratios).
2. Relative pose verification:
   Undistort keypoints with forward-reprojection verification, recover Essential or
   normal-consistent Planar Homography poses (tagging pure-rotation pairs explicitly), and
   retain components with translation evidence.
3. Two-round GPU Global Rotation Averaging:
   Run MST + L1-ADMM + Geman-McClure IRLS on the GPU with coarse-to-fine geodesic edge
   rejection (10 deg -> 5 deg) in each candidate component.
4. Triangle-prioritized track establishment & landmark-support compaction:
   Build conflict-free multi-view feature tracks excluding pure-rotation pairs and prune
   unsupported views/disconnected visibility islands before every continuous solve.
5. GPU Global Positioning + midpoint triangulation rescue:
   Solve camera centers and 3D landmarks via double-Schur LM on the GPU, repair any poorly
   initialized landmarks via closed-form L2 ray midpoint triangulation, and filter by
   cheiral ray angle.
6. Multi-round GPU Bundle Adjustment:
   Settle extrinsics + structure with fixed intrinsics in round 0, jointly refine shared
   intrinsics in subsequent rounds under a staged reprojection filter in pixels (coarse ->
   target threshold), then recover rejected observations and removed tracks against the
   refined model and run a short fixed-intrinsics refit. Finally filter by triangulation
   baseline conditioning and export referentially validated COLMAP sparse files.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import slangpy as spy

from trainer.backend.compute.device import Backend, create_device
from trainer.backend.compute.gpu import CommandBatch, CommandRecorder, GpuRuntime, SubmitHandle
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.sfm.bundle_adjustment import (
    BundleAdjuster,
    BundleAdjustmentConfig,
    rotmat_to_quat_wxyz,
)
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.colmap_io import (
    ColmapSparseModel,
    SfMCamera,
    SfMImage,
    SfMPair,
    build_colmap_sparse_model,
    read_colmap_database,
    write_colmap_sparse,
)
from trainer.backend.sfm.global_positioning import GlobalPositioner, GlobalPositioningConfig
from trainer.backend.sfm.rotation_averaging import RotationAverager, RotationAveragingConfig
from trainer.backend.sfm.tracks import (
    TrackSet,
    compact_supported_views_and_tracks,
    complete_tracks,
    establish_tracks,
    filter_tracks_by_angle,
    filter_tracks_by_reprojection_normalized,
    filter_tracks_triangulation_angle,
    gather_per_image_features,
    prune_weakly_connected_images,
    rescue_tracks_after_global_positioning,
)
from trainer.backend.sfm.tracks_gpu import TrackEvaluator
from trainer.backend.sfm.view_graph import (
    _view_graph_components,
    calibrate_view_graph,
    estimate_relative_poses,
    filter_rotations,
    undistort_keypoints_with_validity,
    update_image_pairs_config,
)
from trainer.backend.sfm.view_graph_gpu import ViewGraphVerifier

ProgressFn = Callable[[str], None]


@dataclass
class _BatchTiming:
    count: int = 0
    record_s: float = 0.0
    submit_s: float = 0.0
    wait_s: float = 0.0
    max_wait_s: float = 0.0


class _SfMGpuRuntime(GpuRuntime):
    """Measure host costs for the mapper's sequential record, submit and wait calls."""

    def __init__(
        self, device: spy.Device, gpu_lock: contextlib.AbstractContextManager | None,
        progress: ProgressFn,
    ) -> None:
        super().__init__(device, gpu_lock)
        self._timings: dict[str, _BatchTiming] = {}
        self._label = ""
        self._record_started = 0.0
        self._progress = progress
        self._next_report = perf_counter() + 10.0

    def command_batch(self, label: str) -> CommandBatch:
        self._label = label
        self._record_started = perf_counter()
        return super().command_batch(label)

    def submit(
        self, batch: CommandBatch, after_submit: Callable[[], None] | None = None,
    ) -> SubmitHandle:
        started = perf_counter()
        timing = self._timings.setdefault(self._label, _BatchTiming())
        timing.record_s += started - self._record_started
        handle = super().submit(batch, after_submit)
        timing.count += 1
        timing.submit_s += perf_counter() - started
        return handle

    def wait_for_submit(self, handle: SubmitHandle | int) -> None:
        started = perf_counter()
        super().wait_for_submit(handle)
        elapsed = perf_counter() - started
        timing = self._timings[self._label]
        timing.wait_s += elapsed
        timing.max_wait_s = max(timing.max_wait_s, elapsed)
        now = perf_counter()
        if now >= self._next_report:
            self._next_report = now + 10.0
            self._progress(f"[sfm] GPU batches so far {self._format_batches()}")

    def _format_batches(self) -> str:
        batches = sorted(
            self._timings.items(),
            key=lambda item: item[1].record_s + item[1].submit_s + item[1].wait_s,
            reverse=True,
        )
        return ", ".join(
            f"{label} x{t.count} record={t.record_s:.3f}s "
            f"submit={t.submit_s:.3f}s wait={t.wait_s:.3f}s max_wait={t.max_wait_s:.3f}s"
            for label, t in batches[:3]
        ) or "none"

    def summarize_batches(self) -> str:
        summary = self._format_batches()
        self._timings.clear()
        self._next_report = perf_counter() + 10.0
        return summary


@dataclass(frozen=True)
class SlangSfMConfig:
    """Configuration for the complete Slang Global SfM reconstruction pipeline."""

    # View-graph & relative pose options
    calibrate_view_graph: bool = True
    calib_loss_scale: float = 0.02
    calib_max_error: float = 0.15
    max_epipolar_error_px: float = 4.0
    min_num_inliers: int = 30
    min_inlier_ratio: float = 0.25
    max_rotation_error_deg_round1: float = 10.0
    max_rotation_error_deg_round2: float = 5.0

    # Track establishment & filtering options
    track_inconsistency_px: float = 10.0
    min_num_view_per_track: int = 3
    max_num_view_per_track: int = 256
    max_gp_angle_error_deg: float = 2.0
    ba_rounds: int = 3
    optimize_intrinsics: bool = True
    # Reprojection thresholds in pixels. The staged schedule decays geometrically from the
    # coarse value (intrinsics and distortion still unrefined) to the final value.
    coarse_reproj_error_px: float = 32.0
    max_reproj_error_px: float = 4.0
    # Re-evaluate every pooled observation against the refined model, recover rejected
    # observations and removed tracks, then run a short BA with fixed intrinsics.
    final_refit: bool = True
    refit_max_iterations: int = 30
    allow_two_view_tracks: bool = False
    min_triangulation_angle_deg: float = 1.5
    prune_weak_images: bool = True
    min_image_observations: int = 15
    min_active_view_observations: int = 3
    seed: int = 42

    # GPU sub-solver configs
    rotation_averaging: RotationAveragingConfig = field(default_factory=RotationAveragingConfig)
    global_positioning: GlobalPositioningConfig = field(default_factory=GlobalPositioningConfig)
    bundle_adjustment: BundleAdjustmentConfig = field(
        default_factory=lambda: BundleAdjustmentConfig(huber_delta=1.0, max_iterations=100)
    )

    def __post_init__(self) -> None:
        if self.min_num_inliers < 8:
            raise ValueError("min_num_inliers must be >= 8")
        if self.min_num_view_per_track < 2:
            raise ValueError("min_num_view_per_track must be >= 2")
        if self.max_num_view_per_track < self.min_num_view_per_track:
            raise ValueError("max_num_view_per_track must be >= min_num_view_per_track")
        if self.ba_rounds < 1:
            raise ValueError("ba_rounds must be >= 1")
        if self.max_reproj_error_px <= 0.0 or not np.isfinite(self.max_reproj_error_px):
            raise ValueError("max_reproj_error_px must be finite and > 0")
        if not np.isfinite(self.coarse_reproj_error_px) or (
            self.coarse_reproj_error_px < self.max_reproj_error_px
        ):
            raise ValueError("coarse_reproj_error_px must be finite and >= max_reproj_error_px")
        if self.refit_max_iterations < 1:
            raise ValueError("refit_max_iterations must be >= 1")


@dataclass
class SlangSfMResult:
    """In-memory and on-disk output of SlangGlobalMapper."""

    cameras: list[SfMCamera]
    images: list[SfMImage]
    keypoints: list[np.ndarray]
    registered_mask: np.ndarray
    cam_rotations: np.ndarray
    cam_quats: np.ndarray
    cam_translations: np.ndarray
    cam_centers: np.ndarray
    pt_positions: np.ndarray
    tracks: TrackSet
    output_dir: Path | None = None
    sparse_model: ColmapSparseModel | None = None


class SlangGlobalMapper:
    """Complete Global SfM Mapper executing Rotation Averaging, Global Positioning, and BA on SlangPy."""

    def __init__(
        self,
        device: spy.Device | None = None,
        *,
        backend: Backend = "vulkan",
        gpu_lock: contextlib.AbstractContextManager | None = None,
        config: SlangSfMConfig | None = None,
    ) -> None:
        self._external_device = device
        self._backend: Backend = backend
        self._gpu_lock = gpu_lock
        self.config = config if config is not None else SlangSfMConfig()

    def reconstruct(
        self,
        database_path: str | Path,
        output_dir: str | Path | None = None,
        *,
        image_dir: str | Path | None = None,
        export_txt: bool = False,
        progress: ProgressFn = lambda _m: None,
        cancel_event: threading.Event | None = None,
    ) -> SlangSfMResult:
        """Run Global SfM from a COLMAP SQLite database.db and optionally write sparse model files."""
        cfg = self.config
        if cfg.bundle_adjustment.use_depths:
            raise ValueError(
                "SlangSfMConfig.bundle_adjustment.use_depths=True requires external depth priors, "
                "which image-only COLMAP database reconstruction does not supply"
            )

        num_ba_rounds = max(1, cfg.ba_rounds)
        num_ba_stages = num_ba_rounds + (1 if cfg.final_refit else 0)
        total_steps = 8 + num_ba_stages

        def step_log(step_idx: int, msg: str) -> None:
            progress(f"[sfm] [{step_idx}/{total_steps}] {msg}")

        check_cancelled(cancel_event)
        step_log(1, f"reading COLMAP database {database_path}")
        start = perf_counter()
        db = read_colmap_database(
            database_path, min_num_inliers=cfg.min_num_inliers, cancel_event=cancel_event,
        )
        num_images = len(db.images)
        progress(f"[sfm] read {num_images} images and {len(db.pairs)} candidate pairs "
                 f"in {perf_counter() - start:.2f} s")
        if not db.pairs:
            raise RuntimeError("COLMAP database contains no valid matched image pairs")

        check_cancelled(cancel_event)
        step_log(2, "calibrating view graph focal lengths")
        update_image_pairs_config(db.cameras, db.images, db.pairs)
        if cfg.calibrate_view_graph:
            start = perf_counter()
            calib_stats = calibrate_view_graph(
                db.cameras,
                db.images,
                db.keypoints,
                db.pairs,
                thres_loss_function=cfg.calib_loss_scale,
                thres_two_view_error=cfg.calib_max_error,
                cancel_event=cancel_event,
            )
            progress(
                f"[sfm] calibrated_cameras={calib_stats['calibrated_cameras']} "
                f"pairs_to_reverify={calib_stats['pairs_to_reverify']} "
                f"in {perf_counter() - start:.2f} s"
            )

        check_cancelled(cancel_event)
        dev_start = perf_counter()
        owned_device = self._external_device is None
        device = (
            create_device(backend=self._backend)
            if owned_device
            else self._external_device
        )
        assert device is not None

        try:
            dev_setup_s = perf_counter() - dev_start
            runtime = _SfMGpuRuntime(device, self._gpu_lock, progress)
            commands = CommandRecorder(runtime)
            kernels = KernelLibrary(device)
            vg_verifier = ViewGraphVerifier(commands, kernels)
            rot_averager = RotationAverager(commands, kernels, config=cfg.rotation_averaging)
            global_positioner = GlobalPositioner(commands, kernels, config=cfg.global_positioning)
            track_eval = TrackEvaluator(commands, kernels)

            step_log(3, "undistorting keypoints and estimating two-view relative poses")
            start = perf_counter()
            undist_pair = estimate_relative_poses(
                db.cameras,
                db.images,
                db.keypoints,
                db.pairs,
                max_epipolar_error_px=cfg.max_epipolar_error_px,
                min_inlier_num=cfg.min_num_inliers,
                min_inlier_ratio=cfg.min_inlier_ratio,
                return_undistorted_xy=True,
                cancel_event=cancel_event,
                progress=progress,
                gpu_verifier=vg_verifier,
            )
            progress(f"[sfm] verified {sum(pair.valid for pair in db.pairs)}/{len(db.pairs)} pose pairs "
                     f"in {perf_counter() - start:.2f} s")
            assert isinstance(undist_pair, tuple)
            undist_xy, undist_rays = undist_pair
            baseline_mask = _baseline_views(num_images, db.pairs)
            if not np.any(baseline_mask):
                raise RuntimeError("no translation-supported views survived relative pose verification")

            check_cancelled(cancel_event)
            step_log(4, "running GPU global rotation averaging (2 rounds)")
            progress(f"[sfm] compute adapter: {device.info.adapter_name} "
                     f"(device setup={dev_setup_s:.3f}s)")
            global_rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], num_images, axis=0)
            g2l = np.empty(num_images, dtype=np.int64)
            rot_thresholds = (
                cfg.max_rotation_error_deg_round1,
                cfg.max_rotation_error_deg_round2,
            )
            removed = 0
            averaged_mask = np.zeros(num_images, dtype=bool)
            for r_idx, max_deg in enumerate(rot_thresholds):
                check_cancelled(cancel_event)
                start = perf_counter()
                actual_pcg = queued_pcg = solved_components = 0
                # Estimate rotations independently and keep every candidate island
                # until the landmark graph can determine reconstruction support.
                # With the same edges, a second solve would start from the same MST.
                if r_idx == 0 or removed > 0:
                    averaged_mask.fill(False)
                    for view_ids, component_pairs in _view_graph_components(num_images, db.pairs):
                        if not np.any(baseline_mask[view_ids]):
                            continue
                        check_cancelled(cancel_event)
                        g2l[view_ids] = np.arange(view_ids.size, dtype=np.int64)
                        ra_res = rot_averager.solve(
                            num_views=int(view_ids.size),
                            pair_i1=np.array([g2l[p.idx1] for p in component_pairs], dtype=np.int32),
                            pair_i2=np.array([g2l[p.idx2] for p in component_pairs], dtype=np.int32),
                            rel_rotations=np.stack([p.rel_rotation for p in component_pairs]),
                            pair_weights=np.array([p.inliers.shape[0] for p in component_pairs]),
                            # Round 2 only removes edges, so start from the round 1 solution.
                            init_rotations=global_rots[view_ids] if r_idx > 0 else None,
                            cancel_event=cancel_event,
                        )
                        solved_components += 1
                        actual_pcg += ra_res.pcg_iterations
                        queued_pcg += ra_res.pcg_dispatched_iterations
                        if not np.all(np.isfinite(ra_res.cam_rotations)):
                            for pair in component_pairs:
                                pair.valid = False
                            progress(f"[sfm] rotation averaging round {r_idx + 1} produced non-finite orientations")
                            continue
                        if not ra_res.converged:
                            progress(f"[sfm] rotation averaging round {r_idx + 1}: {ra_res.termination_reason}")
                        global_rots[view_ids] = ra_res.cam_rotations
                        averaged_mask[view_ids] = True

                removed = filter_rotations(db.pairs, global_rots, averaged_mask, max_angle_deg=max_deg)
                baseline_mask = _baseline_views(num_images, db.pairs)
                progress(
                    f"[sfm] rotation averaging round {r_idx + 1} time={perf_counter() - start:.3f}s "
                    f"components_solved={solved_components} rejected_edges={removed} "
                    f"pcg_steps={actual_pcg}/{queued_pcg}; batches {runtime.summarize_batches()}"
                )
                if not np.any(baseline_mask):
                    raise RuntimeError("no translation-supported views remain after rotation filtering")

            reg_mask = baseline_mask

            check_cancelled(cancel_event)
            step_log(5, "establishing feature tracks")
            start = perf_counter()
            tracks = establish_tracks(
                db.keypoints,
                db.pairs,
                reg_mask,
                thres_inconsistency_px=cfg.track_inconsistency_px,
                min_num_view_per_track=cfg.min_num_view_per_track,
                max_num_view_per_track=cfg.max_num_view_per_track,
            )
            min_view_obs = min(cfg.min_active_view_observations, max(2, tracks.num_tracks))
            reg_mask, tracks, _ = compact_supported_views_and_tracks(
                num_images,
                reg_mask,
                tracks,
                min_view_observations=min_view_obs,
                min_num_view_per_track=cfg.min_num_view_per_track,
            )
            if tracks.num_tracks < 1 or int(np.sum(reg_mask)) < 2:
                raise RuntimeError("track establishment produced insufficient supported views or 3D tracks")
            track_pool = tracks
            progress(f"[sfm] track establishment time={perf_counter() - start:.3f}s "
                     f"tracks={tracks.num_tracks} observations={tracks.image_indices.size}")

            check_cancelled(cancel_event)
            step_log(
                6,
                f"running GPU global positioning ({int(np.sum(reg_mask))} views, {tracks.num_tracks} tracks)",
            )
            prep_start = perf_counter()
            reg_ids = np.flatnonzero(reg_mask)
            n_reg = int(reg_ids.shape[0])
            g2l = np.full(num_images, -1, dtype=np.int64)
            g2l[reg_ids] = np.arange(n_reg, dtype=np.int64)

            obs_local_cam = g2l[tracks.image_indices].astype(np.int32)
            obs_pt_idx = tracks.track_ids_per_observation()
            obs_cam_rays = gather_per_image_features(
                undist_rays, tracks.image_indices, tracks.feature_indices, cols=3
            )
            rng = np.random.default_rng(cfg.seed)
            init_centers = rng.uniform(-1.0, 1.0, size=(n_reg, 3))
            init_pts = rng.uniform(-1.0, 1.0, size=(tracks.num_tracks, 3))

            solve_start = perf_counter()
            gp_res = global_positioner.solve(
                cam_rotations=global_rots[reg_ids],
                cam_indices=obs_local_cam,
                pt_indices=obs_pt_idx,
                cam_rays=obs_cam_rays,
                init_cam_centers=init_centers,
                init_pt_positions=init_pts,
                cancel_event=cancel_event,
            )
            progress(
                f"[sfm] global positioning prep={solve_start - prep_start:.3f}s "
                f"solve={perf_counter() - solve_start:.3f}s observations={obs_pt_idx.size} "
                f"lm_accepted={gp_res.accepted_steps}/{gp_res.iterations} "
                f"pcg_steps={gp_res.pcg_iterations}/{gp_res.pcg_dispatched_iterations}; "
                f"batches {runtime.summarize_batches()}"
            )
            if (
                gp_res.termination_reason == "nonfinite"
                or not np.isfinite(gp_res.final_cost)
                or (not gp_res.converged and gp_res.accepted_steps == 0)
                or not np.all(np.isfinite(gp_res.cam_centers))
                or not np.all(np.isfinite(gp_res.pt_positions))
                or gp_res.num_cheiral_obs == 0
            ):
                raise RuntimeError(
                    f"GPU global positioning failed ({gp_res.termination_reason}, "
                    f"cheiral_obs={gp_res.num_cheiral_obs})"
                )

            if not gp_res.converged:
                progress(f"[sfm] global positioning: {gp_res.termination_reason}, "
                         f"{gp_res.accepted_steps} accepted steps")

            filter_start = perf_counter()
            all_centers = np.zeros((num_images, 3), dtype=np.float64)
            all_centers[reg_ids] = gp_res.cam_centers
            pt_positions = gp_res.pt_positions.copy()

            # Selectively rescue poorly initialized GP points via Cauchy-weighted midpoint
            # only when it strictly improves cheiral angular-inlier support before filtering.
            pt_positions = rescue_tracks_after_global_positioning(
                tracks,
                global_rots,
                all_centers,
                undist_rays,
                pt_positions,
                max_angle_error_deg=cfg.max_gp_angle_error_deg,
            )

            tracks, pt_positions, _ = filter_tracks_by_angle(
                tracks,
                global_rots,
                all_centers,
                undist_rays,
                pt_positions,
                max_angle_error_deg=cfg.max_gp_angle_error_deg,
                min_num_view_per_track=cfg.min_num_view_per_track,
            )
            reg_mask, tracks, pt_positions_opt = compact_supported_views_and_tracks(
                num_images,
                reg_mask,
                tracks,
                pt_positions,
                min_view_observations=min(cfg.min_active_view_observations, max(2, tracks.num_tracks)),
                min_num_view_per_track=cfg.min_num_view_per_track,
            )
            assert pt_positions_opt is not None
            pt_positions = pt_positions_opt
            if tracks.num_tracks < 1 or int(np.sum(reg_mask)) < 2:
                raise RuntimeError("no supported views or tracks survived post-positioning angular filtering")
            progress(f"[sfm] post-positioning rescue and filtering={perf_counter() - filter_start:.3f}s")

            all_trans = -np.einsum("nij,nj->ni", global_rots, all_centers)

            # Staged coarse-to-fine reprojection schedule (pixels) across BA rounds. The optional
            # refit stage reuses the final threshold.
            if num_ba_rounds == 1:
                reproj_schedule = [cfg.max_reproj_error_px]
            else:
                reproj_schedule = np.geomspace(
                    cfg.coarse_reproj_error_px, cfg.max_reproj_error_px, num_ba_rounds
                ).tolist()
            if cfg.final_refit:
                reproj_schedule.append(cfg.max_reproj_error_px)

            min_final_views = 2 if cfg.allow_two_view_tracks else cfg.min_num_view_per_track
            image_cam_indices = np.array([im.camera_idx for im in db.images], dtype=np.int64)
            for b_round in range(num_ba_stages):
                check_cancelled(cancel_event)
                is_refit = b_round >= num_ba_rounds
                if is_refit:
                    completion_start = perf_counter()
                    pool_px = gather_per_image_features(
                        db.keypoints, track_pool.image_indices,
                        track_pool.feature_indices, cols=2,
                    )
                    pool_xy, pool_valid = _normalize_observations(
                        db.cameras, db.images, track_pool.image_indices, pool_px,
                    )
                    tracks, pt_positions = complete_tracks(
                        track_pool, tracks, pt_positions, global_rots, all_trans, all_centers,
                        reg_mask, pool_xy, _image_focals(db.cameras, db.images),
                        max_error_px=cfg.max_reproj_error_px,
                        min_num_view_per_track=min_final_views,
                        pool_valid_mask=pool_valid,
                        pool_px=pool_px,
                        cameras=db.cameras,
                        image_camera_indices=image_cam_indices,
                        gpu_eval=track_eval,
                        cancel_event=cancel_event,
                    )
                    reg_mask, tracks, pt_positions_opt = compact_supported_views_and_tracks(
                        num_images, reg_mask, tracks, pt_positions,
                        min_view_observations=min(
                            cfg.min_active_view_observations, max(2, tracks.num_tracks)
                        ),
                        min_num_view_per_track=min_final_views,
                    )
                    assert pt_positions_opt is not None
                    pt_positions = pt_positions_opt
                    if tracks.num_tracks < 1 or int(np.sum(reg_mask)) < 2:
                        raise RuntimeError("no supported views or tracks survived track completion")
                    progress(
                        f"[sfm] track completion time={perf_counter() - completion_start:.3f}s "
                        f"tracks={tracks.num_tracks} observations={tracks.num_observations}"
                    )
                step_log(
                    7 + b_round,
                    f"running GPU bundle adjustment {'refit' if is_refit else 'round'} "
                    f"{b_round + 1} of {num_ba_stages} "
                    f"({tracks.num_tracks} tracks, {tracks.num_observations} observations)",
                )
                prep_start = perf_counter()
                opt_intr = bool(
                    cfg.optimize_intrinsics and not is_refit and (b_round > 0 or num_ba_rounds == 1)
                )
                is_coarse_round = num_ba_rounds >= 3 and not is_refit and b_round < num_ba_rounds - 1
                ba_cfg = replace(
                    cfg.bundle_adjustment,
                    optimize_intrinsics=opt_intr,
                    max_iterations=(
                        min(cfg.bundle_adjustment.max_iterations, cfg.refit_max_iterations)
                        if is_refit else cfg.bundle_adjustment.max_iterations
                    ),
                    pcg_tolerance=(
                        max(cfg.bundle_adjustment.pcg_tolerance, 5e-4)
                        if is_coarse_round else cfg.bundle_adjustment.pcg_tolerance
                    ),
                    function_tolerance=(
                        max(cfg.bundle_adjustment.function_tolerance, 1e-3)
                        if is_coarse_round else cfg.bundle_adjustment.function_tolerance
                    ),
                    pcg_max_iterations=(
                        min(cfg.bundle_adjustment.pcg_max_iterations, 64)
                        if is_coarse_round else cfg.bundle_adjustment.pcg_max_iterations
                    ),
                )
                ba_solver = BundleAdjuster(commands, kernels, config=ba_cfg)

                reg_ids = np.flatnonzero(reg_mask)
                n_reg = int(reg_ids.shape[0])
                g2l = np.full(num_images, -1, dtype=np.int64)
                g2l[reg_ids] = np.arange(n_reg, dtype=np.int64)

                obs_local_view = g2l[tracks.image_indices].astype(np.int32)
                obs_pt_idx = tracks.track_ids_per_observation()
                obs_p2d = gather_per_image_features(
                    db.keypoints, tracks.image_indices, tracks.feature_indices, cols=2
                )

                used_cam_ids = sorted({db.images[int(i)].camera_idx for i in reg_ids})
                cam_g2l = {c_id: loc for loc, c_id in enumerate(used_cam_ids)}
                view_cam_indices = np.array(
                    [cam_g2l[db.images[int(i)].camera_idx] for i in reg_ids],
                    dtype=np.int32,
                )
                cam_models = [db.cameras[c_id].model_id for c_id in used_cam_ids]
                cam_params = [db.cameras[c_id].params.copy() for c_id in used_cam_ids]
                cam_image_sizes = [
                    (float(db.cameras[c_id].width), float(db.cameras[c_id].height))
                    for c_id in used_cam_ids
                ]

                solve_start = perf_counter()
                ba_res = ba_solver.solve(
                    view_indices=obs_local_view,
                    pt_indices=obs_pt_idx,
                    points_2d=obs_p2d,
                    init_cam_rotations=global_rots[reg_ids],
                    init_cam_translations=all_trans[reg_ids],
                    init_pt_positions=pt_positions,
                    camera_models=cam_models,
                    camera_params=cam_params,
                    camera_indices=view_cam_indices,
                    camera_image_sizes=cam_image_sizes,
                    cancel_event=cancel_event,
                )
                progress(
                    f"[sfm] BA round {b_round + 1} prep={solve_start - prep_start:.3f}s "
                    f"solve={perf_counter() - solve_start:.3f}s views={n_reg} tracks={tracks.num_tracks} "
                    f"observations={obs_pt_idx.size} optimize_intrinsics={opt_intr} "
                    f"lm_accepted={ba_res.accepted_steps}/{ba_res.iterations} "
                    f"pcg_steps={ba_res.pcg_iterations}/{ba_res.pcg_dispatched_iterations} "
                    f"cost={ba_res.initial_cost:.6g}->{ba_res.final_cost:.6g}; "
                    f"batches {runtime.summarize_batches()}"
                )
                if (
                    ba_res.termination_reason == "nonfinite"
                    or not np.isfinite(ba_res.final_cost)
                    or (
                        not ba_res.converged
                        and ba_res.accepted_steps == 0
                        and (b_round == 0 or ba_res.termination_reason == "pcg_breakdown")
                    )
                    or not np.all(np.isfinite(ba_res.cam_rotations))
                    or not np.all(np.isfinite(ba_res.cam_translations))
                    or not np.all(np.isfinite(ba_res.pt_positions))
                    or ba_res.num_cheiral_obs == 0
                ):
                    raise RuntimeError(
                        f"GPU bundle adjustment failed in round {b_round + 1} "
                        f"({ba_res.termination_reason}, cheiral_obs={ba_res.num_cheiral_obs})"
                    )

                if not ba_res.converged:
                    progress(f"[sfm] bundle adjustment round {b_round + 1}: "
                             f"{ba_res.termination_reason}, {ba_res.accepted_steps} accepted steps")
                filter_start = perf_counter()
                global_rots[reg_ids] = ba_res.cam_rotations
                all_trans[reg_ids] = ba_res.cam_translations
                all_centers[reg_ids] = ba_res.cam_centers
                pt_positions = ba_res.pt_positions

                if opt_intr:
                    out_p_list = (
                        ba_res.camera_params
                        if isinstance(ba_res.camera_params, list)
                        else [np.asarray(ba_res.camera_params[i]) for i in range(len(used_cam_ids))]
                    )
                    for loc_c, c_id in enumerate(used_cam_ids):
                        db.cameras[c_id].params = np.asarray(out_p_list[loc_c], dtype=np.float64).copy()

                min_views_stage = (
                    min_final_views if b_round == num_ba_stages - 1 else cfg.min_num_view_per_track
                )
                tracks, pt_positions, _ = filter_tracks_by_reprojection_normalized(
                    tracks,
                    global_rots,
                    all_trans,
                    pt_positions,
                    undist_xy,
                    max_reprojection_error=float(reproj_schedule[b_round]),
                    min_num_view_per_track=min_views_stage,
                    cameras=db.cameras,
                    image_camera_indices=image_cam_indices,
                    target_px=obs_p2d,
                    gpu_eval=track_eval,
                    cancel_event=cancel_event,
                )
                reg_mask, tracks, pt_positions_opt = compact_supported_views_and_tracks(
                    num_images,
                    reg_mask,
                    tracks,
                    pt_positions,
                    min_view_observations=min(
                        cfg.min_active_view_observations, max(2, tracks.num_tracks)
                    ),
                    min_num_view_per_track=min_views_stage,
                )
                assert pt_positions_opt is not None
                pt_positions = pt_positions_opt
                if tracks.num_tracks < 1 or int(np.sum(reg_mask)) < 2:
                    raise RuntimeError("no supported views or tracks survived post-BA reprojection filtering")
                progress(f"[sfm] BA round {b_round + 1} postprocessing={perf_counter() - filter_start:.3f}s "
                         f"remaining_observations={tracks.image_indices.size}")
        finally:
            if owned_device:
                device.close()

        check_cancelled(cancel_event)
        step_log(7 + num_ba_stages, "filtering tracks by triangulation angle")
        tracks, pt_positions, _ = filter_tracks_triangulation_angle(
            tracks,
            all_centers,
            pt_positions,
            min_triangulation_angle_deg=cfg.min_triangulation_angle_deg,
        )
        min_obs_final = (
            cfg.min_image_observations
            if cfg.prune_weak_images
            else min(cfg.min_active_view_observations, max(2, tracks.num_tracks))
        )
        if cfg.prune_weak_images:
            reg_mask, tracks, pt_positions = prune_weakly_connected_images(
                num_images,
                reg_mask,
                tracks,
                pt_positions,
                min_num_observations=cfg.min_image_observations,
                min_num_view_per_track=min_final_views,
            )
        reg_mask, tracks, pt_positions_opt = compact_supported_views_and_tracks(
            num_images,
            reg_mask,
            tracks,
            pt_positions,
            min_view_observations=min(min_obs_final, max(2, tracks.num_tracks)),
            min_num_view_per_track=min_final_views,
        )
        assert pt_positions_opt is not None
        pt_positions = pt_positions_opt
        if tracks.num_tracks < 1 or int(np.sum(reg_mask)) < 2:
            raise RuntimeError("insufficient tracks or views after triangulation filtering")

        all_quats = rotmat_to_quat_wxyz(global_rots)
        written_dir: Path | None = None
        sparse_model: ColmapSparseModel | None = None
        if output_dir is not None:
            out_base = Path(output_dir)
            sparse_zero = out_base / "0" if out_base.name != "0" else out_base
            written_dir = write_colmap_sparse(
                sparse_zero,
                cameras=db.cameras,
                images=db.images,
                keypoints=db.keypoints,
                registered_mask=reg_mask,
                cam_quats=all_quats,
                cam_translations=all_trans,
                pt_positions=pt_positions,
                track_offsets=tracks.offsets,
                track_img_idxs=tracks.image_indices,
                track_feat_idxs=tracks.feature_indices,
                image_dir=image_dir,
                export_txt=export_txt,
            )
            step_log(total_steps, f"wrote COLMAP sparse reconstruction to {sparse_zero}")
        else:
            sparse_model = build_colmap_sparse_model(
                cameras=db.cameras,
                images=db.images,
                keypoints=db.keypoints,
                registered_mask=reg_mask,
                cam_quats=all_quats,
                cam_translations=all_trans,
                pt_positions=pt_positions,
                track_offsets=tracks.offsets,
                track_img_idxs=tracks.image_indices,
                track_feat_idxs=tracks.feature_indices,
                image_dir=image_dir,
                sample_colors=False,
            )
            step_log(total_steps, "reconstruction complete (in-memory)")

        return SlangSfMResult(
            cameras=db.cameras,
            images=db.images,
            keypoints=db.keypoints,
            registered_mask=reg_mask,
            cam_rotations=global_rots,
            cam_quats=all_quats,
            cam_translations=all_trans,
            cam_centers=all_centers,
            pt_positions=pt_positions,
            tracks=tracks,
            output_dir=written_dir,
            sparse_model=sparse_model,
        )


def _image_focals(cameras: list[SfMCamera], images: list[SfMImage]) -> np.ndarray:
    """Per-image focal length in pixels, used to express reprojection errors in pixels."""
    camera_focals = np.array([cam.focal_length for cam in cameras], dtype=np.float64)
    return camera_focals[np.array([im.camera_idx for im in images], dtype=np.int64)]


def _normalize_observations(
    cameras: list[SfMCamera],
    images: list[SfMImage],
    obs_images: np.ndarray,
    obs_xy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Undistort observed keypoints with each camera's current model, returning ``(norm_xy, valid_mask)``."""
    n_obs = obs_xy.shape[0]
    out = np.empty((n_obs, 2), dtype=np.float64)
    valid = np.zeros(n_obs, dtype=bool)
    if n_obs == 0:
        return out, valid
    obs_cameras = np.array([im.camera_idx for im in images], dtype=np.int64)[obs_images]
    order = np.argsort(obs_cameras, kind="stable")
    sorted_cams = obs_cameras[order]
    unique_cams, starts = np.unique(sorted_cams, return_index=True)
    ends = np.append(starts[1:], n_obs)
    for cam_idx, start, end in zip(unique_cams.tolist(), starts.tolist(), ends.tolist()):
        rows = order[start:end]
        cam = cameras[cam_idx]
        out[rows], _, valid[rows] = undistort_keypoints_with_validity(
            cam.model_id, cam.params, obs_xy[rows]
        )
    return out, valid


def _baseline_views(num_images: int, pairs: list[SfMPair]) -> np.ndarray:
    mask = np.zeros(num_images, dtype=bool)
    for pair in pairs:
        if (
            pair.valid and pair.rel_rotation is not None
            and pair.rel_translation is not None and not pair.is_pure_rotation
        ):
            mask[pair.idx1] = mask[pair.idx2] = True
    return mask
