# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Triangle-supported conflict-aware track establishment and vectorized outlier/geometry filters.

Track establishment design:
- Given pairwise verified feature correspondences on triangulable edges (non-zero baseline),
  each active feature keypoint forms a vertex in the correspondence graph.
- Connected components are labeled first. A component with at most one keypoint per image
  cannot hold a conflict and is emitted directly as a track.
- The remaining components are resolved edge by edge, prioritized by closed 3-view
  feature-triangle count |N(u) cap N(v)| first and pair inlier count second, with a
  conflict-checked Union-Find that maintains each component's per-image representative.
- When merging two components that share an image within ``thres_inconsistency_px``, the
  higher-degree feature representative is kept; when a shared image disagrees by more than
  ``thres_inconsistency_px``:
    * If either side is an established track (triangle verified with enough views), only the
      offending edge is rejected and both components stay intact.
    * Otherwise the conflict is ambiguous and both components are tainted. Tainted
      components never merge again, so a chimeric track cannot absorb a clean one.
- Tracks longer than the view limit keep their best supported views.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING, Sequence

import numpy as np
from scipy.sparse import csr_matrix

from trainer.backend.sfm.bundle_adjustment import colmap_project_points
from trainer.backend.sfm.colmap_io import SfMCamera, SfMPair
from trainer.backend.sfm.graph import bipartite_components, undirected_components

if TYPE_CHECKING:
    from trainer.backend.sfm.tracks_gpu import TrackEvaluator


@dataclass(frozen=True)
class TrackSet:
    """Flat CSR representation of 3D feature tracks: at most one observation per image per track."""

    offsets: np.ndarray          # (num_tracks + 1,) int64
    image_indices: np.ndarray    # (num_obs,) int32
    feature_indices: np.ndarray  # (num_obs,) int32

    @property
    def num_tracks(self) -> int:
        return int(self.offsets.shape[0] - 1)

    @property
    def num_observations(self) -> int:
        return int(self.image_indices.shape[0])

    def track_ids_per_observation(self) -> np.ndarray:
        if self.num_tracks == 0:
            return np.zeros(0, dtype=np.int32)
        return np.repeat(
            np.arange(self.num_tracks, dtype=np.int32),
            np.diff(self.offsets),
        )


def _empty_track_set() -> TrackSet:
    return TrackSet(
        offsets=np.zeros(1, dtype=np.int64),
        image_indices=np.zeros(0, dtype=np.int32),
        feature_indices=np.zeros(0, dtype=np.int32),
    )


def gather_per_image_features(
    per_image_arrays: list[np.ndarray],
    image_indices: np.ndarray,
    feature_indices: np.ndarray,
    *,
    cols: int,
) -> np.ndarray:
    """Vectorized gather of ``per_image_arrays[img[k]][feat[k]]`` without Python per-obs loops."""
    n_obs = int(image_indices.shape[0])
    out = np.zeros((n_obs, cols), dtype=np.float64)
    if n_obs == 0:
        return out

    # Group by image so that only the touched rows are copied; concatenating every
    # per-image array would duplicate all keypoints for each call.
    order = np.argsort(image_indices, kind="stable")
    sorted_images = image_indices[order]
    unique_images, starts = np.unique(sorted_images, return_index=True)
    ends = np.append(starts[1:], n_obs)
    for image, start, end in zip(unique_images.tolist(), starts.tolist(), ends.tolist()):
        rows = order[start:end]
        out[rows] = per_image_arrays[image][feature_indices[rows], :cols]
    return out


def _compact_tracks(
    tracks: TrackSet,
    obs_keep_mask: np.ndarray,
    *,
    min_num_view_per_track: int,
) -> tuple[TrackSet, np.ndarray, int]:
    """Filter observations by boolean mask and drop tracks falling below min_num_view_per_track.

    Returns ``(new_tracks, surviving_track_mask, num_directly_rejected_observations)``.
    """
    n_tracks = tracks.num_tracks
    if n_tracks == 0:
        return _empty_track_set(), np.zeros(0, dtype=bool), 0

    keep = np.asarray(obs_keep_mask, dtype=bool)
    num_removed_obs = int(np.sum(~keep))
    pt_ids = tracks.track_ids_per_observation()
    surviving_counts = np.bincount(pt_ids[keep], minlength=n_tracks)
    track_keep = surviving_counts >= min_num_view_per_track

    if not np.any(track_keep):
        return _empty_track_set(), track_keep, num_removed_obs

    final_obs_keep = keep & track_keep[pt_ids]
    kept_counts = surviving_counts[track_keep].astype(np.int64)
    new_offsets = np.empty(kept_counts.shape[0] + 1, dtype=np.int64)
    new_offsets[0] = 0
    np.cumsum(kept_counts, out=new_offsets[1:])

    return (
        TrackSet(
            offsets=new_offsets,
            image_indices=tracks.image_indices[final_obs_keep].copy(),
            feature_indices=tracks.feature_indices[final_obs_keep].copy(),
        ),
        track_keep,
        num_removed_obs,
    )


def _triangle_support(
    edge_u: np.ndarray, edge_v: np.ndarray, num_nodes: int, *, chunk: int = 1 << 18,
) -> np.ndarray:
    """Return ``|N(u) cap N(v)|`` for every edge, computed in bounded-memory chunks."""
    num_edges = int(edge_u.shape[0])
    support = np.zeros(num_edges, dtype=np.int32)
    if num_edges == 0:
        return support
    adj = csr_matrix(
        (
            np.ones(2 * num_edges, dtype=np.int32),
            (np.concatenate([edge_u, edge_v]), np.concatenate([edge_v, edge_u])),
        ),
        shape=(num_nodes, num_nodes),
    )
    adj.sum_duplicates()
    adj.data[:] = 1
    for start in range(0, num_edges, chunk):
        stop = min(start + chunk, num_edges)
        common = adj[edge_u[start:stop]].multiply(adj[edge_v[start:stop]])
        support[start:stop] = np.asarray(common.sum(axis=1), dtype=np.int32).ravel()
    return support


def _assemble_tracks(
    group: np.ndarray,
    node: np.ndarray,
    node_img: np.ndarray,
    node_feat: np.ndarray,
    node_deg: np.ndarray,
    *,
    min_num_view_per_track: int,
    max_num_view_per_track: int,
) -> TrackSet:
    """Build a CSR track set from ``(group, node)`` membership pairs.

    Groups shorter than ``min_num_view_per_track`` are dropped. Groups longer than
    ``max_num_view_per_track`` keep their best supported nodes (highest correspondence
    degree) instead of being discarded as a whole.
    """
    if group.size == 0:
        return _empty_track_set()
    order = np.lexsort((node_img[node], group))
    group = group[order]
    node = node[order]
    boundaries = np.flatnonzero(np.diff(group)) + 1
    starts = np.concatenate(([0], boundaries))
    lengths = np.diff(np.concatenate((starts, [group.size])))

    keep = np.repeat(lengths >= min_num_view_per_track, lengths)
    for g in np.flatnonzero(lengths > max_num_view_per_track).tolist():
        s, e = int(starts[g]), int(starts[g]) + int(lengths[g])
        members = node[s:e]
        best = np.lexsort((node_img[members], -node_deg[members]))[:max_num_view_per_track]
        keep[s:e] = False
        keep[s + best] = True

    group = group[keep]
    node = node[keep]
    if group.size == 0:
        return _empty_track_set()
    run_starts = np.flatnonzero(np.concatenate(([True], group[1:] != group[:-1])))
    counts = np.diff(np.append(run_starts, group.size))
    offsets = np.empty(counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return TrackSet(
        offsets=offsets,
        image_indices=node_img[node].astype(np.int32, copy=False),
        feature_indices=node_feat[node].astype(np.int32, copy=False),
    )


def _resolve_conflicting_components(
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    tri_support: np.ndarray,
    pair_support: np.ndarray,
    num_nodes: int,
    node_img: np.ndarray,
    node_x: np.ndarray,
    node_y: np.ndarray,
    node_deg: np.ndarray,
    *,
    max_sq: float,
    min_num_view_per_track: int,
    chunk: int = 1 << 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the conflict-checked, support-ordered Union-Find on a set of edges.

    Returns flat ``(group, node)`` membership arrays for every surviving track.

    A merge is rejected when the two components disagree by more than ``max_sq`` (squared
    pixels) on the combined per-image bounding span. Only the offending edge is rejected when
    either side is an established multi-view track (triangle verified with enough views) or
    when both sides are already multi-view components (``len >= 2``). When neither side is
    established and at least one is an isolated node, the conflict is ambiguous and both
    components are tainted so ambiguity cannot spread into clean tracks.
    """
    order = np.lexsort((-pair_support, -tri_support))
    parent = array("i")
    parent.frombytes(np.arange(num_nodes, dtype=np.int32).tobytes())
    has_tri = bytearray(num_nodes)
    tainted = bytearray(num_nodes)
    # Maps component root -> {image_id: (rep_node, min_x, max_x, min_y, max_y)}.
    views: dict[int, dict[int, tuple[int, float, float, float, float]]] = {}
    img = memoryview(node_img)
    deg = memoryview(node_deg)
    xs = memoryview(node_x)
    ys = memoryview(node_y)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def view_of(root: int) -> dict[int, tuple[int, float, float, float, float]]:
        existing = views.get(root)
        if existing is None:
            rx = float(xs[root])
            ry = float(ys[root])
            existing = views[root] = {img[root]: (root, rx, rx, ry, ry)}
        return existing

    for start in range(0, order.shape[0], chunk):
        sel = order[start:start + chunk]
        for a, b, tri in zip(
            edge_u[sel].tolist(), edge_v[sel].tolist(), (tri_support[sel] > 0).tolist(),
        ):
            ra = find(a)
            rb = find(b)
            if ra == rb:
                if tri:
                    has_tri[ra] = 1
                continue
            if tainted[ra] or tainted[rb]:
                continue

            va = view_of(ra)
            vb = view_of(rb)
            if len(va) < len(vb):
                ra, rb = rb, ra
                va, vb = vb, va

            conflict = False
            for im, (_, bx0, bx1, by0, by1) in vb.items():
                entry_a = va.get(im)
                if entry_a is not None:
                    _, ax0, ax1, ay0, ay1 = entry_a
                    dx = (ax1 if ax1 > bx1 else bx1) - (ax0 if ax0 < bx0 else bx0)
                    dy = (ay1 if ay1 > by1 else by1) - (ay0 if ay0 < by0 else by0)
                    if dx * dx + dy * dy > max_sq:
                        conflict = True
                        break
            if conflict:
                established_a = has_tri[ra] and len(va) >= min_num_view_per_track
                established_b = has_tri[rb] and len(vb) >= min_num_view_per_track
                both_multi_view = len(va) >= 2 and len(vb) >= 2
                if not (established_a or established_b or both_multi_view):
                    tainted[ra] = 1
                    tainted[rb] = 1
                continue

            for im, (nb, bx0, bx1, by0, by1) in vb.items():
                entry_a = va.get(im)
                if entry_a is None:
                    va[im] = (nb, bx0, bx1, by0, by1)
                else:
                    na, ax0, ax1, ay0, ay1 = entry_a
                    rep = nb if (deg[nb] > deg[na] or (deg[nb] == deg[na] and nb < na)) else na
                    va[im] = (
                        rep,
                        ax0 if ax0 < bx0 else bx0,
                        ax1 if ax1 > bx1 else bx1,
                        ay0 if ay0 < by0 else by0,
                        ay1 if ay1 > by1 else by1,
                    )
            parent[rb] = ra
            del views[rb]
            if has_tri[rb] or tri:
                has_tri[ra] = 1

    groups: list[int] = []
    members: list[int] = []
    for root, view in views.items():
        if tainted[root]:
            continue
        groups.extend([root] * len(view))
        members.extend(entry[0] for entry in view.values())
    return (
        np.asarray(groups, dtype=np.int64),
        np.asarray(members, dtype=np.int64),
    )


def establish_tracks(
    keypoints: list[np.ndarray],
    pairs: list[SfMPair],
    registered_mask: np.ndarray,
    *,
    thres_inconsistency_px: float = 10.0,
    min_num_view_per_track: int = 3,
    max_num_view_per_track: int = 256,
) -> TrackSet:
    """Establish conflict-free feature tracks from verified two-view correspondences.

    Connected components of the correspondence graph are computed first. A component with at
    most one keypoint per image cannot contain a conflict and becomes a track directly. Only
    components that touch an image more than once go through the triangle-prioritized,
    conflict-checked Union-Find. Tracks longer than ``max_num_view_per_track`` are truncated
    to their best supported views rather than discarded.
    """
    num_images = len(keypoints)
    kp_offsets = np.zeros(num_images + 1, dtype=np.int64)
    for i, kp in enumerate(keypoints):
        kp_offsets[i + 1] = kp_offsets[i] + kp.shape[0]
    total_keypoints = int(kp_offsets[-1])
    index_dtype = np.int32 if total_keypoints < np.iinfo(np.int32).max else np.int64

    edge_u_list: list[np.ndarray] = []
    edge_v_list: list[np.ndarray] = []
    edge_support_list: list[np.ndarray] = []
    for pair in pairs:
        if not pair.valid or pair.inliers.shape[0] == 0:
            continue
        if pair.is_pure_rotation:
            continue
        if pair.rel_rotation is not None and pair.rel_translation is None:
            continue
        if not (registered_mask[pair.idx1] and registered_mask[pair.idx2]):
            continue
        inl = pair.inliers
        n1 = keypoints[pair.idx1].shape[0]
        n2 = keypoints[pair.idx2].shape[0]
        ok = (inl[:, 0] >= 0) & (inl[:, 0] < n1) & (inl[:, 1] >= 0) & (inl[:, 1] < n2)
        inl = inl[ok]
        if inl.shape[0] == 0:
            continue
        edge_u_list.append((kp_offsets[pair.idx1] + inl[:, 0]).astype(index_dtype))
        edge_v_list.append((kp_offsets[pair.idx2] + inl[:, 1]).astype(index_dtype))
        edge_support_list.append(np.full(inl.shape[0], inl.shape[0], dtype=np.int32))

    if not edge_u_list:
        return _empty_track_set()

    all_u = np.concatenate(edge_u_list)
    all_v = np.concatenate(edge_v_list)
    pair_support = np.concatenate(edge_support_list)
    del edge_u_list, edge_v_list, edge_support_list

    # Compact keypoint ids to the nodes touched by at least one edge, without sorting.
    touched = np.zeros(total_keypoints, dtype=bool)
    touched[all_u] = True
    touched[all_v] = True
    node_global = np.flatnonzero(touched)
    num_nodes = int(node_global.shape[0])
    if num_nodes < min_num_view_per_track:
        return _empty_track_set()
    remap = np.cumsum(touched, dtype=np.int32) - 1
    del touched
    u_local = remap[all_u]
    v_local = remap[all_v]
    del remap, all_u, all_v

    node_img = np.searchsorted(kp_offsets[1:], node_global, side="right").astype(np.int32)
    node_feat = (node_global - kp_offsets[node_img]).astype(np.int32)
    del node_global
    node_xy = gather_per_image_features(keypoints, node_img, node_feat, cols=2)
    finite_node = np.all(np.isfinite(node_xy), axis=1)
    valid_edge = finite_node[u_local] & finite_node[v_local] & (node_img[u_local] != node_img[v_local])
    if not np.any(valid_edge):
        return _empty_track_set()
    u_local = u_local[valid_edge]
    v_local = v_local[valid_edge]
    pair_support = pair_support[valid_edge]
    del valid_edge

    node_deg = (
        np.bincount(u_local, minlength=num_nodes) + np.bincount(v_local, minlength=num_nodes)
    ).astype(np.int32)

    _, labels = undirected_components(num_nodes, u_local, v_local)
    num_labels = int(labels.max()) + 1
    comp_size = np.bincount(labels, minlength=num_labels)
    image_keys = np.unique(labels.astype(np.int64) * num_images + node_img)
    comp_images = np.bincount((image_keys // num_images).astype(np.int64), minlength=num_labels)
    del image_keys
    conflict_free = comp_size == comp_images
    node_conflict_free = conflict_free[labels]

    clean_nodes = np.flatnonzero(node_conflict_free & (comp_size[labels] > 1))
    group_parts = [labels[clean_nodes].astype(np.int64)]
    node_parts = [clean_nodes.astype(np.int64)]

    edge_conflict_free = node_conflict_free[u_local]
    if not np.all(edge_conflict_free):
        ambiguous = ~edge_conflict_free
        amb_u = u_local[ambiguous]
        amb_v = v_local[ambiguous]
        amb_pair_support = pair_support[ambiguous]
        amb_tri = _triangle_support(amb_u, amb_v, num_nodes)
        groups, members = _resolve_conflicting_components(
            amb_u, amb_v, amb_tri, amb_pair_support, num_nodes, node_img,
            np.ascontiguousarray(node_xy[:, 0]), np.ascontiguousarray(node_xy[:, 1]),
            node_deg,
            max_sq=float(thres_inconsistency_px) ** 2,
            min_num_view_per_track=min_num_view_per_track,
        )
        # Offset so ambiguous group ids never collide with component labels.
        group_parts.append(groups + num_labels)
        node_parts.append(members)

    return _assemble_tracks(
        np.concatenate(group_parts), np.concatenate(node_parts),
        node_img, node_feat, node_deg,
        min_num_view_per_track=min_num_view_per_track,
        max_num_view_per_track=max_num_view_per_track,
    )


def _scene_depth_floor(cam_centers: np.ndarray, pt_positions: np.ndarray) -> float:
    all_pts = (
        np.concatenate([cam_centers, pt_positions], axis=0)
        if pt_positions.shape[0] > 0
        else cam_centers
    )
    if all_pts.shape[0] == 0:
        return 1e-6
    ctr = np.median(all_pts, axis=0)
    rad = float(np.median(np.linalg.norm(all_pts - ctr[None, :], axis=1)))
    return max(1e-8, 1e-6 * max(rad, 1.0))


def filter_tracks_by_angle(
    tracks: TrackSet,
    cam_rotations: np.ndarray,
    cam_centers: np.ndarray,
    undistorted_cam_rays: list[np.ndarray],
    pt_positions: np.ndarray,
    *,
    max_angle_error_deg: float = 1.0,
    min_num_view_per_track: int = 3,
) -> tuple[TrackSet, np.ndarray, int]:
    """Filter track observations failing cheirality or exceeding max_angle_error_deg."""
    if tracks.num_tracks == 0:
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64), 0

    pt_ids = tracks.track_ids_per_observation()
    imgs = tracks.image_indices
    feats = tracks.feature_indices

    cam_rays = gather_per_image_features(undistorted_cam_rays, imgs, feats, cols=3)
    ray_norms = np.linalg.norm(cam_rays, axis=1, keepdims=True)
    valid_ray = np.all(np.isfinite(cam_rays), axis=1) & (ray_norms[:, 0] > 1e-8)
    cam_rays_unit = cam_rays / np.maximum(ray_norms, 1e-12)
    world_rays = np.einsum("kji,kj->ki", cam_rotations[imgs], cam_rays_unit)
    world_rays /= np.maximum(np.linalg.norm(world_rays, axis=1, keepdims=True), 1e-12)

    vecs = pt_positions[pt_ids] - cam_centers[imgs]
    p_cam = np.einsum("kij,kj->ki", cam_rotations[imgs], vecs)
    dists = np.linalg.norm(vecs, axis=1)
    depth_floor = _scene_depth_floor(cam_centers, pt_positions)

    unit_vecs = vecs / np.maximum(dists[:, None], 1e-12)
    cos_angles = np.sum(world_rays * unit_vecs, axis=1)
    cos_thresh = float(np.cos(np.deg2rad(max_angle_error_deg)))

    obs_keep = (
        valid_ray
        & np.isfinite(dists)
        & (dists > depth_floor)
        & np.isfinite(p_cam[:, 2])
        & (p_cam[:, 2] > depth_floor)
        & np.isfinite(cos_angles)
        & (cos_angles >= cos_thresh)
    )
    new_tracks, track_keep, n_filtered = _compact_tracks(
        tracks, obs_keep, min_num_view_per_track=min_num_view_per_track
    )
    return new_tracks, pt_positions[track_keep], n_filtered


def _project_observations_px(
    p_cam: np.ndarray,
    active_mask: np.ndarray,
    image_indices: np.ndarray,
    cameras: Sequence[SfMCamera],
    image_camera_indices: np.ndarray,
) -> np.ndarray:
    """Project active front-of-camera 3D points to distorted pixel coordinates."""
    proj_px = np.full((p_cam.shape[0], 2), np.nan, dtype=np.float64)
    if not np.any(active_mask):
        return proj_px
    if len(cameras) == 1:
        cam = cameras[0]
        proj_px[active_mask] = colmap_project_points(p_cam[active_mask], cam.model_id, cam.params)
        return proj_px
    obs_cams = np.asarray(image_camera_indices, dtype=np.int64)[image_indices]
    for cam_idx in np.unique(obs_cams[active_mask]).tolist():
        sel = active_mask & (obs_cams == cam_idx)
        cam = cameras[cam_idx]
        proj_px[sel] = colmap_project_points(p_cam[sel], cam.model_id, cam.params)
    return proj_px


def filter_tracks_by_reprojection_normalized(
    tracks: TrackSet,
    cam_rotations: np.ndarray,
    cam_translations: np.ndarray,
    pt_positions: np.ndarray,
    undistorted_norm_xy: list[np.ndarray],
    *,
    max_reprojection_error: float = 1e-2,
    min_num_view_per_track: int = 3,
    target_norm_xy: np.ndarray | None = None,
    image_focals: np.ndarray | None = None,
    cameras: Sequence[SfMCamera] | None = None,
    image_camera_indices: np.ndarray | None = None,
    target_px: np.ndarray | None = None,
    target_valid_mask: np.ndarray | None = None,
    gpu_eval: TrackEvaluator | None = None,
    cancel_event: Event | None = None,
) -> tuple[TrackSet, np.ndarray, int]:
    """Filter observations by cheirality and pixel/normalized reprojection error.

    When ``target_px``, ``cameras``, and ``image_camera_indices`` are provided, errors are
    measured in distorted pixel space using each camera's full intrinsic and distortion model
    (including separate ``fx`` and ``fy``). Otherwise, errors are computed in normalized plane
    coordinates scaled by per-camera ``(fx, fy)`` if ``cameras`` is provided, or ``image_focals``.

    Returns exact count of individual observations rejected by the reprojection/cheirality mask.
    """
    if tracks.num_tracks == 0:
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64), 0

    pt_ids = tracks.track_ids_per_observation()
    imgs = tracks.image_indices
    feats = tracks.feature_indices

    cam_centers = -np.einsum("nji,nj->ni", cam_rotations, cam_translations)
    depth_floor = _scene_depth_floor(cam_centers, pt_positions)

    if (
        gpu_eval is not None
        and target_px is not None
        and cameras is not None
        and image_camera_indices is not None
    ):
        err_sq = gpu_eval.evaluate_reprojection_sq(
            cam_rotations=cam_rotations,
            cam_translations=cam_translations,
            pt_positions=pt_positions,
            obs_image_indices=imgs,
            obs_pt_indices=pt_ids,
            obs_target_px=target_px,
            cameras=cameras,
            image_camera_indices=image_camera_indices,
            depth_floor=depth_floor,
            cancel_event=cancel_event,
        )
        obs_keep = (err_sq >= 0.0) & np.isfinite(err_sq) & (err_sq <= max_reprojection_error ** 2)
    else:
        p_cam = (
            np.einsum("kij,kj->ki", cam_rotations[imgs], pt_positions[pt_ids])
            + cam_translations[imgs]
        )
        in_front = np.all(np.isfinite(p_cam), axis=1) & (p_cam[:, 2] > depth_floor)

        if target_px is not None and cameras is not None and image_camera_indices is not None:
            proj_px = _project_observations_px(p_cam, in_front, imgs, cameras, image_camera_indices)
            err_sq = np.sum((proj_px - target_px) ** 2, axis=1)
        else:
            safe_z = np.where(in_front, p_cam[:, 2], 1.0)
            proj_uv = p_cam[:, :2] / safe_z[:, None]
            target_uv = (
                target_norm_xy
                if target_norm_xy is not None
                else gather_per_image_features(undistorted_norm_xy, imgs, feats, cols=2)
            )
            diff_uv = proj_uv - target_uv
            if cameras is not None and image_camera_indices is not None:
                obs_cams = np.asarray(image_camera_indices, dtype=np.int64)[imgs]
                diff_uv[:, 0] *= np.array([cam.fx for cam in cameras], dtype=np.float64)[obs_cams]
                diff_uv[:, 1] *= np.array([cam.fy for cam in cameras], dtype=np.float64)[obs_cams]
            elif image_focals is not None:
                diff_uv *= np.asarray(image_focals, dtype=np.float64)[imgs, None]
            err_sq = np.sum(diff_uv * diff_uv, axis=1)

        obs_keep = in_front & np.isfinite(err_sq) & (err_sq <= max_reprojection_error ** 2)
    if target_valid_mask is not None:
        obs_keep &= np.asarray(target_valid_mask, dtype=bool)

    new_tracks, track_keep, n_filtered = _compact_tracks(
        tracks, obs_keep, min_num_view_per_track=min_num_view_per_track
    )
    return new_tracks, pt_positions[track_keep], n_filtered


def filter_tracks_triangulation_angle(
    tracks: TrackSet,
    cam_centers: np.ndarray,
    pt_positions: np.ndarray,
    *,
    min_triangulation_angle_deg: float = 1.5,
) -> tuple[TrackSet, np.ndarray, int]:
    """Keep tracks with well-conditioned triangulation baseline angle in [min_angle, 180 - min_angle].

    Rejects both near-parallel (0 deg) and near-antiparallel (180 deg, cameras straddling a
    collinear point with unobservable depth along the baseline), as well as zero-length rays,
    using O(L) memory per track rather than allocating full L x L matrices on long tracks.
    """
    n_tracks = tracks.num_tracks
    if n_tracks == 0:
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64), 0

    pt_ids = tracks.track_ids_per_observation()
    vecs = pt_positions[pt_ids] - cam_centers[tracks.image_indices]
    norms = np.linalg.norm(vecs, axis=1)
    depth_floor = _scene_depth_floor(cam_centers, pt_positions)
    valid_vec = np.all(np.isfinite(vecs), axis=1) & (norms > depth_floor)
    unit_rays = vecs / np.maximum(norms[:, None], 1e-12)

    cos_thresh = float(np.cos(np.deg2rad(min_triangulation_angle_deg)))
    valid_counts = np.bincount(pt_ids[valid_vec], minlength=n_tracks)
    track_keep = np.zeros(n_tracks, dtype=bool)
    multi_valid = valid_counts >= 2
    if np.any(multi_valid):
        # Vectorized O(N_obs) first-pivot check across all tracks at once:
        # sin(theta) >= sin(min_angle) <=> |u . v| <= cos_thresh.
        valid_obs_idx = np.flatnonzero(valid_vec)
        valid_pt_ids = pt_ids[valid_obs_idx]
        first_mask = np.empty(valid_pt_ids.shape[0], dtype=bool)
        first_mask[0] = True
        first_mask[1:] = valid_pt_ids[1:] != valid_pt_ids[:-1]
        pivot_rays = np.zeros((n_tracks, 3), dtype=np.float64)
        pivot_rays[valid_pt_ids[first_mask]] = unit_rays[valid_obs_idx[first_mask]]

        abs_d0_all = np.abs(np.einsum("ki,ki->k", unit_rays[valid_obs_idx], pivot_rays[valid_pt_ids]))
        fast_pass = (
            np.bincount(valid_pt_ids[abs_d0_all <= cos_thresh], minlength=n_tracks) > 0
        ) & multi_valid
        track_keep |= fast_pass

        borderline = np.flatnonzero(multi_valid & ~fast_pass)
        for p in borderline.tolist():
            s, e = int(tracks.offsets[p]), int(tracks.offsets[p + 1])
            valid_p = valid_vec[s:e]
            r_p = unit_rays[s:e][valid_p]
            n_r = int(r_p.shape[0])
            for start in range(0, n_r, 64):
                abs_dots = np.abs(r_p[start:start + 64] @ r_p.T)
                if float(np.min(abs_dots)) <= cos_thresh:
                    track_keep[p] = True
                    break

    removed_tracks = int(np.sum(~track_keep))
    if not np.any(track_keep):
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64), removed_tracks

    obs_keep = track_keep[pt_ids] & valid_vec
    new_tracks, track_keep_after, _ = _compact_tracks(
        tracks, obs_keep, min_num_view_per_track=2
    )
    final_removed = n_tracks - new_tracks.num_tracks
    if new_tracks.num_tracks == 0:
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64), final_removed
    return new_tracks, pt_positions[track_keep_after], final_removed


def prune_weakly_connected_images(
    num_images: int,
    registered_mask: np.ndarray,
    tracks: TrackSet,
    pt_positions: np.ndarray,
    *,
    min_num_observations: int = 15,
    min_num_view_per_track: int = 3,
) -> tuple[np.ndarray, TrackSet, np.ndarray]:
    """Iteratively deregister views with < min_num_observations and compact tracks to a fixed point."""
    reg = np.asarray(registered_mask, dtype=bool).copy()
    cur_tracks = tracks
    cur_pts = pt_positions

    while True:
        if cur_tracks.num_tracks == 0:
            reg[:] = False
            return reg, _empty_track_set(), np.zeros((0, 3), dtype=np.float64)

        obs_on_reg = reg[cur_tracks.image_indices]
        if not np.all(obs_on_reg):
            cur_tracks, t_keep, _ = _compact_tracks(
                cur_tracks, obs_on_reg, min_num_view_per_track=min_num_view_per_track
            )
            cur_pts = cur_pts[t_keep]
            if cur_tracks.num_tracks == 0:
                reg[:] = False
                return reg, _empty_track_set(), np.zeros((0, 3), dtype=np.float64)

        counts = np.bincount(cur_tracks.image_indices, minlength=num_images)
        weak = reg & (counts < min_num_observations)
        if not np.any(weak):
            return reg, cur_tracks, cur_pts

        reg[weak] = False


def compact_supported_views_and_tracks(
    num_images: int,
    registered_mask: np.ndarray,
    tracks: TrackSet,
    pt_positions: np.ndarray | None = None,
    *,
    min_view_observations: int = 2,
    min_num_view_per_track: int = 2,
) -> tuple[np.ndarray, TrackSet, np.ndarray | None]:
    """Prune unsupported views/tracks to a fixed point and keep the largest connected visibility island."""
    pts_in = (
        np.zeros((tracks.num_tracks, 3), dtype=np.float64)
        if pt_positions is None
        else pt_positions
    )
    reg, cur_tracks, cur_pts = prune_weakly_connected_images(
        num_images,
        registered_mask,
        tracks,
        pts_in,
        min_num_observations=max(1, min_view_observations),
        min_num_view_per_track=max(2, min_num_view_per_track),
    )
    if cur_tracks.num_tracks == 0 or int(np.sum(reg)) == 0:
        reg[:] = False
        return reg, _empty_track_set(), (None if pt_positions is None else np.zeros((0, 3), dtype=np.float64))

    # Extract largest connected component of the bipartite (image, track) visibility graph.
    _, image_labels, _ = bipartite_components(
        num_images, cur_tracks.num_tracks,
        cur_tracks.image_indices, cur_tracks.track_ids_per_observation(),
    )
    img_counts = np.bincount(cur_tracks.image_indices, minlength=num_images)
    reg_images = np.flatnonzero(reg)
    if reg_images.size == 0:
        reg[:] = False
        return reg, _empty_track_set(), (None if pt_positions is None else np.zeros((0, 3), dtype=np.float64))

    # Rank components by view count, then observation count, then lowest image index.
    reg_labels = image_labels[reg_images]
    labels, first_pos, num_views = np.unique(reg_labels, return_index=True, return_counts=True)
    num_obs = np.bincount(reg_labels, weights=img_counts[reg_images])[labels]
    best = max(
        range(labels.size),
        key=lambda i: (int(num_views[i]), float(num_obs[i]), -int(reg_images[first_pos[i]])),
    )
    best_images = reg_images[reg_labels == labels[best]]
    new_reg = np.zeros(num_images, dtype=bool)
    new_reg[best_images] = True

    if not np.array_equal(new_reg, reg):
        new_reg, cur_tracks, cur_pts = prune_weakly_connected_images(
            num_images,
            new_reg,
            cur_tracks,
            cur_pts,
            min_num_observations=max(1, min_view_observations),
            min_num_view_per_track=max(2, min_num_view_per_track),
        )

    return new_reg, cur_tracks, (None if pt_positions is None else cur_pts)


def _midpoint_from_rays(
    group_ids: np.ndarray,
    num_groups: int,
    world_rays: np.ndarray,
    obs_centers: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form (optionally weighted) L2 midpoint of unit world rays, grouped per track.

    Minimizes sum_k w_k ||(I - d_k d_k^T) (X - c_k)||_2^2 per group. Returns
    ``(points, valid)`` where a group is valid when its normal matrix is well conditioned
    and at least two observations see the solution in front of their camera.
    """
    p_mats = np.eye(3, dtype=np.float64)[None, :, :] - world_rays[:, :, None] * world_rays[:, None, :]
    if weights is not None:
        p_mats = p_mats * weights[:, None, None]
    rhs_obs = np.einsum("kij,kj->ki", p_mats, obs_centers)

    a_blocks = np.empty((num_groups, 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(i, 3):
            a_blocks[:, i, j] = a_blocks[:, j, i] = np.bincount(
                group_ids, weights=p_mats[:, i, j], minlength=num_groups,
            )
    b_vecs = np.stack(
        [np.bincount(group_ids, weights=rhs_obs[:, i], minlength=num_groups) for i in range(3)],
        axis=1,
    )

    finite = np.all(np.isfinite(a_blocks), axis=(1, 2))
    solvable = np.zeros(num_groups, dtype=bool)
    solvable[finite] = np.linalg.eigvalsh(a_blocks[finite])[:, 0] > 1e-5
    points = np.zeros((num_groups, 3), dtype=np.float64)
    if np.any(solvable):
        points[solvable] = np.linalg.solve(
            a_blocks[solvable], b_vecs[solvable][:, :, None],
        )[:, :, 0]
    chords = points[group_ids] - obs_centers
    positive = np.einsum("ki,ki->k", chords, world_rays) > 1e-5
    num_positive = np.bincount(group_ids, weights=positive, minlength=num_groups)
    valid = solvable & np.all(np.isfinite(points), axis=1) & (num_positive >= 2)
    return points, valid


def triangulate_tracks_midpoint(
    tracks: TrackSet,
    cam_rotations: np.ndarray,
    cam_centers: np.ndarray,
    undistorted_cam_rays: list[np.ndarray],
    *,
    track_mask: np.ndarray | None = None,
    irls_rounds: int = 0,
    max_angle_error_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form (optionally Cauchy-IRLS refined) midpoint ray triangulation for selected tracks.

    Minimizes sum_{k in O(p)} w_k ||(I - d_k d_k^T) (X_p - c_{i_k})||_2^2 per track p.
    When ``irls_rounds > 0``, refines weights via Cauchy reweighting wrt ``max_angle_error_deg``
    so isolated outlier rays cannot corrupt multi-view triangulations.
    Returns ``(pt_positions, valid_mask)`` of shapes ``(N_p, 3)`` and ``(N_p,)``.
    """
    n_tracks = tracks.num_tracks
    pts = np.zeros((n_tracks, 3), dtype=np.float64)
    valid = np.zeros(n_tracks, dtype=bool)
    counts = np.diff(tracks.offsets)
    if track_mask is None:
        selected = np.arange(n_tracks)
        imgs = tracks.image_indices
        feats = tracks.feature_indices
    else:
        mask = np.asarray(track_mask, dtype=bool)
        if mask.shape != (n_tracks,):
            raise ValueError(f"track_mask must have shape ({n_tracks},)")
        selected = np.flatnonzero(mask)
        obs_mask = np.repeat(mask, counts)
        imgs = tracks.image_indices[obs_mask]
        feats = tracks.feature_indices[obs_mask]
    if selected.size == 0:
        return pts, valid

    cam_rays = gather_per_image_features(undistorted_cam_rays, imgs, feats, cols=3)
    cam_rays /= np.maximum(np.linalg.norm(cam_rays, axis=1, keepdims=True), 1e-12)
    world_rays = np.einsum("kji,kj->ki", cam_rotations[imgs], cam_rays)
    world_rays /= np.maximum(np.linalg.norm(world_rays, axis=1, keepdims=True), 1e-12)

    group_ids = np.repeat(np.arange(selected.size), counts[selected])
    obs_centers = cam_centers[imgs]
    points, ok = _midpoint_from_rays(group_ids, selected.size, world_rays, obs_centers)
    if irls_rounds > 0:
        scale_rad = max(float(np.deg2rad(max_angle_error_deg)), 1e-4)
        for _ in range(irls_rounds):
            if not np.any(ok):
                break
            vecs = points[group_ids] - obs_centers
            dists = np.linalg.norm(vecs, axis=1)
            unit_vecs = vecs / np.maximum(dists[:, None], 1e-12)
            cos_ang = np.clip(np.sum(world_rays * unit_vecs, axis=1), -1.0, 1.0)
            theta = np.arccos(cos_ang)
            front = (np.einsum("ki,ki->k", vecs, world_rays) > 1e-5) & (dists > 1e-5)
            weights = np.where(
                ok[group_ids],
                np.where(front, 1.0 / (1.0 + (theta / scale_rad) ** 2), 1e-4),
                1.0,
            )
            new_pts, new_ok = _midpoint_from_rays(
                group_ids, selected.size, world_rays, obs_centers, weights=weights,
            )
            improve = new_ok | ~ok
            points[improve] = new_pts[improve]
            ok |= new_ok
    pts[selected[ok]] = points[ok]
    valid[selected[ok]] = True
    return pts, valid


def rescue_tracks_after_global_positioning(
    tracks: TrackSet,
    cam_rotations: np.ndarray,
    cam_centers: np.ndarray,
    undistorted_cam_rays: list[np.ndarray],
    pt_positions: np.ndarray,
    *,
    max_angle_error_deg: float = 2.0,
    irls_rounds: int = 4,
) -> np.ndarray:
    """Selectively rescue post-GP tracks with non-cheiral observations via robust midpoint.

    Candidates are accepted only when Cauchy-weighted midpoint triangulation strictly improves
    cheiral angular-inlier support (or preserves equal support with lower truncated angular loss)
    compared to the Huber Global Positioning estimate.
    """
    out_pts = pt_positions.copy()
    if tracks.num_tracks == 0:
        return out_pts

    obs_pt_idx = tracks.track_ids_per_observation()
    z_gp = np.einsum(
        "ki,ki->k",
        cam_rotations[tracks.image_indices, 2],
        out_pts[obs_pt_idx] - cam_centers[tracks.image_indices],
    )
    behind = obs_pt_idx[z_gp <= 0.0]
    if behind.size == 0:
        return out_pts

    rescue_mask = np.bincount(behind, minlength=tracks.num_tracks) > 0
    mid_pts, mid_ok = triangulate_tracks_midpoint(
        tracks,
        cam_rotations,
        cam_centers,
        undistorted_cam_rays,
        track_mask=rescue_mask,
        irls_rounds=irls_rounds,
        max_angle_error_deg=max_angle_error_deg,
    )
    cand_mask = rescue_mask & mid_ok
    if not np.any(cand_mask):
        return out_pts

    counts = np.diff(tracks.offsets)
    cand_tracks = np.flatnonzero(cand_mask)
    obs_sel = np.repeat(cand_mask, counts)
    obs_g = np.repeat(np.arange(cand_tracks.size), counts[cand_tracks])
    imgs = tracks.image_indices[obs_sel]
    feats = tracks.feature_indices[obs_sel]

    cam_rays = gather_per_image_features(undistorted_cam_rays, imgs, feats, cols=3)
    ray_norms = np.linalg.norm(cam_rays, axis=1, keepdims=True)
    valid_ray = np.all(np.isfinite(cam_rays), axis=1) & (ray_norms[:, 0] > 1e-8)
    cam_rays = cam_rays / np.maximum(ray_norms, 1e-12)
    world_rays = np.einsum("kji,kj->ki", cam_rotations[imgs], cam_rays)
    world_rays /= np.maximum(np.linalg.norm(world_rays, axis=1, keepdims=True), 1e-12)

    obs_centers = cam_centers[imgs]
    obs_z_axes = cam_rotations[imgs, 2]
    depth_floor = _scene_depth_floor(cam_centers, out_pts)
    cos_thresh = float(np.cos(np.deg2rad(max_angle_error_deg)))
    cap_loss = 2.0 * max(1.0 - cos_thresh, 1e-6)

    def score(cands: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vecs = cands[obs_g] - obs_centers
        dists = np.linalg.norm(vecs, axis=1)
        p_cam_z = np.einsum("ki,ki->k", obs_z_axes, vecs)
        unit_vecs = vecs / np.maximum(dists[:, None], 1e-12)
        cos_ang = np.sum(world_rays * unit_vecs, axis=1)
        in_front = (
            valid_ray
            & np.isfinite(p_cam_z) & (p_cam_z > depth_floor)
            & np.isfinite(dists) & (dists > depth_floor)
        )
        inlier = in_front & np.isfinite(cos_ang) & (cos_ang >= cos_thresh)
        loss = np.where(
            in_front & np.isfinite(cos_ang),
            np.minimum(np.maximum(1.0 - cos_ang, 0.0), cap_loss),
            cap_loss,
        )
        n_inl = np.bincount(obs_g, weights=inlier, minlength=cand_tracks.size)
        n_front = np.bincount(obs_g, weights=in_front, minlength=cand_tracks.size)
        loss_sum = np.bincount(obs_g, weights=loss, minlength=cand_tracks.size)
        return n_inl, n_front, loss_sum

    inl_gp, front_gp, loss_gp = score(out_pts[cand_tracks])
    inl_mid, front_mid, loss_mid = score(mid_pts[cand_tracks])

    accept = (
        (inl_mid > inl_gp)
        | ((inl_mid == inl_gp) & (front_mid > front_gp))
        | ((inl_mid == inl_gp) & (front_mid == front_gp) & (loss_mid < loss_gp))
    )
    accepted_idx = cand_tracks[accept]
    out_pts[accepted_idx] = mid_pts[accepted_idx]
    return out_pts


def complete_tracks(
    pool: TrackSet,
    tracks: TrackSet,
    pt_positions: np.ndarray,
    cam_rotations: np.ndarray,
    cam_translations: np.ndarray,
    cam_centers: np.ndarray,
    registered_mask: np.ndarray,
    pool_norm_xy: np.ndarray,
    image_focals: np.ndarray,
    *,
    max_error_px: float,
    min_num_view_per_track: int,
    retriangulation_rounds: int = 4,
    pool_valid_mask: np.ndarray | None = None,
    pool_px: np.ndarray | None = None,
    cameras: Sequence[SfMCamera] | None = None,
    image_camera_indices: np.ndarray | None = None,
    gpu_eval: TrackEvaluator | None = None,
    cancel_event: Event | None = None,
) -> tuple[TrackSet, np.ndarray]:
    """Recover observations and tracks that earlier filters rejected, using the refined model.

    Every observation of the original track ``pool`` is re-evaluated against the current poses
    and intrinsics (``pool_norm_xy`` holds normalized undistorted keypoints for midpoint
    triangulation; ``pool_valid_mask`` propagates undistortion validity). When ``pool_px``,
    ``cameras``, and ``image_camera_indices`` are supplied, reprojection errors are measured
    against ``pool_px`` in distorted pixel space using each camera's full model (and separate
    ``fx``, ``fy``).
    """
    if pool.num_tracks == 0 or pool.image_indices.shape[0] == 0:
        return tracks, pt_positions
    imgs = pool.image_indices
    feats = pool.feature_indices
    pool_ids = pool.track_ids_per_observation()
    n_pool = pool.num_tracks

    obs_ok = registered_mask[imgs] & np.all(np.isfinite(pool_norm_xy), axis=1)
    if pool_valid_mask is not None:
        obs_ok &= np.asarray(pool_valid_mask, dtype=bool)

    # Map surviving tracks back to their pool track through the first observation.
    stride = int(max(feats.max(), tracks.feature_indices.max(initial=0))) + 1
    pool_keys = imgs.astype(np.int64) * stride + feats
    sorter = np.argsort(pool_keys, kind="stable")
    sorted_keys = pool_keys[sorter]
    first_obs = tracks.offsets[:-1]
    survivor_keys = (
        tracks.image_indices[first_obs].astype(np.int64) * stride
        + tracks.feature_indices[first_obs]
    )
    where = np.minimum(np.searchsorted(sorted_keys, survivor_keys), sorted_keys.size - 1)
    matched = sorted_keys[where] == survivor_keys
    survivor_pool_ids = pool_ids[sorter[where[matched]]]

    points = np.zeros((n_pool, 3), dtype=np.float64)
    has_point = np.zeros(n_pool, dtype=bool)
    is_survivor = np.zeros(n_pool, dtype=bool)
    points[survivor_pool_ids] = pt_positions[matched]
    has_point[survivor_pool_ids] = True
    is_survivor[survivor_pool_ids] = True

    use_distorted_px = (
        pool_px is not None
        and cameras is not None
        and image_camera_indices is not None
    )
    if gpu_eval is not None and use_distorted_px:
        assert pool_px is not None and cameras is not None and image_camera_indices is not None
        if np.any(~is_survivor):
            safe_norm = np.where(obs_ok[:, None], pool_norm_xy, 0.0)
            rays_cam = np.column_stack([safe_norm, np.ones(pool_norm_xy.shape[0])])
            rays_cam /= np.linalg.norm(rays_cam, axis=1, keepdims=True)
            world_rays = np.einsum("kji,kj->ki", cam_rotations[imgs], rays_cam)
        else:
            world_rays = np.zeros((imgs.shape[0], 3), dtype=np.float64)
        points, err_sq = gpu_eval.complete_tracks_gpu(
            pool_offsets=pool.offsets,
            pool_images=imgs,
            pool_track_ids=pool_ids,
            pool_px=pool_px,
            pool_world_rays=world_rays,
            obs_ok=obs_ok,
            is_survivor=is_survivor,
            init_points=points,
            cam_rotations=cam_rotations,
            cam_translations=cam_translations,
            registered_mask=registered_mask,
            cameras=cameras,
            image_camera_indices=image_camera_indices,
            max_error_px=max_error_px,
            retriangulation_rounds=retriangulation_rounds,
            cancel_event=cancel_event,
        )
        keep_obs = obs_ok & (err_sq >= 0.0) & np.isfinite(err_sq) & (err_sq <= max_error_px ** 2)
    else:
        focal = image_focals[imgs]
        rot = cam_rotations[imgs]
        trans = cam_translations[imgs]
        centers = cam_centers[imgs]
        safe_norm = np.where(obs_ok[:, None], pool_norm_xy, 0.0)
        rays_cam = np.column_stack([safe_norm, np.ones(pool_norm_xy.shape[0])])
        rays_cam /= np.linalg.norm(rays_cam, axis=1, keepdims=True)
        world_rays = np.einsum("kji,kj->ki", rot, rays_cam)

        def triangulate(weights: np.ndarray, track_mask: np.ndarray) -> None:
            sel = obs_ok & (weights > 1e-4) & track_mask[pool_ids]
            if not np.any(sel):
                return
            group_tracks, group_ids = np.unique(pool_ids[sel], return_inverse=True)
            new_points, ok = _midpoint_from_rays(
                group_ids, group_tracks.size, world_rays[sel], centers[sel], weights[sel],
            )
            points[group_tracks[ok]] = new_points[ok]
            has_point[group_tracks[ok]] = True

        def reprojection_error_px(subset_mask: np.ndarray | None = None) -> np.ndarray:
            out_err = np.full(imgs.shape[0], np.inf, dtype=np.float64)
            active = obs_ok & has_point[pool_ids]
            if subset_mask is not None:
                active &= subset_mask[pool_ids]
            if not np.any(active):
                return out_err
            sel = np.flatnonzero(active) if subset_mask is not None else slice(None)
            p_cam = np.einsum("kij,kj->ki", rot[sel], points[pool_ids[sel]]) + trans[sel]
            front = np.all(np.isfinite(p_cam), axis=1) & (p_cam[:, 2] > 1e-9)
            if subset_mask is None:
                front &= active
            if use_distorted_px:
                assert pool_px is not None and cameras is not None and image_camera_indices is not None
                proj_px = _project_observations_px(
                    p_cam, front, imgs[sel], cameras, image_camera_indices,
                )
                err_sub = np.linalg.norm(proj_px - pool_px[sel], axis=1)
            else:
                safe_z = np.where(front, p_cam[:, 2], 1.0)
                diff_uv = np.where(front[:, None], p_cam[:, :2] / safe_z[:, None] - safe_norm[sel], 0.0)
                if cameras is not None and image_camera_indices is not None:
                    obs_cams = np.asarray(image_camera_indices, dtype=np.int64)[imgs[sel]]
                    diff_uv[:, 0] *= np.array([cam.fx for cam in cameras], dtype=np.float64)[obs_cams]
                    diff_uv[:, 1] *= np.array([cam.fy for cam in cameras], dtype=np.float64)[obs_cams]
                else:
                    diff_uv *= focal[sel, None]
                err_sub = np.linalg.norm(diff_uv, axis=1)
            valid_sub = front & np.isfinite(err_sub)
            if subset_mask is None:
                return np.where(valid_sub, err_sub, np.inf)
            out_err[sel[valid_sub]] = err_sub[valid_sub]
            return out_err

        # Robust (Cauchy weighted) midpoint refinement keeps a single outlier from dragging a
        # removed track's initial point away from its inliers.
        candidates = ~is_survivor
        weights = obs_ok.astype(np.float64)
        triangulate(weights, candidates)
        for _ in range(retriangulation_rounds):
            err_px = reprojection_error_px(candidates)
            weights = np.where(np.isfinite(err_px), 1.0 / (1.0 + (err_px / max_error_px) ** 2), 0.0)
            triangulate(weights, candidates)
        keep_obs = reprojection_error_px() <= max_error_px

    counts = np.bincount(pool_ids[keep_obs], minlength=n_pool)
    keep_track = counts >= min_num_view_per_track
    keep_obs &= keep_track[pool_ids]
    kept_counts = counts[keep_track]
    offsets = np.empty(kept_counts.shape[0] + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(kept_counts, out=offsets[1:])
    if kept_counts.size == 0:
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64)
    return (
        TrackSet(
            offsets=offsets,
            image_indices=imgs[keep_obs].copy(),
            feature_indices=feats[keep_obs].copy(),
        ),
        points[keep_track],
    )
