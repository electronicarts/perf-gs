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

import numpy as np
from scipy.sparse import csr_matrix

from trainer.backend.sfm.colmap_io import SfMPair
from trainer.backend.sfm.graph import bipartite_components, undirected_components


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
    pixels) on a shared image. Only the offending edge is rejected when either side is an
    established multi-view track (triangle verified with enough views). When neither side
    is established the conflict is ambiguous and both components are tainted. Tainted
    components never merge again, so ambiguity cannot spread into established tracks.
    """
    order = np.lexsort((-pair_support, -tri_support))
    parent = array("i")
    parent.frombytes(np.arange(num_nodes, dtype=np.int32).tobytes())
    has_tri = bytearray(num_nodes)
    tainted = bytearray(num_nodes)
    views: dict[int, dict[int, int]] = {}
    img = memoryview(node_img)
    deg = memoryview(node_deg)
    xs = memoryview(node_x)
    ys = memoryview(node_y)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def view_of(root: int) -> dict[int, int]:
        existing = views.get(root)
        if existing is None:
            existing = views[root] = {img[root]: root}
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
            for im, nb in vb.items():
                na = va.get(im)
                if na is not None:
                    dx = xs[na] - xs[nb]
                    dy = ys[na] - ys[nb]
                    if dx * dx + dy * dy > max_sq:
                        conflict = True
                        break
            if conflict:
                established_a = has_tri[ra] and len(va) >= min_num_view_per_track
                established_b = has_tri[rb] and len(vb) >= min_num_view_per_track
                if not (established_a or established_b):
                    tainted[ra] = 1
                    tainted[rb] = 1
                continue

            for im, nb in vb.items():
                na = va.get(im)
                if na is None or deg[nb] > deg[na] or (deg[nb] == deg[na] and nb < na):
                    va[im] = nb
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
        members.extend(view.values())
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
) -> tuple[TrackSet, np.ndarray, int]:
    """Filter observations by reprojection error ||(x/z, y/z) - u_undist||_2.

    The error is measured on the normalized image plane and compared against
    ``max_reprojection_error`` directly. When ``image_focals`` (one focal length in pixels per
    image) is given, the error is first scaled to pixels so the threshold is in pixels and
    independent of image resolution and field of view.

    Returns exact count of individual observations rejected by the reprojection/cheirality mask.
    """
    if tracks.num_tracks == 0:
        return _empty_track_set(), np.zeros((0, 3), dtype=np.float64), 0

    pt_ids = tracks.track_ids_per_observation()
    imgs = tracks.image_indices
    feats = tracks.feature_indices

    cam_centers = -np.einsum("nji,nj->ni", cam_rotations, cam_translations)
    depth_floor = _scene_depth_floor(cam_centers, pt_positions)

    p_cam = np.einsum("kij,kj->ki", cam_rotations[imgs], pt_positions[pt_ids]) + cam_translations[imgs]
    in_front = np.all(np.isfinite(p_cam), axis=1) & (p_cam[:, 2] > depth_floor)
    safe_z = np.where(in_front, p_cam[:, 2], 1.0)
    proj_uv = p_cam[:, :2] / safe_z[:, None]

    target_uv = (
        target_norm_xy
        if target_norm_xy is not None
        else gather_per_image_features(undistorted_norm_xy, imgs, feats, cols=2)
    )
    err_sq = np.sum((proj_uv - target_uv) ** 2, axis=1)
    if image_focals is not None:
        err_sq = err_sq * np.asarray(image_focals, dtype=np.float64)[imgs] ** 2
    obs_keep = in_front & np.isfinite(err_sq) & (err_sq <= max_reprojection_error ** 2)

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
            if n_r <= 64:
                abs_dots = np.abs(r_p @ r_p.T)
                np.fill_diagonal(abs_dots, 1.0)
                if float(np.min(abs_dots)) <= cos_thresh:
                    track_keep[p] = True
            else:
                abs_d0 = np.abs(r_p[1:] @ r_p[0])
                pivots = np.argsort(abs_d0)[: min(16, n_r - 1)] + 1
                abs_dp = np.abs(r_p @ r_p[pivots].T)
                if float(np.min(abs_dp)) <= cos_thresh:
                    track_keep[p] = True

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
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form L2 midpoint ray triangulation for selected tracks.

    Minimizes sum_{k in O(p)} ||(I - d_k d_k^T) (X_p - c_{i_k})||_2^2 per track p.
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
    points, ok = _midpoint_from_rays(group_ids, selected.size, world_rays, cam_centers[imgs])
    pts[selected[ok]] = points[ok]
    valid[selected[ok]] = True
    return pts, valid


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
) -> tuple[TrackSet, np.ndarray]:
    """Recover observations and tracks that earlier filters rejected, using the refined model.

    Every observation of the original track ``pool`` is re-evaluated against the current poses
    and intrinsics (``pool_norm_xy`` holds the normalized undistorted keypoints of all pool
    observations). Surviving tracks keep their optimized point and regain every observation
    that now reprojects within ``max_error_px``. Tracks that were removed entirely are
    retriangulated from their pooled observations with a few inlier-refinement rounds and
    kept when at least ``min_num_view_per_track`` observations agree.
    """
    if pool.num_tracks == 0:
        return tracks, pt_positions
    imgs = pool.image_indices
    feats = pool.feature_indices
    pool_ids = pool.track_ids_per_observation()
    n_pool = pool.num_tracks

    obs_ok = registered_mask[imgs] & np.all(np.isfinite(pool_norm_xy), axis=1)
    focal = image_focals[imgs]
    rot = cam_rotations[imgs]
    trans = cam_translations[imgs]
    centers = cam_centers[imgs]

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

    rays_cam = np.column_stack([pool_norm_xy, np.ones(pool_norm_xy.shape[0])])
    rays_cam /= np.linalg.norm(rays_cam, axis=1, keepdims=True)
    world_rays = np.einsum("kji,kj->ki", rot, np.where(obs_ok[:, None], rays_cam, 0.0))

    def triangulate(weights: np.ndarray, track_mask: np.ndarray) -> None:
        sel = (weights > 1e-4) & track_mask[pool_ids]
        if not np.any(sel):
            return
        group_tracks, group_ids = np.unique(pool_ids[sel], return_inverse=True)
        new_points, ok = _midpoint_from_rays(
            group_ids, group_tracks.size, world_rays[sel], centers[sel], weights[sel],
        )
        points[group_tracks[ok]] = new_points[ok]
        has_point[group_tracks[ok]] = True

    def reprojection_error_px() -> np.ndarray:
        p_cam = np.einsum("kij,kj->ki", rot, points[pool_ids]) + trans
        front = np.isfinite(p_cam).all(axis=1) & (p_cam[:, 2] > 1e-9)
        safe_z = np.where(front, p_cam[:, 2], 1.0)
        err_px = np.linalg.norm(p_cam[:, :2] / safe_z[:, None] - pool_norm_xy, axis=1) * focal
        return np.where(obs_ok & has_point[pool_ids] & front, err_px, np.inf)

    # Robust (Cauchy weighted) midpoint refinement keeps a single outlier from dragging a
    # removed track's initial point away from its inliers.
    candidates = ~is_survivor
    weights = obs_ok.astype(np.float64)
    triangulate(weights, candidates)
    for _ in range(retriangulation_rounds):
        err_px = reprojection_error_px()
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
