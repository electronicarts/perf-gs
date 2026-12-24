# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Slang GPU Global Rotation Averaging (MST init + L1-ADMM + Geman-McClure IRLS).

First-principles formulation and parameter rationale:
- Let R_i in SO(3) denote world-to-camera rotations and R_{12} the relative rotation from
  view i_1 to view i_2 (R_2 ~= R_{12} * R_1). Under right perturbations R_i <- R_i * Exp(-dw_i),
  first-order BCH linearization of the geodesic residual yields:
      Log(R_2^T * R_{12} * R_1) + (dw_2 - dw_1) ~= 0  <=>  (A * dw)_e - b_e ~= 0,
  where A is the directed graph signed-incidence matrix ((A * dw)_e = dw_{i_2} - dw_{i_1})
  and b_e = -Log(R_2^T * R_{12} * R_1).
- Because A acts identically on each Cartesian axis of R^3, the weighted normal matrix
  L = A^T W A + w_anchor * e_root e_root^T + reg * I reduces to a single scalar weighted
  Graph Laplacian inverted across all 3 tangent coordinates simultaneously via Jacobi-PCG.
- Stage 1 (L1-ADMM) suppresses gross relative-rotation outliers from a Kruskal maximum-support
  spanning tree initialization using penalty parameter admm_rho = 2.0 and primal/dual residual
  stopping checks. Stage 2 refines the consensus estimate under Geman-McClure M-estimation
  with 5.0-degree scale parameter weighted by normalized edge confidence priors.
"""

from __future__ import annotations

import contextlib
from collections import deque
from dataclasses import dataclass
from threading import Event

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.buffers import _DEFAULT_BUFFER_USAGE, _make_labeled_ndbuffer
from trainer.backend.sfm.buffers import (
    GP_MAX_REDUCE_BLOCKS,
    MAX_CSR_ELEMENTS,
    linear_thread_count_256,
    reduction_block_count,
    unpack_float4_vec3,
    workgroup_thread_count_256,
)
from trainer.backend.sfm.bundle_adjustment import quat_wxyz_to_rotmat, rotmat_to_quat_wxyz
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.global_positioning import (
    _require_finite_array,
    _validate_index_array,
    _validate_rotations_so3,
)


@dataclass(frozen=True)
class RotationAveragingConfig:
    """Hyperparameters for GPU L1-ADMM + Geman-McClure IRLS rotation averaging."""

    l1_outer_iterations: int = 5
    admm_inner_iterations: int = 15
    admm_rho: float = 2.0
    irls_iterations: int = 20
    gm_sigma_deg: float = 5.0
    step_tolerance_rad: float = 1e-4
    pcg_tolerance: float = 1e-5
    pcg_max_iterations: int = 128
    pcg_check_interval: int = 16
    anchor_weight: float = 1.0
    reg_floor: float = 1e-6
    admm_primal_dual_tol: float = 1e-3

    def __post_init__(self) -> None:
        if self.l1_outer_iterations < 0 or self.admm_inner_iterations < 1:
            raise ValueError("invalid L1/ADMM iteration counts")
        if self.irls_iterations < 0:
            raise ValueError("irls_iterations must be >= 0")
        if self.admm_rho <= 0.0 or not np.isfinite(self.admm_rho):
            raise ValueError("admm_rho must be finite and > 0")
        if self.gm_sigma_deg <= 0.0 or not np.isfinite(self.gm_sigma_deg):
            raise ValueError("gm_sigma_deg must be finite and > 0")
        if self.step_tolerance_rad <= 0.0 or not np.isfinite(self.step_tolerance_rad):
            raise ValueError("step_tolerance_rad must be finite and > 0")
        if (
            self.pcg_tolerance <= 0.0
            or not np.isfinite(self.pcg_tolerance)
            or self.pcg_max_iterations < 1
            or self.pcg_check_interval < 1
        ):
            raise ValueError("invalid PCG configuration")
        if (
            self.anchor_weight <= 0.0
            or not np.isfinite(self.anchor_weight)
            or self.reg_floor <= 0.0
            or not np.isfinite(self.reg_floor)
        ):
            raise ValueError("anchor_weight and reg_floor must be finite and > 0")
        if self.admm_primal_dual_tol <= 0.0 or not np.isfinite(self.admm_primal_dual_tol):
            raise ValueError("admm_primal_dual_tol must be finite and > 0")


@dataclass
class RotationAveragingBuffers:
    """GPU resource owner for Global Rotation Averaging."""

    num_views: int
    num_edges: int
    adj_offsets: spy.NDBuffer
    adj_entries: spy.NDBuffer
    edge_pairs: spy.NDBuffer
    edge_rel_q: spy.NDBuffer
    edge_prior_weights: spy.NDBuffer
    view_q: spy.NDBuffer
    edge_b: spy.NDBuffer
    edge_weights: spy.NDBuffer
    edge_z: spy.NDBuffer
    edge_u: spy.NDBuffer
    view_diag_inv: spy.NDBuffer
    pcg_x: spy.NDBuffer
    pcg_r: spy.NDBuffer
    pcg_z: spy.NDBuffer
    pcg_p: spy.NDBuffer
    pcg_q: spy.NDBuffer
    dot_partials: spy.NDBuffer
    pcg_scalars: spy.NDBuffer


@dataclass
class RotationAveragingResult:
    """Optimized world-to-camera SO(3) rotations and active connected-component mask."""

    cam_rotations: np.ndarray
    cam_quats: np.ndarray
    registered_mask: np.ndarray
    root_view: int
    l1_steps: int
    irls_steps: int
    pcg_iterations: int
    converged: bool = True
    termination_reason: str = "converged"
    had_pcg_breakdown: bool = False
    initial_median_error_deg: float = 0.0
    final_median_error_deg: float = 0.0
    pcg_dispatched_iterations: int = 0


def allocate_rotation_averaging_buffers(
    device: spy.Device,
    num_views: int,
    num_edges: int,
) -> RotationAveragingBuffers:
    """Allocate GPU buffers for a view graph with ``num_views`` nodes and ``num_edges`` pairs."""
    if num_views < 1 or num_edges < 1:
        raise ValueError("num_views and num_edges must be >= 1")
    if num_views >= MAX_CSR_ELEMENTS or (2 * num_edges) >= MAX_CSR_ELEMENTS:
        raise ValueError(
            f"view/edge counts ({num_views}, {num_edges}) exceed uint32 CSR capacity"
        )

    def alloc(label: str, dtype: str, count: int) -> spy.NDBuffer:
        return _make_labeled_ndbuffer(
            device, dtype, (count,), f"sfm.ra.{label}", _DEFAULT_BUFFER_USAGE
        )

    return RotationAveragingBuffers(
        num_views=num_views,
        num_edges=num_edges,
        adj_offsets=alloc("adj_offsets", "uint", num_views + 1),
        adj_entries=alloc("adj_entries", "uint4", 2 * num_edges),
        edge_pairs=alloc("edge_pairs", "uint4", num_edges),
        edge_rel_q=alloc("edge_rel_q", "float4", num_edges),
        edge_prior_weights=alloc("edge_prior_weights", "float", num_edges),
        view_q=alloc("view_q", "float4", num_views),
        edge_b=alloc("edge_b", "float4", num_edges),
        edge_weights=alloc("edge_weights", "float", num_edges),
        edge_z=alloc("edge_z", "float4", num_edges),
        edge_u=alloc("edge_u", "float4", num_edges),
        view_diag_inv=alloc("view_diag_inv", "float2", num_views),
        pcg_x=alloc("pcg_x", "float4", num_views),
        pcg_r=alloc("pcg_r", "float4", num_views),
        pcg_z=alloc("pcg_z", "float4", num_views),
        pcg_p=alloc("pcg_p", "float4", num_views),
        pcg_q=alloc("pcg_q", "float4", num_views),
        dot_partials=alloc("dot_partials", "float", GP_MAX_REDUCE_BLOCKS),
        pcg_scalars=alloc("pcg_scalars", "float", 8),
    )


def _validate_edge_indices(indices, name: str, num_views: int) -> np.ndarray:
    if num_views == 1:
        raw = np.asarray(indices)
        if raw.ndim == 1 and raw.size == 0:
            if not np.issubdtype(raw.dtype, np.integer):
                raise ValueError(f"{name} must have an integer dtype, got {raw.dtype}")
            return raw.astype(np.int64, copy=False)
    return _validate_index_array(indices, name, num_views)


def maximum_spanning_tree_rotations(
    num_views: int,
    pair_i1: np.ndarray,
    pair_i2: np.ndarray,
    rel_rotations: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Initialize world2cam rotations via Kruskal Maximum Spanning Tree from highest-degree root."""
    if num_views < 1:
        raise ValueError("num_views must be >= 1")
    i1 = _validate_edge_indices(pair_i1, "pair_i1", num_views)
    i2 = _validate_edge_indices(pair_i2, "pair_i2", num_views)
    if i1.shape != i2.shape:
        raise ValueError("pair_i1 and pair_i2 must have matching shape")
    num_edges = int(i1.shape[0])
    if num_edges == 0:
        rots_empty = np.asarray(rel_rotations, dtype=np.float64)
        if rots_empty.shape != (0, 3, 3):
            raise ValueError(f"rel_rotations shape {rots_empty.shape} != (0, 3, 3)")
        if weights is not None:
            w_empty = np.asarray(weights, dtype=np.float64)
            if w_empty.shape != (0,):
                raise ValueError(f"weights shape {w_empty.shape} != (0,)")
        return np.eye(3, dtype=np.float64)[None, :, :], np.ones(num_views, dtype=bool), 0

    rots = _require_finite_array(rel_rotations, "rel_rotations", np.float64)
    if rots.shape != (num_edges, 3, 3):
        raise ValueError(f"rel_rotations shape {rots.shape} != ({num_edges}, 3, 3)")
    _validate_rotations_so3(rots)

    if weights is None:
        w = np.ones(num_edges, dtype=np.float64)
    else:
        w = _require_finite_array(weights, "weights", np.float64)
        if w.shape != (num_edges,):
            raise ValueError(f"weights shape {w.shape} != ({num_edges},)")
        if np.any(w < 0.0):
            raise ValueError("weights must be non-negative")

    # Kruskal MST in descending weight order (ties broken deterministically by edge index).
    order = np.lexsort((np.arange(num_edges), -w))
    parent = list(range(num_views))
    rank = [0] * num_views

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree_adj: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(num_views)]
    degrees = np.zeros(num_views, dtype=np.int64)
    for e in range(num_edges):
        u, v = int(i1[e]), int(i2[e])
        if u != v:
            degrees[u] += 1
            degrees[v] += 1

    for e in order:
        u, v = int(i1[e]), int(i2[e])
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        if rank[ru] < rank[rv]:
            ru, rv = rv, ru
        parent[rv] = ru
        if rank[ru] == rank[rv]:
            rank[ru] += 1
        r_uv = rots[e]
        tree_adj[u].append((v, r_uv))
        tree_adj[v].append((u, r_uv.T))

    # Pick largest connected component and its highest-degree vertex as root.
    comp_members: dict[int, list[int]] = {}
    for node in range(num_views):
        if degrees[node] > 0 or num_views == 1:
            comp_members.setdefault(find(node), []).append(node)
    if not comp_members:
        init_r = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], num_views, axis=0)
        mask = np.zeros(num_views, dtype=bool)
        mask[0] = True
        return init_r, mask, 0

    largest_comp = max(comp_members.values(), key=lambda nodes: (len(nodes), -nodes[0]))
    root = max(largest_comp, key=lambda n: (int(degrees[n]), -n))

    init_rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], num_views, axis=0)
    visited = np.zeros(num_views, dtype=bool)
    visited[root] = True
    queue: deque[int] = deque([root])
    while queue:
        curr = queue.popleft()
        r_curr = init_rots[curr]
        for nxt, r_step in tree_adj[curr]:
            if not visited[nxt]:
                visited[nxt] = True
                init_rots[nxt] = r_step @ r_curr
                queue.append(nxt)

    return init_rots, visited, int(root)


def build_view_edge_csr(
    num_views: int,
    pair_i1: np.ndarray,
    pair_i2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic CSR adjacency mapping each view to incident (edge_idx, neighbor, is_i2, 0)."""
    num_edges = int(pair_i1.shape[0])
    edge_ids = np.arange(num_edges, dtype=np.uint32)
    src_views = np.concatenate([pair_i1, pair_i2]).astype(np.uint32)
    dst_views = np.concatenate([pair_i2, pair_i1]).astype(np.uint32)
    all_edges = np.concatenate([edge_ids, edge_ids])
    is_i2 = np.concatenate(
        [np.zeros(num_edges, dtype=np.uint32), np.ones(num_edges, dtype=np.uint32)]
    )

    order = np.lexsort((all_edges, src_views))
    counts = np.bincount(src_views, minlength=num_views).astype(np.uint32)
    offsets = np.empty(num_views + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.uint32, out=offsets[1:])

    entries = np.zeros((2 * num_edges, 4), dtype=np.uint32)
    entries[:, 0] = all_edges[order]
    entries[:, 1] = dst_views[order]
    entries[:, 2] = is_i2[order]
    return offsets, entries


def compute_relative_rotation_errors_deg(
    cam_rotations: np.ndarray,
    pair_i1: np.ndarray,
    pair_i2: np.ndarray,
    rel_rotations: np.ndarray,
) -> np.ndarray:
    """Geodesic angular error ||log(R_2^T * R_12 * R_1)|| in degrees for each edge."""
    r1 = cam_rotations[pair_i1]
    r2 = cam_rotations[pair_i2]
    r_err = np.einsum("nji,njk,nkl->nil", r2, rel_rotations, r1)
    traces = r_err[:, 0, 0] + r_err[:, 1, 1] + r_err[:, 2, 2]
    cos_theta = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


class RotationAverager(ComputePass):
    """GPU L1-ADMM + Geman-McClure IRLS Global Rotation Averaging pass."""

    KERNELS = {
        "compute_residuals": ("sfm/rotation_averaging.slang", "raComputeEdgeResiduals"),
        "assemble_laplacian": ("sfm/rotation_averaging.slang", "raAssembleLaplacian"),
        "pcg_matvec": ("sfm/rotation_averaging.slang", "raPcgMatVec"),
        "pcg_dot_blocks": ("sfm/rotation_averaging.slang", "raPcgDotBlocks"),
        "pcg_reduce_scalar": ("sfm/rotation_averaging.slang", "raPcgReduceScalar"),
        "pcg_update_xrz": ("sfm/rotation_averaging.slang", "raPcgUpdateXRZ"),
        "pcg_update_p": ("sfm/rotation_averaging.slang", "raPcgUpdateP"),
        "admm_update_zu": ("sfm/rotation_averaging.slang", "raAdmmUpdateZU"),
        "apply_rot_update": ("sfm/rotation_averaging.slang", "raApplyRotationUpdate"),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        config: RotationAveragingConfig | None = None,
    ) -> None:
        super().__init__(commands, kernels)
        self._kernels_lib = kernels
        self.config = config if config is not None else RotationAveragingConfig()

    @classmethod
    def create(
        cls,
        device: spy.Device,
        config: RotationAveragingConfig | None = None,
        *,
        gpu_lock: contextlib.AbstractContextManager | None = None,
    ) -> RotationAverager:
        runtime = GpuRuntime(device, gpu_lock=gpu_lock)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device)
        return cls(commands, kernels, config=config)

    def _submit_and_wait(self, label: str, fn) -> None:
        with self._commands.recording(label):
            fn()
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)

    def _read_pcg_rz(self, buffers: RotationAveragingBuffers) -> tuple[float, float]:
        rz, rz0, _, _ = self._read_pcg_state(buffers)
        return rz, rz0

    def _read_pcg_state(self, buffers: RotationAveragingBuffers) -> tuple[float, float, int, int]:
        with self._commands.runtime.gpu_lock:
            vals = np.frombuffer(buffers.pcg_scalars.to_numpy().tobytes(), dtype=np.float32)
        status = int(round(float(vals[5]))) if np.isfinite(vals[5]) else 2
        return float(vals[0]), float(vals[1]), status, int(vals[6])

    def _record_assemble_and_pcg_init(
        self,
        buffers: RotationAveragingBuffers,
        params: dict,
        dot_blocks: int,
        tol_sq: float,
    ) -> None:
        self._dispatch(
            self._k.assemble_laplacian,
            "ra_assemble_laplacian",
            thread_count=workgroup_thread_count_256(buffers.num_views),
            adj_offsets=buffers.adj_offsets.storage,
            adj_entries=buffers.adj_entries.storage,
            edge_b=buffers.edge_b.storage,
            edge_weights=buffers.edge_weights.storage,
            edge_z=buffers.edge_z.storage,
            edge_u=buffers.edge_u.storage,
            view_diag_inv=buffers.view_diag_inv.storage,
            pcg_x=buffers.pcg_x.storage,
            pcg_r=buffers.pcg_r.storage,
            pcg_z=buffers.pcg_z.storage,
            pcg_p=buffers.pcg_p.storage,
            params=params,
        )
        self._dispatch(
            self._k.pcg_dot_blocks,
            "ra_pcg_init_rz_blocks",
            thread_count=[dot_blocks * 256, 1, 1],
            vec_a=buffers.pcg_r.storage,
            vec_b=buffers.pcg_z.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=-1.0,
            dot_partials=buffers.dot_partials.storage,
            num_views=buffers.num_views,
            num_blocks=dot_blocks,
        )
        self._dispatch(
            self._k.pcg_reduce_scalar,
            "ra_pcg_init_rz_reduce",
            thread_count=[256, 1, 1],
            dot_partials=buffers.dot_partials.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            num_blocks=dot_blocks,
            mode=0,
            tol_sq=tol_sq,
        )

    def _record_pcg_step(
        self,
        buffers: RotationAveragingBuffers,
        dot_blocks: int,
        tol_sq: float,
    ) -> None:
        view_threads = linear_thread_count_256(buffers.num_views)
        self._dispatch(
            self._k.pcg_matvec,
            "ra_pcg_matvec",
            thread_count=workgroup_thread_count_256(buffers.num_views),
            adj_offsets=buffers.adj_offsets.storage,
            adj_entries=buffers.adj_entries.storage,
            edge_weights=buffers.edge_weights.storage,
            view_diag_inv=buffers.view_diag_inv.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            pcg_p=buffers.pcg_p.storage,
            pcg_q=buffers.pcg_q.storage,
            num_views=buffers.num_views,
        )
        self._dispatch(
            self._k.pcg_dot_blocks,
            "ra_pcg_pq_blocks",
            thread_count=[dot_blocks * 256, 1, 1],
            vec_a=buffers.pcg_p.storage,
            vec_b=buffers.pcg_q.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            dot_partials=buffers.dot_partials.storage,
            num_views=buffers.num_views,
            num_blocks=dot_blocks,
        )
        self._dispatch(
            self._k.pcg_reduce_scalar,
            "ra_pcg_alpha",
            thread_count=[256, 1, 1],
            dot_partials=buffers.dot_partials.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            num_blocks=dot_blocks,
            mode=1,
            tol_sq=tol_sq,
        )
        self._dispatch(
            self._k.pcg_update_xrz,
            "ra_pcg_update_xrz",
            thread_count=view_threads,
            view_diag_inv=buffers.view_diag_inv.storage,
            pcg_p=buffers.pcg_p.storage,
            pcg_q=buffers.pcg_q.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            pcg_x=buffers.pcg_x.storage,
            pcg_r=buffers.pcg_r.storage,
            pcg_z=buffers.pcg_z.storage,
            num_views=buffers.num_views,
        )
        self._dispatch(
            self._k.pcg_dot_blocks,
            "ra_pcg_rz_blocks",
            thread_count=[dot_blocks * 256, 1, 1],
            vec_a=buffers.pcg_r.storage,
            vec_b=buffers.pcg_z.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            tol_sq=tol_sq,
            dot_partials=buffers.dot_partials.storage,
            num_views=buffers.num_views,
            num_blocks=dot_blocks,
        )
        self._dispatch(
            self._k.pcg_reduce_scalar,
            "ra_pcg_beta",
            thread_count=[256, 1, 1],
            dot_partials=buffers.dot_partials.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            num_blocks=dot_blocks,
            mode=2,
            tol_sq=tol_sq,
        )
        self._dispatch(
            self._k.pcg_update_p,
            "ra_pcg_update_p",
            thread_count=view_threads,
            pcg_z=buffers.pcg_z.storage,
            pcg_scalars=buffers.pcg_scalars.storage,
            pcg_p=buffers.pcg_p.storage,
            num_views=buffers.num_views,
            tol_sq=tol_sq,
        )

    def _solve_laplacian_pcg(
        self,
        buffers: RotationAveragingBuffers,
        params: dict,
        dot_blocks: int,
        tol_sq: float,
        cancel_event: Event | None,
    ) -> tuple[int, int, int]:
        self._submit_and_wait(
            "ra_assemble",
            lambda: self._record_assemble_and_pcg_init(buffers, params, dot_blocks, tol_sq),
        )
        rz, rz0, status, steps = self._read_pcg_state(buffers)
        if status != 0:
            return 0, 0, status
        if rz0 <= 1e-30 or rz <= tol_sq * rz0:
            return 0, 0, 0

        cfg = self.config
        done = 0
        while done < cfg.pcg_max_iterations:
            check_cancelled(cancel_event)
            batch_iters = min(cfg.pcg_check_interval, cfg.pcg_max_iterations - done)

            def record_batch() -> None:
                with self._marker_group("ra_pcg_batch"):
                    for _ in range(batch_iters):
                        self._record_pcg_step(buffers, dot_blocks, tol_sq)

            self._submit_and_wait("ra_pcg", record_batch)
            done += batch_iters
            rz, rz0, status, steps = self._read_pcg_state(buffers)
            if not np.isfinite(rz):
                return steps, done, 2
            if status != 0 or rz <= 1e-30 or rz <= tol_sq * rz0:
                break
        return steps, done, status

    def solve(
        self,
        *,
        num_views: int,
        pair_i1: np.ndarray,
        pair_i2: np.ndarray,
        rel_rotations: np.ndarray,
        pair_weights: np.ndarray | None = None,
        init_rotations: np.ndarray | None = None,
        cancel_event: Event | None = None,
    ) -> RotationAveragingResult:
        """Estimate global world2cam rotations via MST + GPU L1-ADMM + Geman-McClure IRLS."""
        check_cancelled(cancel_event)
        if num_views < 1:
            raise ValueError("num_views must be >= 1")
        i1 = _validate_edge_indices(pair_i1, "pair_i1", num_views)
        i2 = _validate_edge_indices(pair_i2, "pair_i2", num_views)
        if i1.shape != i2.shape:
            raise ValueError("pair_i1 and pair_i2 must have matching shape")

        mst_rots, reg_mask, root = maximum_spanning_tree_rotations(
            num_views, i1, i2, rel_rotations, weights=pair_weights
        )
        if init_rotations is not None:
            init_r = _require_finite_array(init_rotations, "init_rotations", np.float64)
            if init_r.shape != (num_views, 3, 3):
                raise ValueError(f"init_rotations shape {init_r.shape} != ({num_views}, 3, 3)")
            _validate_rotations_so3(init_r)
            start_rots = init_r.copy()
        else:
            start_rots = mst_rots

        # Filter to edges inside the active connected component.
        active_edge_mask = reg_mask[i1] & reg_mask[i2] & (i1 != i2)
        if not np.any(active_edge_mask):
            quats = rotmat_to_quat_wxyz(start_rots)
            return RotationAveragingResult(
                cam_rotations=start_rots,
                cam_quats=quats,
                registered_mask=reg_mask,
                root_view=root,
                l1_steps=0,
                irls_steps=0,
                pcg_iterations=0,
                converged=True,
                termination_reason="no_op_already_optimal",
            )

        act_i1 = i1[active_edge_mask].astype(np.uint32)
        act_i2 = i2[active_edge_mask].astype(np.uint32)
        act_rel_rots = np.asarray(rel_rotations, dtype=np.float64)[active_edge_mask]
        act_rel_q = rotmat_to_quat_wxyz(act_rel_rots)
        act_num_edges = int(act_i1.shape[0])

        if pair_weights is None:
            prior_w = np.ones(act_num_edges, dtype=np.float32)
        else:
            raw_pw = np.asarray(pair_weights, dtype=np.float64)[active_edge_mask]
            pos_pw = raw_pw[raw_pw > 0.0]
            med_pw = float(np.median(pos_pw)) if pos_pw.size > 0 else 1.0
            norm_pw = np.clip(raw_pw / max(med_pw, 1e-12), 0.05, 20.0)
            prior_w = np.ascontiguousarray(norm_pw, dtype=np.float32)

        init_errs = compute_relative_rotation_errors_deg(start_rots, act_i1, act_i2, act_rel_rots)
        init_med_deg = float(np.median(init_errs))

        adj_offsets, adj_entries = build_view_edge_csr(num_views, act_i1, act_i2)
        edge_pairs = np.zeros((act_num_edges, 4), dtype=np.uint32)
        edge_pairs[:, 0] = act_i1
        edge_pairs[:, 1] = act_i2

        init_quats = rotmat_to_quat_wxyz(start_rots)
        with self._commands.runtime.gpu_lock:
            buffers = allocate_rotation_averaging_buffers(
                self._kernels_lib.device, num_views, act_num_edges
            )
            buffers.adj_offsets.copy_from_numpy(adj_offsets)
            buffers.adj_entries.copy_from_numpy(adj_entries.reshape(-1))
            buffers.edge_pairs.copy_from_numpy(edge_pairs.reshape(-1))
            buffers.edge_rel_q.copy_from_numpy(
                np.ascontiguousarray(act_rel_q, dtype=np.float32).reshape(-1)
            )
            buffers.edge_prior_weights.copy_from_numpy(prior_w)
            buffers.view_q.copy_from_numpy(
                np.ascontiguousarray(init_quats, dtype=np.float32).reshape(-1)
            )

        cfg = self.config
        gm_sigma_rad = float(np.deg2rad(cfg.gm_sigma_deg))
        dot_blocks = reduction_block_count(num_views)
        tol_sq = float(cfg.pcg_tolerance ** 2)
        edge_threads = linear_thread_count_256(act_num_edges)
        view_threads = linear_thread_count_256(num_views)

        params = {
            "num_views": int(num_views),
            "num_edges": int(act_num_edges),
            "fixed_view": int(root),
            "mode": 0,
            "admm_rho": float(cfg.admm_rho),
            "gm_sigma": gm_sigma_rad,
            "anchor_weight": float(cfg.anchor_weight),
            "reg_floor": float(cfg.reg_floor),
        }

        total_pcg = 0
        total_dispatched_iters = 0
        had_pcg_breakdown = False
        l1_done = 0
        # Stage 1: L1-ADMM outer tangent relinearizations with primal/dual inner check.
        params["mode"] = 0
        for _ in range(cfg.l1_outer_iterations):
            check_cancelled(cancel_event)
            l1_done += 1
            self._submit_and_wait(
                "ra_l1_residuals",
                lambda: self._dispatch(
                    self._k.compute_residuals,
                    "ra_compute_residuals",
                    thread_count=edge_threads,
                    edge_pairs=buffers.edge_pairs.storage,
                    edge_rel_q=buffers.edge_rel_q.storage,
                    edge_prior_weights=buffers.edge_prior_weights.storage,
                    view_q=buffers.view_q.storage,
                    edge_b=buffers.edge_b.storage,
                    edge_weights=buffers.edge_weights.storage,
                    edge_z=buffers.edge_z.storage,
                    edge_u=buffers.edge_u.storage,
                    params=params,
                ),
            )
            admm_converged = False
            for inner_idx in range(cfg.admm_inner_iterations):
                check_cancelled(cancel_event)
                p_it, dispatched_iters, p_st = self._solve_laplacian_pcg(
                    buffers, params, dot_blocks, tol_sq, cancel_event
                )
                total_pcg += p_it
                total_dispatched_iters += dispatched_iters
                if p_st != 0:
                    had_pcg_breakdown = True
                    break
                self._submit_and_wait(
                    "ra_admm_zu",
                    lambda: self._dispatch(
                        self._k.admm_update_zu,
                        "ra_admm_zu",
                        thread_count=edge_threads,
                        edge_pairs=buffers.edge_pairs.storage,
                        edge_b=buffers.edge_b.storage,
                        edge_prior_weights=buffers.edge_prior_weights.storage,
                        pcg_x=buffers.pcg_x.storage,
                        edge_z=buffers.edge_z.storage,
                        edge_u=buffers.edge_u.storage,
                        params=params,
                    ),
                )
                if (inner_idx + 1) % 5 == 0 or inner_idx + 1 == cfg.admm_inner_iterations:
                    with self._commands.runtime.gpu_lock:
                        z_raw = np.asarray(
                            buffers.edge_z.to_numpy(), dtype=np.float32
                        ).ravel()[: act_num_edges * 4].reshape(act_num_edges, 4)
                        u_raw = np.asarray(
                            buffers.edge_u.to_numpy(), dtype=np.float32
                        ).ravel()[: act_num_edges * 4].reshape(act_num_edges, 4)
                    primal_rms = float(np.sqrt(np.mean(z_raw[:, 3].astype(np.float64) ** 2)))
                    dual_rms = float(np.sqrt(np.mean(u_raw[:, 3].astype(np.float64) ** 2)))
                    if max(primal_rms, dual_rms) < cfg.admm_primal_dual_tol:
                        admm_converged = True
                        break

            if p_st != 0:
                break
            with self._commands.runtime.gpu_lock:
                step_vec = unpack_float4_vec3(buffers.pcg_x, num_views)
            if not np.all(np.isfinite(step_vec)):
                had_pcg_breakdown = True
                break
            max_l1_step = float(np.max(np.linalg.norm(step_vec[reg_mask], axis=1))) if np.any(reg_mask) else 0.0
            l1_scale = min(1.0, 0.5 / max(max_l1_step, 1e-12)) if max_l1_step > 0.5 else 1.0
            self._submit_and_wait(
                "ra_l1_apply",
                lambda s=l1_scale: self._dispatch(
                    self._k.apply_rot_update,
                    "ra_apply_rot",
                    thread_count=view_threads,
                    pcg_x=buffers.pcg_x.storage,
                    view_q=buffers.view_q.storage,
                    num_views=num_views,
                    step_scale=float(s),
                ),
            )
            rms_step = l1_scale * float(np.sqrt(np.mean(np.sum(step_vec[reg_mask] ** 2, axis=1))))
            if admm_converged and rms_step < cfg.step_tolerance_rad:
                break

        # Stage 2: Geman-McClure IRLS refinement.
        params["mode"] = 1
        irls_done = 0
        irls_converged = cfg.irls_iterations == 0
        for _ in range(cfg.irls_iterations):
            check_cancelled(cancel_event)
            irls_done += 1
            self._submit_and_wait(
                "ra_irls_residuals",
                lambda: self._dispatch(
                    self._k.compute_residuals,
                    "ra_compute_residuals",
                    thread_count=edge_threads,
                    edge_pairs=buffers.edge_pairs.storage,
                    edge_rel_q=buffers.edge_rel_q.storage,
                    edge_prior_weights=buffers.edge_prior_weights.storage,
                    view_q=buffers.view_q.storage,
                    edge_b=buffers.edge_b.storage,
                    edge_weights=buffers.edge_weights.storage,
                    edge_z=buffers.edge_z.storage,
                    edge_u=buffers.edge_u.storage,
                    params=params,
                ),
            )
            p_it, dispatched_iters, p_st = self._solve_laplacian_pcg(
                buffers, params, dot_blocks, tol_sq, cancel_event
            )
            total_pcg += p_it
            total_dispatched_iters += dispatched_iters
            if p_st != 0:
                had_pcg_breakdown = True
                break
            with self._commands.runtime.gpu_lock:
                step_vec = unpack_float4_vec3(buffers.pcg_x, num_views)
            if not np.all(np.isfinite(step_vec)):
                had_pcg_breakdown = True
                break
            max_step = float(np.max(np.linalg.norm(step_vec[reg_mask], axis=1))) if np.any(reg_mask) else 0.0
            step_scale = min(1.0, 0.5 / max(max_step, 1e-12)) if max_step > 0.5 else 1.0
            self._submit_and_wait(
                "ra_irls_apply",
                lambda s=step_scale: self._dispatch(
                    self._k.apply_rot_update,
                    "ra_apply_rot",
                    thread_count=view_threads,
                    pcg_x=buffers.pcg_x.storage,
                    view_q=buffers.view_q.storage,
                    num_views=num_views,
                    step_scale=float(s),
                ),
            )
            if max_step * step_scale < cfg.step_tolerance_rad:
                irls_converged = True
                break

        with self._commands.runtime.gpu_lock:
            raw_q = np.frombuffer(buffers.view_q.to_numpy().tobytes(), dtype=np.float32)
        out_quats = raw_q[: num_views * 4].reshape(num_views, 4).astype(np.float64)
        out_quats /= np.linalg.norm(out_quats, axis=1, keepdims=True)
        neg_w = out_quats[:, 0] < 0.0
        out_quats[neg_w] = -out_quats[neg_w]
        out_rots = quat_wxyz_to_rotmat(out_quats)

        final_errs = compute_relative_rotation_errors_deg(out_rots, act_i1, act_i2, act_rel_rots)
        final_med_deg = float(np.median(final_errs))
        term_reason = (
            "converged"
            if irls_converged
            else ("pcg_breakdown" if had_pcg_breakdown else "max_iters")
        )

        return RotationAveragingResult(
            cam_rotations=out_rots,
            cam_quats=out_quats,
            registered_mask=reg_mask,
            root_view=root,
            l1_steps=l1_done,
            irls_steps=irls_done,
            pcg_iterations=total_pcg,
            pcg_dispatched_iterations=total_dispatched_iters,
            converged=irls_converged,
            termination_reason=term_reason,
            had_pcg_breakdown=had_pcg_breakdown,
            initial_median_error_deg=init_med_deg,
            final_median_error_deg=final_med_deg,
        )
