# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Base compute pass for densifiers: shared pruning-mask, compaction and threshold scaling."""

from __future__ import annotations

import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass
from trainer.backend.memory.arena import ArenaCommitter
from trainer.backend.memory.buffers import (
    AdamResources,
    DensificationResources,
    EtaResources,
    PrimitiveStorage,
    SphericalHarmonicsResources,
)

_DISPATCH = "densify/densify_dispatch.slang"
_COMPACT = "densify/scatter_compact.slang"


class Densifier(ComputePass):
    """Shared count snapshots, indirect dispatch prep, prune-mask build, and in-place compaction."""

    KERNELS = {
        "snapshot_count": (_DISPATCH, "snapshotCount"),
        "prepare_dispatch": (_DISPATCH, "prepareDensifyArgs"),
        "build_prune_mask": ("densify/build_prune_mask.slang", "buildPruneMask"),
        "scatter_compact_gaussian": (_COMPACT, "scatterCompactGaussian"),
        "scatter_compact_adam": (_COMPACT, "scatterCompactAdam"),
        "scatter_compact_features": (_COMPACT, "scatterCompactFeatures"),
        "scatter_compact_adam_rest": (_COMPACT, "scatterCompactAdamRestPlanes"),
        "scatter_compact_eta_only": (_COMPACT, "scatterCompactEtaOnly"),
        "scatter_compact_probe_slot": (_COMPACT, "scatterCompactProbeSlot"),
    }

    def __init__(
        self,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        primitive: PrimitiveStorage,
        adam: AdamResources,
        resources: DensificationResources,
        eta: EtaResources | None,
        sh: SphericalHarmonicsResources | None,
        scan: PrefixScan,
        arena: ArenaCommitter,
        width: int,
        height: int,
        capacity: int,
        structure=None,
    ) -> None:
        super().__init__(commands, kernels)
        self._primitive = primitive
        self._adam = adam
        self._resources = resources
        self._eta = eta
        self._structure = structure
        self._sh = sh
        self._scan = scan
        self._arena = arena
        self._width = width
        self._height = height
        self._capacity = capacity

    def compact_mask(self, mask) -> None:
        """Compact a host-selected survivor mask after the last growth tick."""
        self._resources.valid_mask.storage.copy_from_numpy(mask)
        with self._commands.recording("prune_compact"):
            self._compact(carry_eta=False)

    def _grad_threshold_internal(self, grad_thresh: float) -> float:
        # The screen gradient sums an un-normalized per-pixel loss, so scale by W * H * channels.
        return grad_thresh * (self._width * self._height * 3.0)

    def _snapshot_count(self, src: spy.NDBuffer, dst: spy.NDBuffer) -> None:
        self._dispatch(
            self._k.snapshot_count, "densify_snapshot",
            thread_count=[1, 1, 1], src=src.storage, dst=dst.storage,
        )

    def _prepare_dispatch(self, count_buf: spy.NDBuffer) -> None:
        self._dispatch(
            self._k.prepare_dispatch, "densify_prepare_args",
            thread_count=[1, 1, 1],
            count_buf=count_buf.storage,
            dispatch_args=self._resources.dispatch_args.storage,
            max_splats=self._capacity,
        )

    def _build_prune_mask(self) -> None:
        r = self._resources
        self._dispatch(
            self._k.build_prune_mask, "build_prune_mask",
            thread_count=[self._capacity, 1, 1],
            action=r.actions.storage,
            valid_mask=r.valid_mask.storage,
            pre_count_buf=r.pre_count.storage,
            post_count_buf=r.post_count.storage,
            max_splats=self._capacity,
        )

    def _compact(self, *, carry_eta: bool = False) -> None:
        if carry_eta and self._eta is None:
            raise RuntimeError("carry_eta requires EtaResources")
        primitive, adam, r = self._primitive, self._adam, self._resources
        k, capacity = self._k, self._capacity
        live_count, scan_offsets = self._scan.resources.total, self._scan.resources.work
        self._scan.scan(capacity, r.valid_mask, total_buf=live_count)

        self._dispatch(k.scatter_compact_gaussian, "scatter_compact_gaussian",
            thread_count=[capacity, 1, 1],
            gaussians_in=primitive.values.storage,
            valid_mask=r.valid_mask.storage,
            scan=scan_offsets.storage,
            gaussians_out=self._arena.storage,
            max_splats=capacity)
        self._arena.commit(primitive.values, live_count)
        self._dispatch(k.scatter_compact_adam, "scatter_compact_adam",
            thread_count=[capacity, 1, 1],
            adam_state_in=adam.state.storage,
            valid_mask=r.valid_mask.storage,
            scan=scan_offsets.storage,
            adam_state_out=self._arena.storage,
            max_splats=capacity)
        self._arena.commit(adam.state, live_count)

        if carry_eta:
            assert self._eta is not None
            self._dispatch(k.scatter_compact_eta_only, "scatter_compact_eta_only",
                thread_count=[capacity, 1, 1],
                valid_mask=r.valid_mask.storage,
                scan=scan_offsets.storage,
                action=r.actions.storage,
                pre_count_buf=r.pre_count.storage,
                **self._eta.scatter_kwargs(),
                max_splats=capacity)
            if self._structure is not None and self._structure.probe_slot is not None:
                self._dispatch(k.scatter_compact_probe_slot, "scatter_compact_probe_slot",
                    thread_count=[capacity, 1, 1],
                    valid_mask=r.valid_mask.storage,
                    scan=scan_offsets.storage,
                    action=r.actions.storage,
                    pre_count_buf=r.pre_count.storage,
                    probe_slot_in=self._structure.probe_slot.storage,
                    probe_slot_out=self._structure.probe_slot_scratch.storage,
                    max_splats=capacity)

        if self._sh is not None:
            self._dispatch(k.scatter_compact_features, "scatter_compact_features",
                thread_count=[capacity, 1, 1],
                features_rest_in=self._sh.features_rest.storage,
                valid_mask=r.valid_mask.storage,
                scan=scan_offsets.storage,
                features_rest_out=self._arena.storage,
                rest_floats=self._sh.rest_floats,
                max_splats=capacity)
            self._arena.commit(self._sh.features_rest, live_count)
            self._arena.reorder_planes(
                self._sh.adam_rest, k.scatter_compact_adam_rest,
                "scatter_compact_adam_rest", self._sh.moment_planes, live_count,
                valid_mask=r.valid_mask.storage, scan=scan_offsets.storage)

        self._snapshot_count(live_count, primitive.active_count)
        if carry_eta:
            assert self._eta is not None
            # Eta keeps a dedicated scratch and swaps once the submit succeeded.
            self._commands.after_submit(self._eta.swap)
            if self._structure is not None and self._structure.probe_slot is not None:
                self._commands.after_submit(self._structure.swap_probe_slots)
