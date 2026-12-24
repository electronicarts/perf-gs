# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Structure-aware densification (SAD-GS, arXiv 2604.28016): per-view eta samples accumulate
per splat, and a densify tick splits splats whose views agree they under-resolve the image."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan, RadixSort
from trainer.backend.compute.execution import PROBE_CELLS
from trainer.backend.compute.fixed_point import ETA_FIXED_SCALE, fixed_point_format
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.densify.densifier import Densifier
from trainer.backend.densify.opacity import OpacityReset
from trainer.backend.memory.arena import ArenaCommitter
from trainer.backend.memory.buffers import (
    AdamResources,
    DensificationResources,
    EtaResources,
    GradientResources,
    PrimitiveStorage,
    RasterResources,
    SphericalHarmonicsResources,
    StructureSplitResources,
)
from trainer.config.config import StructureConfig

_DISPATCH = "densify/densify_dispatch.slang"
_SCORE = "densify/score_structure_aware.slang"
_SPLIT = "densify/split_anisotropic.slang"
_RANK = "densify/rank_families.slang"


class StructureDensifier(Densifier):
    KERNELS = {
        "score": (_SCORE, "scoreStructureAware"),
        "clear_scores": (_SCORE, "clearStructureScores"),
        "clear_uint": ("optimizers/grad_utils.slang", "clearUintBuffer"),
        "prepare_split": (_DISPATCH, "prepareStructureSplitArgs"),
        "decide_actions": ("densify/decide_actions_structure.slang", "decideActionsStructure"),
        "rank_families": (_RANK, "rankFamilies"),
        "choose_cutoff": (_RANK, "chooseCutoff"),
        "split": (_SPLIT, "splitAnisotropic"),
        "split_sh": (_SPLIT, "splitAnisotropicSH"),
    }
    PROBE_KERNELS = {
        "init_probe_slots": (_SCORE, "initProbeSlots"),
        "clear_probe_buffers": (_SCORE, "clearProbeBuffers"),
        "score_probes": (_SCORE, "scoreStructureAwareProbes"),
        "decide_actions_probes": ("densify/decide_actions_structure.slang", "decideActionsStructureProbes"),
        "split_probes": (_SPLIT, "splitAnisotropicProbes"),
        "split_sh_probes": (_SPLIT, "splitAnisotropicSHProbes"),
    }

    def __init__(self, commands: CommandRecorder, kernels: KernelLibrary, *,
                 primitive: PrimitiveStorage, adam: AdamResources,
                 resources: DensificationResources, eta: EtaResources,
                 split: StructureSplitResources, gradients: GradientResources,
                 raster: RasterResources, sh: SphericalHarmonicsResources | None,
                 scan: PrefixScan, arena: ArenaCommitter, opacity: OpacityReset,
                 width: int, height: int, capacity: int,
                 optimizer_beta2: float = 0.999) -> None:
        self._has_probes = split.probe_slot is not None
        if self._has_probes:
            self._probe_k = kernels.load(self.PROBE_KERNELS)
        else:
            self._probe_k = None
        super().__init__(
            commands, kernels, primitive=primitive, adam=adam, resources=resources,
            eta=eta, sh=sh, scan=scan, arena=arena, width=width, height=height,
            capacity=capacity, structure=split,
        )
        self._eta: EtaResources = eta
        self._fixed_point = fixed_point_format(kernels.session)
        self._split_resources = split
        self._gradient_resources = gradients
        self._raster_resources = raster
        self._opacity = opacity
        self._optimizer_beta2 = float(optimizer_beta2)
        self._optimizer_prune = None
        if "TRACK_OPACITY_MOMENT_AGE" in kernels.session.desc.compiler_options.defines:
            self._optimizer_prune = RadixSort(commands, kernels, raster.depth_sort)
            self._score_optimizer_prune = kernels.kernel("densify/optimizer_prune.slang", "scoreOptimizerPrune")
            self._apply_optimizer_prune = kernels.kernel("densify/optimizer_prune.slang", "applyOptimizerPrune")

    def clear_scores(self) -> None:
        """Start a new accumulation window (after any slot permutation that dropped eta)."""
        self._dispatch(self._k.clear_scores, "clear_structure_scores",
            thread_count=[self._capacity, 1, 1],
            **self._eta.kwargs(),
            max_splats=self._capacity)
        if self._has_probes:
            s = self._split_resources
            self._dispatch(self._probe_k.init_probe_slots, "init_probe_slots",
                thread_count=[self._capacity, 1, 1],
                num_gaussians_counter=self._primitive.active_count.storage,
                probe_slot=s.probe_slot.storage,
                max_splats=self._capacity)
            total_cells = self._capacity * PROBE_CELLS
            self._dispatch(self._probe_k.clear_probe_buffers, "clear_probe_buffers",
                thread_count=[total_cells, 1, 1],
                probe_seen_high=s.probe_seen_high.storage,
                probe_lossgrad=s.probe_lossgrad.storage,
                total_cells=total_cells)

    def accumulate_scores(self, structure_tensor: spy.Texture, camera: spy.Buffer,
                          pass_idx: int, opacity_threshold: float = 0.05,
                          per_view_grad_thresh: float = 0.0, *,
                          loss_gradient: spy.Texture | None = None,
                          eta_high_threshold: float = 1.0,
                          eta_low_threshold: float = 0.1,
                          probe_radius: float = 1.0,
                          use_seed_aos: bool = False) -> None:
        """Fold this view's eta sample into the accumulators.

        Must run after the backward and before the statistics accumulation clears the screen
        gradient. The opacity/gradient gates matter: ungated, densification explodes.
        """
        seed_aos_buf = (
            self._gradient_resources.seed_aos.storage
            if (use_seed_aos and self._gradient_resources.seed_aos is not None)
            else self._raster_resources.depth_count.storage
        )
        use_aos_flag = 1 if (use_seed_aos and self._gradient_resources.seed_aos is not None) else 0
        if self._has_probes and loss_gradient is not None:
            s = self._split_resources
            self._dispatch(self._probe_k.score_probes, "score_structure_aware_probes",
                thread_count=[self._capacity, 1, 1],
                gaussians=self._primitive.values.storage,
                num_gaussians_counter=self._primitive.active_count.storage,
                camera=camera,
                structure_tensor=structure_tensor,
                dL_dC_texture=loss_gradient,
                tile_count_per_gaussian=self._raster_resources.tile_count_per_gaussian.storage,
                grad_2d_x_iter=self._gradient_resources.screen_x.storage,
                grad_2d_y_iter=self._gradient_resources.screen_y.storage,
                seed_aos=seed_aos_buf,
                **self._eta.kwargs(),
                probe_slot=s.probe_slot.storage,
                probe_seen_high=s.probe_seen_high.storage,
                probe_lossgrad=s.probe_lossgrad.storage,
                use_seed_aos=use_aos_flag,
                opacity_threshold=opacity_threshold,
                per_view_grad_thresh=float(per_view_grad_thresh),
                eta_high_threshold=float(eta_high_threshold),
                eta_low_threshold=float(eta_low_threshold),
                probe_radius=float(probe_radius),
                pass_idx=int(pass_idx) & 0xFFFF,
                max_splats=self._capacity)
            return
        self._dispatch(self._k.score, "score_structure_aware",
            thread_count=[self._capacity, 1, 1],
            gaussians=self._primitive.values.storage,
            num_gaussians_counter=self._primitive.active_count.storage,
            camera=camera,
            structure_tensor=structure_tensor,
            tile_count_per_gaussian=self._raster_resources.tile_count_per_gaussian.storage,
            grad_2d_x_iter=self._gradient_resources.screen_x.storage,
            grad_2d_y_iter=self._gradient_resources.screen_y.storage,
            seed_aos=seed_aos_buf,
            **self._eta.kwargs(),
            use_seed_aos=use_aos_flag,
            opacity_threshold=opacity_threshold,
            per_view_grad_thresh=float(per_view_grad_thresh),
            eta_high_threshold=float(eta_high_threshold),
            eta_low_threshold=float(eta_low_threshold),
            pass_idx=int(pass_idx) & 0xFFFF,
            max_splats=self._capacity)

    def record(self, cfg: StructureConfig, min_blend_weight: float = 0.0) -> None:
        """Record structure-aware split/clone, prune, compact and opacity cap."""
        k, capacity = self._k, self._capacity
        primitive, adam, r, split = self._primitive, self._adam, self._resources, self._split_resources
        eta, sh = self._eta.components, self._sh
        selected_count = self._scan.resources.total

        with self._marker_group("densify_structure"):
            self._dispatch(k.clear_uint, "clear_children_sum",
                thread_count=[2, 1, 1], buffer=split.children_sum.storage, count=2)
            self._dispatch(k.clear_uint, "clear_selected_count",
                thread_count=[1, 1, 1], buffer=selected_count.storage, count=1)
            self._snapshot_count(primitive.active_count, r.pre_count)
            self._prepare_dispatch(r.pre_count)

            use_probes = self._has_probes and cfg.probe_splitting
            decide_kwargs = dict(
                densify_children_sum=split.children_sum.storage,
                gaussians=primitive.values.storage,
                num_gaussians_counter=primitive.active_count.storage,
                eta_n_total=self._eta.n_total.storage,
                eta_n_high=eta["n_high"].storage,
                eta_n_low=eta["n_low"].storage,
                eta_max_x=eta["max_x"].storage,
                eta_max_y=eta["max_y"].storage,
                eta_max_z=eta["max_z"].storage,
                grad_mean_2d_mag_accum=r.grad_mean_2d_mag.storage,
                visibility_count_accum=r.visibility_count.storage,
                blend_weight_accum=r.blend_weight.storage,
                action=r.actions.storage,
                split_factor_x=split.split_factor_x.storage,
                split_factor_y=split.split_factor_y.storage,
                split_factor_z=split.split_factor_z.storage,
                tau_split=cfg.tau_split,
                tau_prune=cfg.tau_prune,
                grad_threshold_internal=self._grad_threshold_internal(cfg.grad_threshold),
                split_power=cfg.split_power,
                max_split_factor=int(cfg.max_split_factor),
                t_opacity=cfg.t_opacity,
                dense_scale=cfg.dense_scale,
                min_blend_weight=float(min_blend_weight),
                max_splats=capacity,
                selected_parents=r.valid_mask.storage,
                selected_count=selected_count.storage)
            if use_probes:
                self._dispatch_indirect(self._probe_k.decide_actions_probes, "decide_actions_structure_probes",
                    r.dispatch_args,
                    probe_slot=split.probe_slot.storage,
                    probe_seen_high=split.probe_seen_high.storage,
                    probe_lossgrad=split.probe_lossgrad.storage,
                    probe_keep_bits=split.probe_keep_bits.storage,
                    probe_split_ratio=float(cfg.probe_split_ratio),
                    probe_loss_ratio=float(cfg.probe_loss_ratio),
                    **decide_kwargs)
            else:
                self._dispatch_indirect(k.decide_actions, "decide_actions_structure",
                    r.dispatch_args, **decide_kwargs)

            if cfg.optimizer_prune_fraction > 0.0:
                self._record_optimizer_prune(cfg.optimizer_prune_fraction)

            if cfg.rank_split_families and not use_probes:
                # The depth sort has finished and clears its own histogram on next use.
                histogram = self._raster_resources.depth_sort.global_hist.storage
                self._dispatch(k.clear_uint, "clear_family_histogram",
                    thread_count=[512, 1, 1], buffer=histogram, count=512)
                common = dict(histogram=histogram, pre_count=r.pre_count.storage, capacity=capacity)
                args = dict(**common, action=r.actions.storage,
                            factor_x=split.split_factor_x.storage, factor_y=split.split_factor_y.storage,
                            factor_z=split.split_factor_z.storage, eta_x=eta["max_x"].storage,
                            eta_y=eta["max_y"].storage, eta_z=eta["max_z"].storage,
                            views=r.visibility_count.storage, gradient=r.grad_mean_2d_mag.storage,
                            gradient_scale=self._grad_threshold_internal(cfg.grad_threshold) or 1.0)
                self._dispatch_indirect(k.rank_families, "score_family_upgrades", r.dispatch_args, apply=0, **args)
                self._dispatch(k.choose_cutoff, "budget_family_upgrades",
                    thread_count=[1, 1, 1], **common)
                self._dispatch_indirect(k.rank_families, "admit_family_upgrades", r.dispatch_args, apply=1, **args)

            # One cooperative workgroup per selected parent; children go to the tail.
            self._dispatch(k.prepare_split, "structure_split_prepare_args",
                thread_count=[1, 1, 1],
                count_buf=selected_count.storage,
                dispatch_args=r.dispatch_args.storage,
                max_splats=capacity)
            split_kwargs = dict(
                gaussians=primitive.values.storage,
                adam_state=adam.state.storage,
                num_gaussians_counter=primitive.active_count.storage,
                action=r.actions.storage,
                split_factor_x=split.split_factor_x.storage,
                split_factor_y=split.split_factor_y.storage,
                split_factor_z=split.split_factor_z.storage,
                pre_count_buf=r.pre_count.storage,
                selected_parents=r.valid_mask.storage,
                selected_count=selected_count.storage,
                ks_scale_power=float(cfg.ks_scale_power),
                max_splats=capacity)
            if use_probes:
                split_kwargs["probe_keep_bits"] = split.probe_keep_bits.storage
                split_kernel = self._probe_k.split_sh_probes if sh is not None else self._probe_k.split_probes
            else:
                split_kernel = k.split_sh if sh is not None else k.split
            if sh is not None:
                split_kwargs.update(features_rest=sh.features_rest.storage,
                                    adam_rest=sh.adam_rest.storage,
                                    rest_floats=sh.rest_floats)
            self._dispatch_indirect(split_kernel,
                "split_anisotropic_probes" if use_probes else "split_anisotropic",
                r.dispatch_args, **split_kwargs)
            self._snapshot_count(primitive.active_count, r.post_count)

            # Prune: the selected-parent scratch becomes the keep mask, then compact in place.
            self._build_prune_mask()
            self._compact()

            # SADGS caps every survivor's opacity: inverse_sigmoid(min(opacity, cap)).
            if cfg.opacity_cap and cfg.opacity_cap > 0.0:
                self._opacity.cap(cfg.opacity_cap)

    def _record_optimizer_prune(self, fraction: float) -> None:
        sorter = self._optimizer_prune
        if sorter is None:
            raise RuntimeError("Optimizer pruning requires opacity moment age tracking")
        r, sort = self._resources, sorter.resources
        with self._marker_group("optimizer_prune"):
            self._dispatch_indirect(self._score_optimizer_prune, "score_optimizer_prune", r.dispatch_args,
                gaussians=self._primitive.values.storage, adam_state=self._adam.state.storage,
                action=r.actions.storage, visibility_count=r.visibility_count.storage,
                pre_count=r.pre_count.storage, keys=sort.keys_lo.storage, ids=sort.values.storage,
                beta2=self._optimizer_beta2, capacity=self._capacity)
            keys, _, ids = sorter.sort(r.pre_count, key_bits=32)
            self._dispatch_indirect(self._apply_optimizer_prune, "apply_optimizer_prune", r.dispatch_args,
                sorted_keys=keys.storage, sorted_ids=ids.storage, pre_count=r.pre_count.storage,
                action=r.actions.storage, density_counters=self._split_resources.children_sum.storage,
                prune_fraction=fraction, capacity=self._capacity)

    def densify(self, cfg: StructureConfig, min_blend_weight: float = 0.0) -> dict:
        """Split/clone the splats the window flagged, prune, compact, cap opacity.

        Read back the requested growth to report capacity pressure.
        """
        with self._commands.recording("densify_structure"):
            self.record(cfg, min_blend_weight)
        self._commands.runtime.wait_for_submit(self._commands.last_submit_id)
        counters = self._split_resources.children_sum.storage.to_numpy().view(np.uint32)
        children = int(counters[0])
        pre_count = int(self._resources.pre_count.storage.to_numpy().view(np.uint32)[0])
        headroom = max(self._capacity - pre_count, 0)
        overbudget = children > headroom
        if overbudget:
            share = children / pre_count if pre_count > 0 else 0.0
            policy = ("ranked complete split families" if cfg.rank_split_families
                      else "overflow children DROPPED at the tail")
            print(f"Structure densify overbudget at {pre_count} splats - "
                  f"requested {children} new children ({share:.0%} of the "
                  f"population) but only {headroom} fit (max_splats="
                  f"{self._capacity}); {policy}.")
            if cfg.detailed_diagnostics:
                self._print_gate_breakdown(cfg, pre_count)
        return {"pre_count": None, "post_split_count": None, "final_count": None,
                "overbudget": overbudget, "optimizer_pruned": int(counters[1])}

    def _print_gate_breakdown(self, cfg: StructureConfig, pre_count: int) -> None:
        """Full-capacity eta readbacks (opt-in via --densify-diag; can be hundreds of MB)."""
        def u32(buffer):
            return np.frombuffer(buffer.storage.to_numpy().tobytes(), dtype=np.uint32)[:pre_count]

        eta = self._eta.components
        n_total = u32(self._eta.n_total).astype(np.float64)
        n_high = u32(eta["n_high"]).astype(np.float64)
        eta_max = np.maximum(u32(eta["max_x"]), np.maximum(u32(eta["max_y"]), u32(eta["max_z"])))
        eta_max = eta_max.astype(np.float64) / ETA_FIXED_SCALE
        visible = u32(self._resources.visibility_count).astype(np.float64)
        grad = np.frombuffer(
            self._resources.grad_mean_2d_mag.storage.to_numpy().tobytes(),
            dtype=self._fixed_point.dtype,
        )[:pre_count].astype(np.float64) / self._fixed_point.scale
        seen = n_total > 0
        if not seen.any():
            return
        high_ratio = (n_high / np.maximum(n_total, 1.0))[seen]
        avg_grad = np.where(visible > 0, grad / np.maximum(visible, 1.0), 0.0)[seen]
        eta_max = eta_max[seen]
        print(f"  eta-gate breakdown (over {int(seen.sum())} seen splats): "
              f"n_total p50={np.percentile(n_total[seen], 50):.0f} "
              f"p90={np.percentile(n_total[seen], 90):.0f}; "
              f"eta_max p50={np.percentile(eta_max, 50):.2f} "
              f"p90={np.percentile(eta_max, 90):.2f}; "
              f"high_ratio>{cfg.tau_split:.2f}: {np.mean(high_ratio > cfg.tau_split):.0%}; "
              f"grad>thresh: {np.mean(avg_grad >= self._grad_threshold_internal(cfg.grad_threshold)):.0%}. "
              f"(low n_total => multiview gate meaningless; high eta_max => "
              f"splats too big / structure field too hot.)")
