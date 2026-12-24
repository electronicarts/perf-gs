# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fail-fast checks of the parsed arguments, before any GPU allocation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trainer.config.config_types import DensificationMode

if TYPE_CHECKING:
    import argparse


class ConfigError(ValueError):
    """An invalid CLI/config combination, reported before anything is allocated."""


def validate_training_config(args: argparse.Namespace, *, n_cams: int, n_train: int,
                             n_test: int) -> None:
    """Reject combinations that would crash mid-run or silently do nothing.

    Runs once the scene and holdout split are known; the CLI defaults always pass.
    """
    mode = DensificationMode(args.densify_mode)

    if args.iters < 1 and not (args.preset == "quality+" and args.iters == 0):
        raise ConfigError(f"--iters must be >= 1, got {args.iters}.")
    if args.max_splats < 1:
        raise ConfigError(f"--max-splats must be >= 1, got {args.max_splats}.")
    if not 0.0 < args.final_splat_fraction <= 1.0:
        raise ConfigError("--final-splat-fraction must be in (0, 1].")
    if not 0.0 < args.compact_box_mult <= 1.0:
        raise ConfigError("--compact-box-mult must be in (0, 1].")
    if args.compact_box_until < 0:
        raise ConfigError("--compact-box-until must be nonnegative.")
    if args.ssim_window_until < 0 or (args.ssim_window_until and args.ssim_window != 3):
        raise ConfigError("--ssim-window-until must be nonnegative and requires --ssim-window 3 when nonzero.")
    if not 0.0 <= args.optimizer_prune_fraction < 1.0:
        raise ConfigError("--optimizer-prune-fraction must be in [0, 1).")
    if args.optimizer_prune_fraction and mode != DensificationMode.STRUCTURE_AWARE:
        raise ConfigError("--optimizer-prune-fraction requires structure-aware densification.")
    if args.probe_splitting and mode != DensificationMode.STRUCTURE_AWARE:
        raise ConfigError("--probe-splitting requires structure-aware densification.")
    if not 0.0 <= args.adam_beta1 < 1.0:
        raise ConfigError("--adam-beta1 must be in [0, 1).")
    if not 0.0 < args.adam_beta2 < 1.0:
        raise ConfigError("--adam-beta2 must be in (0, 1).")
    if args.adam_eps <= 0.0:
        raise ConfigError("--adam-eps must be > 0.")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ConfigError("--ema-decay must be in [0, 1).")
    if not 1 <= args.fused_binning_depth_bits <= 24:
        raise ConfigError("--fused-binning-depth-bits must be in [1, 24].")
    if args.screen_grad_every < 1:
        raise ConfigError("--screen-grad-every must be >= 1.")
    if args.sad_eta_low < 0.0 or args.sad_eta_high <= args.sad_eta_low:
        raise ConfigError("--sad-eta-low must be >= 0 and strictly less than --sad-eta-high.")
    scales = args.res_downscales or []
    cutoffs = args.res_downscale_until or []
    if len(scales) != len(cutoffs):
        raise ConfigError("--res-downscales and --res-downscale-until must have the same length.")
    if any(s < 1.0 for s in scales) or any(a <= b for a, b in zip(scales, scales[1:])):
        raise ConfigError("--res-downscales must be >= 1 and strictly decreasing.")
    if any(u < 1 for u in cutoffs) or any(a >= b for a, b in zip(cutoffs, cutoffs[1:])):
        raise ConfigError("--res-downscale-until must be >= 1 and strictly increasing.")
    batch_sizes = args.batch_sizes or [1]
    batch_until = args.batch_size_until or []
    if len(batch_sizes) != len(batch_until) + 1 or any(b < 1 for b in batch_sizes):
        raise ConfigError("--batch-sizes must contain positive ints with len == len(--batch-size-until) + 1.")
    if any(u < 1 for u in batch_until) or any(a >= b for a, b in zip(batch_until, batch_until[1:])):
        raise ConfigError("--batch-size-until must be >= 1 and strictly increasing.")
    # The radix sort dispatches one group per 2,048 keys along a single GPU dimension.
    max_pairs = 65_535 * 2_048
    if args.max_sort_pairs is not None and not 1 <= args.max_sort_pairs <= max_pairs:
        raise ConfigError(f"--max-sort-pairs must be between 1 and {max_pairs:,}.")

    # densify_every is a modulo divisor of the schedule, not a "disable" value.
    if args.densify_every < 1:
        raise ConfigError(
            f"--densify-every must be >= 1 (it divides the densify schedule); "
            f"got {args.densify_every}. Use --densify-mode none to disable "
            f"densification.")
    if args.densify_from < 0:
        raise ConfigError(f"--densify-from must be >= 0, got {args.densify_from}.")
    if args.densify_from > args.densify_to:
        raise ConfigError(
            f"--densify-from ({args.densify_from}) must be <= --densify-to "
            f"({args.densify_to}); otherwise the densify window never opens.")
    profile_power = float(args.splat_profile_power)
    if profile_power < 1.0:
        raise ConfigError(
            f"--splat-profile-power must be >= 1, got {profile_power}: below 1 "
            f"the falloff has a cusp at every splat's center.")
    blend_weight = float(args.prune_blend_weight)
    if blend_weight < 0.0:
        raise ConfigError(
            f"--prune-blend-weight must be >= 0 (0 = off), got {blend_weight}.")

    # Modulo divisors only on the structure-aware path.
    if mode == DensificationMode.STRUCTURE_AWARE:
        if args.sad_structure_every < 1:
            raise ConfigError(
                f"--sad-structure-every must be >= 1 for --densify-mode "
                f"structure_aware, got {args.sad_structure_every}.")
        if args.sad_accum_every < 1:
            raise ConfigError(
                f"--sad-accum-every must be >= 1 for --densify-mode "
                f"structure_aware, got {args.sad_accum_every}.")
        if args.sad_max_split_factor < 1:
            raise ConfigError(
                f"--sad-max-split-factor must be >= 1, got "
                f"{args.sad_max_split_factor}.")

    stbn_fraction = float(args.stbn_pixel_fraction)
    if stbn_fraction <= 0.0 or stbn_fraction > 1.0:
        raise ConfigError(
            f"--stbn-pixel-fraction must be in (0, 1], got {stbn_fraction}. "
            f"1.0 = supervise every pixel (the feature off).")
    if stbn_fraction < 1.0:
        if int(args.backward_pixel_stride) > 1:
            raise ConfigError(
                f"--stbn-pixel-fraction {stbn_fraction} and "
                f"--backward-pixel-stride {args.backward_pixel_stride} both "
                f"subsample the backward's pixels; use one or the other.")
        if args.stbn_source == "file" and not args.stbn_file:
            raise ConfigError("--stbn-source file requires --stbn-file <path.npy>.")

    stride = max(args.eval_holdout_stride, 1)
    if n_train < 1:
        raise ConfigError(
            f"empty training split: {n_cams} cameras with holdout stride "
            f"{stride} left 0 train views.")
    if args.eval_holdout and n_test < 1:
        raise ConfigError(
            f"--eval is on but the holdout split left 0 test views "
            f"({n_cams} cameras, stride {stride}).")
