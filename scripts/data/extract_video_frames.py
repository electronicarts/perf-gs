# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""CLI entry point for sharp video keyframe analysis and extraction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from trainer.data.video import (
    MANIFEST_FILENAME,
    SelectionConfig,
    analyze_video,
    extract_keyframes,
    resolve_video_path,
    select_keyframes,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select sharp, evenly-spaced keyframes from a video for COLMAP and 3DGS."
    )
    parser.add_argument("video", type=Path, help="Video file (or directory containing one video)")
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Destination directory for extracted frames (default: <video_stem>/frames)",
    )
    parser.add_argument("--max-frames", type=int, default=SelectionConfig.max_frames,
                        help="Maximum number of keyframes to select (default: %(default)s)")
    parser.add_argument("--target-step", type=float, default=SelectionConfig.target_step_diag,
                        help="Target camera motion per keyframe in image diagonals (default: %(default)s)")
    parser.add_argument("--max-excess-blur", type=float, default=SelectionConfig.max_excess_blur_px,
                        help="Hard excess directional blur ceiling in 640p pixels (default: %(default)s)")
    parser.add_argument("--jpeg-quality", type=int, default=SelectionConfig.jpeg_quality,
                        help="JPEG quality for extracted frames (default: %(default)s)")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Compute and print selection report without writing image files")
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if a matching cached extraction exists")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video = resolve_video_path(args.video)
    if video is None:
        raise SystemExit(f"No readable video found at: {args.video}")

    config = SelectionConfig(
        target_step_diag=args.target_step,
        max_frames=args.max_frames,
        max_excess_blur_px=args.max_excess_blur,
        jpeg_quality=args.jpeg_quality,
    )

    if args.analyze_only:
        analysis = analyze_video(video)
        selection = select_keyframes(analysis, config)
        manifest = selection.to_manifest(source_path=video, config=config)
        print(json.dumps(manifest["summary"], indent=2))
        print(f"Selected {len(selection.selected_indices)}/{selection.total_frames} frames: "
              f"{list(selection.selected_indices)}")
        return 0

    out_dir = args.output or (video.with_suffix("") / "frames")
    result = extract_keyframes(video, out_dir, config, force=args.force)
    manifest = json.loads((out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    summary = manifest["summary"]
    status = "reused cached" if result.reused_cached else "extracted"
    print(f"[video] {status} {summary['selected_count']}/{manifest['video']['total_frames']} "
          f"sharp keyframes -> {out_dir}")
    print(f"[video] discarded {summary['discarded_blurry_count']} blurry, "
          f"{summary['discarded_redundant_count']} redundant frames; "
          f"selected excess blur p50={summary['selected_excess_blur_px']['p50']:.3f} px, "
          f"max={summary['selected_excess_blur_px']['max']:.3f} px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
