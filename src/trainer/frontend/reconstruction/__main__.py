# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""CLI entrypoint for images/360-panorama -> COLMAP reconstruction.

    python -m trainer.frontend.reconstruction INPUT_DIR OUTPUT_DIR [--mode auto|pinhole|panorama]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from trainer.frontend.reconstruction.pipeline import reconstruct
from trainer.frontend.reconstruction.tools import ReconTools


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reconstruct a folder of perspective photos or 360-degree panoramas to COLMAP."
    )
    parser.add_argument("input_dir", type=Path, help="Folder of images (or containing images/)")
    parser.add_argument("output_dir", type=Path, help="Output COLMAP scene folder")
    parser.add_argument("--mode", choices=["auto", "pinhole", "panorama"], default="auto",
                        help="auto (default) detects 2:1 equirectangular panoramas automatically.")
    parser.add_argument("--matcher", choices=["exhaustive", "sequential", "vocab_tree"],
                        default="sequential", help="COLMAP feature matcher (default: sequential).")
    parser.add_argument("--pano-layout", choices=["rings", "cubemap", "no_nadir", "horizon"],
                        default="rings", help="Virtual pinhole rig layout for panorama SfM.")
    parser.add_argument("--pano-fov", type=float, default=90.0,
                        help="Virtual pinhole camera FOV in degrees.")
    parser.add_argument("--max-pano-face-size", type=int, default=None,
                        help="Optional cap on virtual panorama face resolution (pixels).")
    parser.add_argument("--colmap-bin", type=str, default=None)
    parser.add_argument("--glomap-bin", type=str, default=None)
    parser.add_argument("--recon-cuda", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--setup-tools", action="store_true",
                        help="Download COLMAP/GLOMAP binaries first if missing.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tools = ReconTools(colmap_bin=args.colmap_bin, glomap_bin=args.glomap_bin,
                       recon_cuda=args.recon_cuda)
    if args.setup_tools and not tools.is_ready():
        if not tools.setup(progress=print):
            return 1
    result = reconstruct(
        tools,
        args.input_dir,
        args.output_dir,
        matcher=args.matcher,
        progress=print,
        input_mode=args.mode,
        pano_layout=args.pano_layout,
        pano_fov=args.pano_fov,
        max_pano_face_size=args.max_pano_face_size,
    )
    return 0 if result is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
