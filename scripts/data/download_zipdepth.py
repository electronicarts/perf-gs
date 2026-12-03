# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fetch the MIT-licensed ZipDepth package and weights into the gitignored ``.zipdepth/`` cache.

    python scripts/data/download_zipdepth.py
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from trainer.data.geometry_priors import download_zipdepth


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ZipDepth source and pretrained base weights into the local .zipdepth/ cache."
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Destination folder (default: .zipdepth/ZipDepth inside the repository).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if ZipDepth is already cached.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        download_zipdepth(args.dest, force=args.force)
    except (RuntimeError, zipfile.BadZipFile, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
