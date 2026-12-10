# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Check and snapshot image features from an existing COLMAP database."""
from __future__ import annotations

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from typing import Literal

from PIL import Image

from trainer.backend.sfm.colmap_io import has_usable_colmap_pairs
from trainer.backend.sfm.cancellation import check_cancelled

IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
DatabaseState = Literal["missing", "features", "matched"]


def source_images(root: Path, *, excluded: Path | None = None) -> set[str]:
    names = set()
    root = root.resolve()
    excluded = excluded.resolve() if excluded is not None else None
    for folder, dirs, files in os.walk(root):
        path = Path(folder)
        dirs[:] = [name for name in dirs if not name.startswith(".") and path / name != excluded]
        names.update(
            (path / name).relative_to(root).as_posix()
            for name in files
            if Path(name).suffix.lower() in IMAGE_EXTENSIONS and (path / name).is_file()
        )
    return names


def _copy_database_without_descriptors(source: Path, snapshot: Path) -> None:
    """Copy a COLMAP SQLite database to snapshot while omitting descriptors blob rows."""
    snapshot.unlink(missing_ok=True)
    con = sqlite3.connect(snapshot)
    try:
        con.execute("ATTACH DATABASE ? AS src", (str(source),))
        for kind, name, table, sql in con.execute(
            "SELECT type, name, tbl_name, sql FROM src.sqlite_master WHERE sql IS NOT NULL"
        ).fetchall():
            if name.startswith("sqlite_"):
                continue
            con.execute(sql)
            if kind == "table" and table != "descriptors":
                con.execute(f'INSERT INTO main."{name}" SELECT * FROM src."{name}"')
        version = con.execute("PRAGMA src.user_version").fetchone()[0]
        con.execute(f"PRAGMA main.user_version = {int(version)}")
        con.commit()
    finally:
        con.close()


def reusable_database(
    source: Path, images: Path, *, excluded: Path | None = None,
    snapshot: Path | None = None, cancel_event: Event | None = None,
    include_descriptors: bool = True,
) -> tuple[DatabaseState, str]:
    check_cancelled(cancel_event)
    if not source.is_file():
        return "missing", "no database file"
    try:
        revision = source.stat().st_mtime_ns
        wal = source.with_name(f"{source.name}-wal")
        try:
            revision = max(revision, wal.stat().st_mtime_ns)
        except FileNotFoundError:
            pass

        def check_backup(_status: int, _remaining: int, _total: int) -> None:
            check_cancelled(cancel_event)

        already_matched = False
        if snapshot is not None:
            if not include_descriptors and has_usable_colmap_pairs(source, cancel_event=cancel_event):
                _copy_database_without_descriptors(source, snapshot)
                already_matched = True
            else:
                uri = f"{source.resolve().as_uri()}?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(snapshot)) as dst:
                    src.backup(dst, pages=4096, progress=check_backup)
        database = snapshot if snapshot is not None else source
        with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as con:
            rows = con.execute(
                "SELECT i.name, c.width, c.height, k.rows, k.cols, length(k.data) "
                "FROM images AS i LEFT JOIN cameras AS c USING (camera_id) "
                "LEFT JOIN keypoints AS k USING (image_id)"
            ).fetchall()
            names = source_images(images, excluded=excluded)
            if len(names) < 2 or len(rows) != len(names) or {row[0] for row in rows} != names:
                raise ValueError("database image names differ from the source image set")

            image_root = images.resolve()
            img_checks: list[tuple[Path, str, int, int]] = []
            for name, width, height, count, cols, size in rows:
                check_cancelled(cancel_event)
                path = (images / name).resolve()
                if not path.is_relative_to(image_root):
                    raise ValueError(f"database image path escapes the image folder: {name!r}")
                if path.stat().st_mtime_ns > revision:
                    raise ValueError(f"source image is newer than the database: {name!r}")
                if not (
                    count is not None and count >= 0 and cols in (2, 4, 6)
                    and (size == count * cols * 4 or (count == 0 and size is None))
                ):
                    raise ValueError(f"missing or invalid keypoints for {name!r}")
                img_checks.append((path, name, int(width), int(height)))

            def _check_dim(item: tuple[Path, str, int, int]) -> None:
                check_cancelled(cancel_event)
                p, nm, w, h = item
                with Image.open(p) as raster:
                    if raster.size != (w, h):
                        raise ValueError(f"database camera dimensions differ for {nm!r}")

            if len(img_checks) <= 4:
                for item in img_checks:
                    _check_dim(item)
            else:
                workers = min(8, os.cpu_count() or 4, len(img_checks))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for _ in pool.map(_check_dim, img_checks):
                        pass

            if already_matched or has_usable_colmap_pairs(database, cancel_event=cancel_event):
                return "matched", ""

            missing_descriptors = con.execute(
                "SELECT 1 FROM keypoints AS k "
                "LEFT JOIN descriptors AS d USING (image_id) "
                "WHERE k.rows > 0 AND (d.rows IS NULL OR d.rows != k.rows "
                "OR d.cols <= 0 OR d.data IS NULL OR length(d.data) != d.rows * d.cols) "
                "LIMIT 1"
            ).fetchone()
            if missing_descriptors is not None:
                raise ValueError("features have missing or invalid descriptors")
            return "features", ""
    except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
        if snapshot is not None:
            snapshot.unlink(missing_ok=True)
        return "missing", str(exc)
