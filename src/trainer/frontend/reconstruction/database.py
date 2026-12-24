# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Check and snapshot image features from an existing COLMAP database."""
from __future__ import annotations

import errno
import json
import os
import sqlite3
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import monotonic, sleep
from typing import Literal

from PIL import Image

from trainer.backend.sfm.cancellation import check_cancelled
from trainer.backend.sfm.colmap_io import has_usable_colmap_pairs
from trainer.frontend.reconstruction.provenance import files_digest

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


def _is_readonly_or_permission_error(exc: OSError) -> bool:
    return (
        isinstance(exc, PermissionError)
        or exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS)
        or getattr(exc, "winerror", None) in (5, 19)
    )


@contextmanager
def _provenance_lock(path: Path, *, timeout_s: float = 30.0) -> Iterator[None]:
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+b") as lock:
        locked = False
        try:
            if os.name == "nt":
                import msvcrt

                deadline = monotonic() + timeout_s
                while True:
                    lock.seek(0)
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLOCK):
                            raise
                        if monotonic() >= deadline:
                            raise TimeoutError(
                                f"timed out acquiring provenance lock: {path}"
                            ) from exc
                        sleep(0.02)
            else:
                import fcntl

                deadline = monotonic() + timeout_s
                while True:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                            raise
                        if monotonic() >= deadline:
                            raise TimeoutError(
                                f"timed out acquiring provenance lock: {path}"
                            ) from exc
                        sleep(0.02)
            yield
        finally:
            if locked:
                if os.name == "nt":
                    import msvcrt

                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _verify_provenance_digest(path: Path, digest: str) -> None:
    """Read provenance JSON (retrying brief Windows rename/AV sharing locks) and verify digest."""
    for attempt in range(10):
        try:
            text = path.read_text(encoding="ascii")
            break
        except PermissionError:
            if attempt == 9:
                raise
            sleep(0.005)
    recorded = json.loads(text)
    if not isinstance(recorded, dict) or recorded.get("images_sha256") != digest:
        raise ValueError("source image content differs from database provenance")


def _record_provenance(path: Path, digest: str) -> bool:
    if path.exists():
        _verify_provenance_digest(path, digest)
        return True
    payload = json.dumps({"images_sha256": digest}).encode("ascii")
    try:
        with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
    except OSError as exc:
        if _is_readonly_or_permission_error(exc):
            return False
        raise
    try:
        # Serialize all publication attempts (hardlink or fallback) so conflicting
        # writers cannot race and overwrite an already-published digest.
        try:
            with _provenance_lock(path):
                if path.exists():
                    _verify_provenance_digest(path, digest)
                else:
                    try:
                        os.link(temporary, path)
                    except OSError as exc:
                        if exc.errno == errno.EROFS:
                            return False
                        if not _is_readonly_or_permission_error(exc):
                            raise
                        # Hardlinks may be disallowed on restricted Windows / non-NTFS mounts.
                        os.replace(temporary, path)
        except OSError as lock_exc:
            if _is_readonly_or_permission_error(lock_exc):
                return False
            raise
    finally:
        temporary.unlink(missing_ok=True)
    return True


def reusable_database(
    source: Path, images: Path, *, excluded: Path | None = None,
    snapshot: Path | None = None, cancel_event: Event | None = None,
    include_descriptors: bool = True, images_digest: str | None = None,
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

        if snapshot is not None:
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

            # External databases have no historical content fingerprint. Establish a
            # baseline on first validated use; subsequent reuse requires identical bytes.
            digest = images_digest if images_digest is not None else files_digest(images, names, cancel_event)
            provenance = source.with_name(f".{source.name}.images.json")
            unverified = not provenance.exists()
            if not unverified:
                _verify_provenance_digest(provenance, digest)

            matched = has_usable_colmap_pairs(database, cancel_event=cancel_event)
            if not matched:
                missing_descriptors = con.execute(
                    "SELECT 1 FROM keypoints AS k "
                    "LEFT JOIN descriptors AS d USING (image_id) "
                    "WHERE k.rows > 0 AND (d.rows IS NULL OR d.rows != k.rows "
                    "OR d.cols <= 0 OR d.data IS NULL OR length(d.data) != d.rows * d.cols) "
                    "LIMIT 1"
                ).fetchone()
                if missing_descriptors is not None:
                    raise ValueError("features have missing or invalid descriptors")

        if matched:
            if snapshot is not None and not include_descriptors:
                with closing(sqlite3.connect(snapshot)) as dst:
                    has_desc_table = dst.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='descriptors'"
                    ).fetchone()
                    if has_desc_table and dst.execute("SELECT 1 FROM descriptors LIMIT 1").fetchone():
                        dst.execute("DELETE FROM descriptors")
                        dst.commit()
                        dst.execute("VACUUM")
            persisted = _record_provenance(provenance, digest)
            note = "external database provenance established on first use" if (unverified and persisted) else ""
            return "matched", note

        persisted = _record_provenance(provenance, digest)
        note = "external database provenance established on first use" if (unverified and persisted) else ""
        return "features", note
    except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as exc:
        if snapshot is not None:
            snapshot.unlink(missing_ok=True)
        return "missing", str(exc)
    except BaseException:
        if snapshot is not None:
            snapshot.unlink(missing_ok=True)
        raise
