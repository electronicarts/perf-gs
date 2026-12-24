# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fingerprints for reconstruction outputs and benchmark inputs."""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from threading import Event

from trainer.backend.compute.device import SHADERS_DIR
from trainer.backend.sfm.cancellation import check_cancelled

MANIFEST_NAME = "reconstruction.json"
MANIFEST_VERSION = 1


def file_digest(path: Path, cancel_event: Event | None) -> str:
    check_cancelled(cancel_event)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while chunk := stream.read(1024 * 1024):
            check_cancelled(cancel_event)
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size, after.st_mtime_ns, after.st_ctime_ns
    ):
        raise OSError(f"file changed while fingerprinting reconstruction input: {path}")
    return digest.hexdigest()


def files_stat(root: Path, names: Iterable[str]) -> tuple[tuple[str, int, int, int], ...]:
    """Return a fast (name, size, mtime_ns, ctime_ns) snapshot for change detection."""
    out: list[tuple[str, int, int, int]] = []
    for name in sorted(names):
        st = (root / name).stat()
        out.append((name, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(out)


def files_digest(root: Path, names: Iterable[str], cancel_event: Event | None) -> str:
    sorted_names = sorted(names)
    if len(sorted_names) <= 4:
        hashes = [file_digest(root / name, cancel_event) for name in sorted_names]
    else:
        workers = min(8, os.cpu_count() or 4, len(sorted_names))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            hashes = list(pool.map(lambda n: file_digest(root / n, cancel_event), sorted_names))
    digest = hashlib.sha256()
    for name, file_hash in zip(sorted_names, hashes):
        record = (name, file_hash)
        digest.update(json.dumps(record, ensure_ascii=True).encode("ascii") + b"\n")
    return digest.hexdigest()


def implementation_digest(cancel_event: Event | None) -> str:
    trainer = Path(__file__).resolve().parents[2]
    sources = (
        *sorted((trainer / "backend" / "sfm").glob("*.py")),
        trainer / "data" / "colmap.py",
        *sorted(Path(__file__).resolve().parent.glob("*.py")),
        *sorted((SHADERS_DIR / "sfm").glob("*.slang")),
        SHADERS_DIR / "common" / "execution.slang",
    )

    def _source_key(path: Path) -> str:
        resolved = path.resolve()
        shaders_root = SHADERS_DIR.resolve()
        if resolved.is_relative_to(shaders_root):
            return "shaders/" + resolved.relative_to(shaders_root).as_posix()
        return resolved.relative_to(trainer).as_posix()

    files = [(_source_key(path), file_digest(path, cancel_event)) for path in sources]
    dependencies = {
        name: version(name)
        for name in ("numpy", "opencv-python-headless", "pillow", "scipy", "slangpy")
    }
    encoded = json.dumps([files, dependencies], sort_keys=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def executable_identity(executable: str | None, cancel_event: Event | None) -> dict[str, str] | None:
    if executable is None:
        return None
    path = Path(executable).resolve()
    return {"path": str(path), "sha256": file_digest(path, cancel_event)}
