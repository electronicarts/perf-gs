# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Fetch NVIDIA's scalar spatiotemporal blue noise into the trainer's unversioned ``.stbn/`` cache.

The upstream license is non-commercial research only, so the assets are never committed; CLI and
benchmark runs fetch them on demand into ``.stbn/`` (also available via
``scripts/data/download_stbn.py`` or the hub's confirmation prompt).
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import errno
import http.client
import io
import os
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request
from uuid import uuid4
import zipfile

import numpy as np
from PIL import Image

from trainer.backend.render import stbn_table
from trainer.backend.render.stbn_table import (
    NVIDIA_HEIGHT,
    NVIDIA_SLICES,
    NVIDIA_VOLUME_NAME,
    NVIDIA_WIDTH,
    SOURCE_NVIDIA,
)
from trainer.config.config import StbnConfig

REPO = "NVIDIA-RTX/STBN"
BRANCH = "main"
ASSET_ZIP_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/Assets/STBN.zip"
LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/License.txt"
REPO_URL = f"https://github.com/{REPO}"

# Scalar set only: the vector sets (vec2/vec3/unitvec*) are for sampling directions, not pixel masks.
SLICE_TEMPLATE = "STBN/stbn_scalar_2Dx1Dx1D_128x128x64x1_{index}.png"

LICENSE_NAME = "License.txt"
NOTICE_NAME = "NOTICE.md"

DOWNLOAD_CHUNK = 1 << 20  # 1 MiB
TIMEOUT_S = 60

LICENSE_WARNING = (
    "NOTICE: NVIDIA's spatiotemporal blue noise SDK is licensed for "
    "NON-COMMERCIAL research/evaluation use only, and redistribution must "
    "carry the license + attribution. The assets are cached OUTSIDE version "
    f"control; see {REPO_URL}/blob/{BRANCH}/License.txt for the full terms."
)


def _human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"


def _progress(downloaded: int, total: int) -> str:
    return f"  {_human_bytes(downloaded)} / {_human_bytes(total) if total else '?'}"


def _fetch(url: str, dest: Path, log: Callable[[str], None], *,
           progress: bool = True, retries: int = 3) -> None:
    """Stream ``url`` to ``dest`` via a ``.part`` rename so an interrupted transfer never looks complete."""
    part = dest.with_name(dest.name + f".{uuid4().hex}.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    attempts = max(1, int(retries))
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url, headers={"User-Agent": "slang-3dgs-trainer/stbn-fetch"})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status} for {url}")
                total = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                next_report = 0
                with part.open("wb") as out:
                    while chunk := response.read(DOWNLOAD_CHUNK):
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress and downloaded >= next_report:
                            log(_progress(downloaded, total))
                            next_report = downloaded + DOWNLOAD_CHUNK * 4
                if total and downloaded < total:
                    raise RuntimeError(
                        f"incomplete download for {url}: got {downloaded} of {total} bytes")
                if progress:
                    log(_progress(downloaded, total))
            part.replace(dest)
            return
        except urllib.error.HTTPError as exc:
            part.unlink(missing_ok=True)
            last_error = exc
            if 400 <= exc.code < 500 and exc.code != 429:
                raise RuntimeError(f"failed to download {url}: HTTP {exc.code} {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, RuntimeError) as exc:
            part.unlink(missing_ok=True)
            last_error = exc
        if attempt < attempts:
            log(f"[stbn] download attempt {attempt}/{attempts} failed ({last_error}); retrying...")
            time.sleep(1.0 * attempt)
    reason = getattr(last_error, "reason", last_error)
    raise RuntimeError(f"failed to download {url}: {reason}") from last_error


def extract_scalar_volume(zip_path: Path) -> np.ndarray:
    """Stack the 64 scalar slices into one ``(slices, height, width)`` uint8 volume.

    Raw 8-bit values are kept, not normalized: the consumer only ranks them per tile.
    """
    with zipfile.ZipFile(zip_path) as archive:
        available = set(archive.namelist())
        missing = [SLICE_TEMPLATE.format(index=t) for t in range(NVIDIA_SLICES)
                   if SLICE_TEMPLATE.format(index=t) not in available]
        if missing:
            raise RuntimeError(
                f"{zip_path.name} is missing {len(missing)} scalar slice(s), "
                f"e.g. {missing[0]}. Upstream may have renamed the asset; check "
                f"{REPO_URL}/tree/{BRANCH}/Assets.")
        slices = []
        for index in range(NVIDIA_SLICES):
            with Image.open(io.BytesIO(
                    archive.read(SLICE_TEMPLATE.format(index=index)))) as image:
                array = np.array(image.convert("L"))
            if array.shape != (NVIDIA_HEIGHT, NVIDIA_WIDTH):
                raise RuntimeError(
                    f"slice {index} is {array.shape}, expected ({NVIDIA_HEIGHT}, {NVIDIA_WIDTH})")
            slices.append(array)
    return np.ascontiguousarray(np.stack(slices).astype(np.uint8))


def _write_notice(assets: Path, volume: np.ndarray) -> None:
    (assets / NOTICE_NAME).write_text(
        f"""# Spatiotemporal blue noise assets (third party)

Downloaded from <{REPO_URL}> (branch `{BRANCH}`), file `Assets/STBN.zip`,
scalar set `stbn_scalar_2Dx1Dx1D_128x128x64x1_*.png`.

Generated by NVIDIA's ScalarApp (void-and-cluster) and published with:

  Wolfe, Morrical, Akenine-Moller, Ramamoorthi,
  "Scalar Spatiotemporal Blue Noise Masks", arXiv:2112.09629 (EGSR 2022).

`{NVIDIA_VOLUME_NAME}` is those 64 PNG slices stacked into one
`{tuple(volume.shape)}` uint8 array - a repackaging, not a modification.

## License

NVIDIA Source Code License for Spatiotemporal Blue Noise Texture Generation
(full text in `{LICENSE_NAME}`). **Non-commercial use only** - research or
evaluation purposes. Redistribution requires shipping the license and retaining
attribution notices.

This directory is deliberately OUTSIDE version control. Do not commit it, and
do not redistribute these files without checking the license terms first.
""",
        encoding="utf-8")


def is_valid_nvidia_volume(path: Path) -> bool:
    """Return True when ``path`` is a readable ``(slices, height, width)`` uint8 ``.npy`` volume."""
    if not path.is_file():
        return False
    try:
        with path.open("rb") as handle:
            array = np.load(handle, allow_pickle=False)
        return (array.shape == (NVIDIA_SLICES, NVIDIA_HEIGHT, NVIDIA_WIDTH)
                and array.dtype == np.uint8)
    except (OSError, ValueError, EOFError):
        return False


@contextmanager
def _cache_lock(cache_dir: Path, *, timeout_s: float = 120.0):
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / ".download.lock").open("a+b") as lock:
        locked = False
        try:
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + timeout_s
                while True:
                    lock.seek(0)
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLOCK):
                            raise
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"timed out acquiring STBN cache lock: {cache_dir}"
                            ) from exc
                        time.sleep(0.1)
            else:
                import fcntl
                deadline = time.monotonic() + timeout_s
                while True:
                    try:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                            raise
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"timed out acquiring STBN cache lock: {cache_dir}"
                            ) from exc
                        time.sleep(0.1)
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


def download(cache_dir: Path | None = None, *, force: bool = False, keep_zip: bool = False,
             log: Callable[[str], None] = print) -> Path:
    """Serialize downloads and publication across processes sharing a cache."""
    cache_dir = Path(cache_dir) if cache_dir is not None else stbn_table.default_cache_dir()
    with _cache_lock(cache_dir):
        return _download_locked(cache_dir, force=force, keep_zip=keep_zip, log=log)


def _download_locked(cache_dir: Path | None = None, *, force: bool = False, keep_zip: bool = False,
             log: Callable[[str], None] = print) -> Path:
    """Fetch + convert the scalar STBN volume to where the trainer reads it; returns its ``.npy`` path."""
    cache_dir = Path(cache_dir) if cache_dir is not None else stbn_table.default_cache_dir()
    volume_path = stbn_table.nvidia_volume_path(cache_dir)
    log(LICENSE_WARNING)
    if is_valid_nvidia_volume(volume_path) and not force:
        log(f"[stbn] already present at {volume_path} - skipping "
            f"(use --force to re-download).")
        return volume_path

    zip_path = cache_dir / "download" / "STBN.zip"
    reused_zip = zip_path.is_file() and not force
    if not reused_zip:
        log(f"[stbn] downloading {ASSET_ZIP_URL}")
        _fetch(ASSET_ZIP_URL, zip_path, log)
    else:
        log(f"[stbn] reusing {zip_path}")

    log("[stbn] extracting the scalar 128x128x64 set ...")
    try:
        volume = extract_scalar_volume(zip_path)
    except (zipfile.BadZipFile, RuntimeError, OSError):
        if not reused_zip:
            raise
        log(f"[stbn] cached archive {zip_path} is unreadable; re-downloading...")
        zip_path.unlink(missing_ok=True)
        _fetch(ASSET_ZIP_URL, zip_path, log)
        volume = extract_scalar_volume(zip_path)

    assets = volume_path.parent
    assets.mkdir(parents=True, exist_ok=True)
    log(f"[stbn] fetching {LICENSE_URL}")
    _fetch(LICENSE_URL, assets / LICENSE_NAME, log, progress=False)
    _write_notice(assets, volume)
    # Write via .part + replace so an interrupted save never looks like a valid volume.
    volume_part = volume_path.with_name(volume_path.name + f".{uuid4().hex}.part")
    try:
        with volume_part.open("wb") as out:
            np.save(out, volume)
        volume_part.replace(volume_path)
    finally:
        volume_part.unlink(missing_ok=True)

    if not keep_zip:
        shutil.rmtree(zip_path.parent, ignore_errors=True)
    log(f"[stbn] done -> {volume_path}  {volume.shape} {volume.dtype}")
    return volume_path


def ensure_nvidia_volume(cache_dir: Path | None = None, *,
                         log: Callable[[str], None] = print) -> Path:
    """Return a verified NVIDIA scalar STBN volume path, downloading it if missing or corrupt."""
    target_dir = Path(cache_dir) if cache_dir is not None else stbn_table.default_cache_dir()
    volume_path = stbn_table.nvidia_volume_path(target_dir)
    if is_valid_nvidia_volume(volume_path):
        return volume_path
    return download(target_dir, force=volume_path.exists(), log=log)


def ensure_for_config(config: StbnConfig, *, cache_dir: Path | None = None,
                      log: Callable[[str], None] = print) -> Path | None:
    """Populate the default NVIDIA STBN cache on demand when ``config`` requires it."""
    if not config.enabled or config.source != SOURCE_NVIDIA or config.file_path:
        return None
    return ensure_nvidia_volume(cache_dir, log=log)
