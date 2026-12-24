# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Turn a folder of images into a COLMAP dataset ``load_colmap`` can open: extract, match, map
(glomap, built-in Slang global SfM, or colmap) and undistort to pinhole. Source images are never modified."""
from __future__ import annotations

import errno
import json
import math
import os
import shutil
import sqlite3
import threading
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic, perf_counter, sleep

import cv2
from PIL import Image

from trainer.backend.sfm import (
    CameraModelId, ReconstructionCancelledError, SlangGlobalMapper, read_colmap_sparse,
    undistort_sparse_model,
)
from trainer.backend.sfm.cancellation import check_cancelled
from trainer.data.colmap import _find_sparse_dir
from trainer.frontend.reconstruction.database import (
    IMAGE_EXTENSIONS, DatabaseState, reusable_database, source_images,
)
from trainer.frontend.reconstruction.provenance import (
    MANIFEST_NAME, MANIFEST_VERSION, executable_identity, file_digest, files_digest,
    files_stat, implementation_digest,
)
from trainer.frontend.reconstruction.tools import ProgressCallable, ReconTools, gpu_flag
from trainer.frontend.reconstruction.tools import run_tool as _run

VALID_MAPPERS = ("auto", "slang", "glomap", "colmap")

_MATCH_VERB = {"exhaustive": "exhaustive_matcher",
               "sequential": "sequential_matcher",
               "vocab_tree": "vocab_tree_matcher"}
# GLOMAP's bundled older COLMAP refuses these tables as COLMAP 4.x writes them.
_GLOMAP_DROP = ("descriptors", "pose_priors")


def _has_images(d: Path) -> bool:
    return d.is_dir() and any(f.suffix.lower() in IMAGE_EXTENSIONS for f in d.iterdir())


def classify_dataset(path: str | Path) -> str:
    """``"colmap"`` (a sparse model ``load_colmap`` can read), ``"images"``, or ``"unknown"``."""
    p = Path(path)
    if not p.is_dir():
        return "unknown"
    if _find_sparse_dir(p)[0] is not None:
        return "colmap"
    return "images" if _has_images(p) or _has_images(p / "images") else "unknown"


def _run_on_gpu_else_cpu(colmap: str, verb: str, args: list[str], cuda: bool,
                         progress: ProgressCallable, cancel_event: threading.Event | None) -> bool:
    """Ask for the GPU, then retry on the CPU (a CUDA build can still fail on a bad driver)."""
    check_cancelled(cancel_event)
    flag = gpu_flag(colmap, verb, cancel_event)
    for want in (["1", "0"] if cuda else ["0"]) if flag else [None]:
        extra = [flag, want] if want is not None else []
        progress(f"[recon] colmap {verb} (use_gpu={want or 'default'})")
        rc = _run([colmap, verb, *args, *extra], progress, cancel_event)
        if rc == 0:
            return True
        progress(f"[recon] colmap {verb} exited {rc}")
    return False


def _glomap_database(database: Path, workspace: Path, progress: ProgressCallable) -> Path:
    """A copy of ``database`` without ``_GLOMAP_DROP`` (or the original if copying fails).
    Replays colmap's own CREATE statements so the schema stays identical."""
    dst = workspace / "glomap.db"
    try:
        dst.unlink(missing_ok=True)
        con = sqlite3.connect(dst)
        try:
            con.execute("ATTACH DATABASE ? AS src", (str(database),))
            for kind, name, table, sql in con.execute(
                    "SELECT type, name, tbl_name, sql FROM src.sqlite_master "
                    "WHERE sql IS NOT NULL").fetchall():
                if table in _GLOMAP_DROP or name.startswith("sqlite_"):
                    continue
                con.execute(sql)
                if kind == "table":
                    con.execute(f'INSERT INTO main."{name}" SELECT * FROM src."{name}"')
            version = con.execute("PRAGMA src.user_version").fetchone()[0]
            con.execute(f"PRAGMA main.user_version = {int(version)}")
            con.commit()
        finally:
            con.close()
    except (sqlite3.Error, OSError) as e:
        progress(f"[recon] no glomap-compatible database copy ({e}); using the original")
        return database
    return dst


def _model_dir(sparse: Path) -> Path:
    return sparse / "0" if (sparse / "0").is_dir() else sparse


def _output_image_count(root: Path) -> int:
    sparse, fmt = _find_sparse_dir(root)
    if sparse is None:
        raise ValueError("missing complete sparse model")
    model = read_colmap_sparse(sparse, format=fmt)
    if len(model.images) < 2 or not model.points3d:
        raise ValueError("sparse model requires at least two images and one 3D point")
    if not all(math.isfinite(x) for point in model.points3d for x in point.xyz):
        raise ValueError("sparse model contains non-finite 3D points")
    images = (root / "images").resolve()
    names: set[Path] = set()
    to_check: list[tuple[Path, str, int, int]] = []
    for view in model.images:
        camera = model.cameras[view.camera_id]
        if (
            camera.model_id not in (CameraModelId.SIMPLE_PINHOLE, CameraModelId.PINHOLE)
            or not all(math.isfinite(p) for p in camera.params)
            or camera.params[0] <= 0
            or (camera.model_id == CameraModelId.PINHOLE and camera.params[1] <= 0)
            or not all(math.isfinite(x) for x in (*view.quat_wxyz, *view.trans))
            or math.hypot(*view.quat_wxyz) <= 0
        ):
            raise ValueError(f"invalid undistorted camera or pose for {view.name!r}")
        image = (images / view.name).resolve()
        if not image.is_relative_to(images) or image in names:
            raise ValueError(f"invalid or duplicate image path {view.name!r}")
        names.add(image)
        to_check.append((image, view.name, camera.width, camera.height))

    def _check_one_header(item: tuple[Path, str, int, int]) -> None:
        img_path, view_name, cam_w, cam_h = item
        with Image.open(img_path) as raster:
            if raster.size != (cam_w, cam_h):
                raise ValueError(f"image {view_name!r} does not match camera dimensions")

    if len(to_check) <= 4:
        for item in to_check:
            _check_one_header(item)
    else:
        from concurrent.futures import ThreadPoolExecutor

        workers = min(8, os.cpu_count() or 4, len(to_check))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_check_one_header, to_check):
                pass
    return len(model.images)


def _complete_output(out: Path) -> bool:
    try:
        _output_image_count(out)
    except (OSError, OverflowError, SyntaxError, ValueError, Image.DecompressionBombError):
        return False
    return True


@contextmanager
def _publication_lock(out: Path, *, timeout_s: float = 60.0) -> Iterator[None]:
    # Keep the lock file stable so concurrent processes lock the same inode.
    with out.with_name(f".{out.name}.lock").open("a+b") as lock:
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
                                f"timed out acquiring publication lock: {out}"
                            ) from exc
                        sleep(0.05)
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
                                f"timed out acquiring publication lock: {out}"
                            ) from exc
                        sleep(0.05)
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


def _output_identity(out: Path) -> tuple[int, int, int] | None:
    try:
        stat = out.lstat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns


def _matches_output(out: Path, request: dict) -> bool:
    try:
        manifest = json.loads((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(manifest, dict)
        and manifest.get("version") == MANIFEST_VERSION
        and manifest.get("request") == request
        and manifest.get("effective_mapper") == request["primary_mapper"]
        and _complete_output(out)
    )


def _publish(
    staged: Path, out: Path, previous_identity: tuple[int, int, int] | None,
    cancel_event: threading.Event | None,
) -> Path | None:
    """Commit this run while preserving an older output at a sibling path."""
    with _publication_lock(out):
        check_cancelled(cancel_event)
        if _output_identity(out) != previous_identity:
            raise FileExistsError(f"reconstruction destination changed during this run: {out}")
        if out.is_symlink():
            raise ValueError(f"reconstruction destination is a symlink: {out}")
        if previous_identity is None:
            staged.rename(out)
            return None
        if not out.is_dir():
            raise FileExistsError(f"reconstruction destination is not a directory: {out}")
        backup_kind = "previous" if _complete_output(out) else "incomplete"
        backup = Path(mkdtemp(prefix=f".{out.name}-{backup_kind}-", dir=out.parent))
        previous = backup / out.name
        try:
            out.rename(previous)
            try:
                staged.rename(out)
            except OSError:
                previous.rename(out)
                raise
        except OSError:
            if not previous.exists():
                backup.rmdir()
            raise
        return previous


def _run_slang_mapper(
    database: Path, images: Path, sparse: Path, *, backend: str, device, gpu_lock,
    progress: ProgressCallable, cancel_event: threading.Event | None,
    in_memory: bool = True,
):
    try:
        sfm = SlangGlobalMapper(device=device, backend=backend, gpu_lock=gpu_lock)
        return sfm.reconstruct(
            database,
            None if in_memory else sparse,
            image_dir=images,
            progress=progress,
            cancel_event=cancel_event,
        )
    except ReconstructionCancelledError:
        raise
    except (OSError, RuntimeError, ValueError, sqlite3.Error, cv2.error) as exc:
        progress(f"[recon] slang global mapper failed: {type(exc).__name__}: {exc}")
        progress(traceback.format_exc())
        return None


def _run_builtin_undistort(
    sparse: Path, images: Path, undist: Path, progress: ProgressCallable,
    cancel_event: threading.Event | None,
    *,
    src_model=None,
    sample_point_colors: bool = False,
    device=None,
    gpu_lock=None,
    backend: str | None = None,
) -> bool:
    try:
        undistort_sparse_model(
            _model_dir(sparse),
            images,
            undist,
            progress=progress,
            cancel_event=cancel_event,
            src_model=src_model,
            sample_point_colors=sample_point_colors,
            device=device,
            gpu_lock=gpu_lock,
            backend=backend,
        )
        return True
    except ReconstructionCancelledError:
        raise
    except (OSError, RuntimeError, ValueError, sqlite3.Error, cv2.error) as exc:
        progress(f"[recon] built-in undistortion failed: {type(exc).__name__}: {exc}")
        progress(traceback.format_exc())
        return False


def _primary_mapper(mapper: str, colmap: str | None, glomap: str | None) -> str:
    if mapper == "auto":
        return "glomap" if glomap is not None and colmap is not None else "slang"
    return mapper


def _image_root(dataset: Path) -> Path:
    images = dataset / "images"
    return images if images.is_dir() else dataset


def reconstruction_ready(tools: ReconTools, dataset: Path, mapper: str) -> bool:
    colmap, glomap = tools.resolve("colmap"), tools.resolve("glomap")
    if colmap is not None:
        return mapper != "glomap" or glomap is not None
    if _primary_mapper(mapper, colmap, glomap) != "slang":
        return False
    images = _image_root(dataset)
    excluded = dataset / "reconstruction" if images == dataset else None
    state, _ = reusable_database(dataset / "database.db", images, excluded=excluded)
    return state == "matched"


def reconstruct(
    tools: ReconTools,
    dataset_dir: str | Path,
    out_dir: str | Path,
    matcher: str = "exhaustive",
    progress: ProgressCallable = lambda _m: None,
    *,
    mapper: str = "auto",
    backend: str = "vulkan",
    device=None,
    gpu_lock=None,
    cancel_event: threading.Event | None = None,
    reuse_output: bool = True,
) -> Path | None:
    """Publish a complete COLMAP dataset. Pass reuse_output=False for a fresh run."""
    if mapper not in VALID_MAPPERS:
        raise ValueError(f"unknown mapper {mapper!r}; expected one of {VALID_MAPPERS}")
    check_cancelled(cancel_event)
    total_start = perf_counter()

    out, dataset = Path(out_dir), Path(dataset_dir)
    images = _image_root(dataset)
    out_path, dataset_path = out.resolve(), dataset.resolve()
    if (
        out.is_symlink()
        or dataset_path.is_relative_to(out_path)
        or (images != dataset and out_path.is_relative_to(images.resolve()))
    ):
        raise ValueError("reconstruction destination overlaps the source dataset")
    if matcher not in _MATCH_VERB:
        raise ValueError(f"unknown matcher {matcher!r}; expected one of {tuple(_MATCH_VERB)}")

    colmap, glomap = tools.resolve("colmap"), tools.resolve("glomap")
    primary = _primary_mapper(mapper, colmap, glomap)
    if (colmap is None and primary != "slang") or (primary == "glomap" and glomap is None):
        progress("[recon] selected mapper requires external tools - press 'Set up recon tools' first")
        return None

    names = source_images(images, excluded=out)
    if not names:
        progress("[recon] no source images found")
        return None
    progress(f"[recon] fingerprinting {len(names)} source images")
    start = perf_counter()
    image_stats = files_stat(images, names)
    image_stats_list = [[n, s, m, c] for n, s, m, c in image_stats]
    image_digest = files_digest(images, names, cancel_event)
    progress(f"[recon] fingerprinted source images in {perf_counter() - start:.2f} s")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        work = Path(tmp)
        existing_db = dataset / "database.db"
        database = work / "database.db"
        state: DatabaseState = "missing"
        db_message = ""
        if primary == "slang" and existing_db.is_file():
            progress("[recon] snapshotting and checking the existing COLMAP database")
            start = perf_counter()
            state, reason = reusable_database(
                existing_db, images, excluded=out, snapshot=database, cancel_event=cancel_event,
                include_descriptors=False, images_digest=image_digest,
            )
            progress(f"[recon] database preflight finished in {perf_counter() - start:.2f} s")
            if state == "missing":
                db_message = f"[recon] ignoring existing COLMAP database: {reason}"
            else:
                db_message = f"[recon] reusing features from {existing_db} [1/1]"
                if reason:
                    progress(f"[recon] {reason}")
        if state != "matched" and colmap is None:
            if db_message:
                progress(db_message)
            progress("[recon] no usable matched database - press 'Set up recon tools' first")
            return None

        input_db_digest = file_digest(database, cancel_event) if database.is_file() else None
        request = {
            "images_sha256": image_digest,
            "images_stat": image_stats_list,
            "num_input_images": len(names),
            "input_database_sha256": input_db_digest,
            "input_database_state": state,
            "requested_mapper": mapper,
            "primary_mapper": primary,
            "matcher": matcher,
            "backend": backend,
            "device": str(device.info.adapter_name) if device is not None else None,
            "recon_cuda": tools.recon_cuda,
            "colmap": executable_identity(colmap, cancel_event),
            "glomap": executable_identity(glomap, cancel_event) if primary == "glomap" else None,
            "implementation_sha256": implementation_digest(cancel_event),
        }
        identity_before = _output_identity(out)
        matched_before = identity_before is not None and reuse_output and _matches_output(out, request)
        with _publication_lock(out):
            previous_identity = _output_identity(out)
            cached = matched_before and previous_identity == identity_before
            check_cancelled(cancel_event)
        if cached:
            progress(f"[recon] output cache hit: {out} (mapper={primary})")
            progress("[stage] done")
            return out

        progress("[stage] start")
        progress(f"[recon] images={images} out={out} matcher={matcher} mapper={mapper}; "
                 f"{tools.summary(primary)}")
        if not _prepare_database(
            database, images, names, state, db_message, colmap=colmap,
            matcher=matcher, cuda=tools.recon_cuda, progress=progress, cancel_event=cancel_event,
        ):
            return None
        staged = _map_and_undistort(
            database, images, primary, colmap=colmap, glomap=glomap,
            allow_fallback=mapper == "auto", backend=backend, device=device, gpu_lock=gpu_lock,
            progress=progress, cancel_event=cancel_event,
            db_digest=input_db_digest if state == "matched" else None,
        )
        if staged is None:
            return None
        undist, effective_mapper, mapped_database_digest = staged

        progress("[stage] arrange")
        publish_dir = work / "dataset"
        (publish_dir / "sparse").mkdir(parents=True)
        try:
            _model_dir(undist / "sparse").rename(publish_dir / "sparse" / "0")
            (undist / "images").rename(publish_dir / "images")
            count = _output_image_count(publish_dir)
        except (OSError, OverflowError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            progress(f"[recon] invalid undistortion output: {exc}")
            return None
        if (
            source_images(images, excluded=out) != names
            or files_stat(images, names) != image_stats
            or files_digest(images, names, cancel_event) != image_digest
        ):
            progress("[recon] source images changed during reconstruction; retry with stable inputs")
            return None
        manifest = {
            "version": MANIFEST_VERSION,
            "request": request,
            "effective_mapper": effective_mapper,
            "fallback": effective_mapper != primary,
            "mapped_database_sha256": mapped_database_digest,
            "num_output_images": count,
        }
        (publish_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        backup = _publish(publish_dir, out, previous_identity, cancel_event)
        if backup is not None:
            progress(f"[recon] previous output preserved at {backup}")

    progress("[stage] done")
    progress(f"[recon] DONE -> {out / 'sparse' / '0'} ({count} images, mapper={effective_mapper})")
    progress(f"{perf_counter() - total_start:.2f} s total reconstruction runtime")
    return out


def _prepare_database(
    database: Path, images: Path, names: set[str], state: DatabaseState, db_message: str, *,
    colmap: str | None, matcher: str, cuda: bool, progress: ProgressCallable,
    cancel_event: threading.Event | None,
) -> bool:
    check_cancelled(cancel_event)
    progress("[stage] features")
    if db_message:
        progress(db_message)
    db_args = ["--database_path", str(database)]
    if state == "missing":
        assert colmap is not None
        image_list = database.with_name("image-list.txt")
        image_list.write_text("".join(f"{name}\n" for name in sorted(names)), encoding="utf-8")
        if not _run_on_gpu_else_cpu(
            colmap, "feature_extractor",
            [*db_args, "--image_path", str(images), "--image_list_path", str(image_list)],
            cuda, progress, cancel_event,
        ):
            progress("[recon] feature extraction FAILED")
            return False

    progress("[stage] matching")
    if state == "matched":
        progress("[recon] reusing matched view graph [1/1]")
    else:
        assert colmap is not None
        verb = _MATCH_VERB[matcher]
        if not _run_on_gpu_else_cpu(colmap, verb, db_args, cuda, progress, cancel_event):
            progress(f"[recon] {verb} FAILED")
            return False

    if not database.is_file():
        progress("[recon] features and matching produced no COLMAP database")
        return False
    return True


def _map_and_undistort(
    database: Path, images: Path, primary: str, *, colmap: str | None, glomap: str | None,
    allow_fallback: bool, backend: str, device, gpu_lock, progress: ProgressCallable,
    cancel_event: threading.Event | None,
    db_digest: str | None = None,
) -> tuple[Path, str, str] | None:
    work = database.parent
    check_cancelled(cancel_event)
    progress("[stage] mapping")
    sparse = work / "sparse"
    sparse.mkdir()
    map_args = ["--image_path", str(images), "--output_path", str(sparse)]
    effective_mapper = primary
    if db_digest is None:
        db_digest = file_digest(database, cancel_event)
    mapped_database_digest = db_digest
    slang_src_model = None
    if primary == "slang":
        slang_res = _run_slang_mapper(
            database, images, sparse, backend=backend, device=device,
            gpu_lock=gpu_lock, progress=progress, cancel_event=cancel_event,
        )
        if isinstance(slang_res, bool):
            mapped = slang_res and _has_sparse_model(sparse)
        elif slang_res is not None and getattr(slang_res, "sparse_model", None) is not None:
            slang_src_model = slang_res.sparse_model
            mapped = True
        elif slang_res is not None:
            mapped = _has_sparse_model(sparse)
        else:
            mapped = False
    elif primary == "glomap":
        assert glomap is not None
        mapped_database = _glomap_database(database, work, progress)
        if mapped_database != database:
            mapped_database_digest = file_digest(mapped_database, cancel_event)
        mapped = _run([glomap, "mapper", "--database_path", str(mapped_database), *map_args],
                      progress, cancel_event) == 0 and _has_sparse_model(sparse)
    else:
        assert colmap is not None
        mapped = _run([colmap, "mapper", "--database_path", str(database), *map_args],
                      progress, cancel_event) == 0

    if not mapped and colmap is not None and allow_fallback and primary != "colmap":
        progress("[recon] mapping failed; falling back to colmap's incremental mapper")
        shutil.rmtree(sparse)
        sparse.mkdir()
        effective_mapper = "colmap"
        mapped_database_digest = db_digest
        mapped = _run([colmap, "mapper", "--database_path", str(database), *map_args],
                      progress, cancel_event) == 0
    if not mapped or (slang_src_model is None and not _has_sparse_model(sparse)):
        progress("[recon] mapping produced no reconstruction")
        return None

    check_cancelled(cancel_event)
    progress("[stage] undistort")
    undist = work / "undistort"
    undist.mkdir()
    if effective_mapper == "slang":
        if slang_src_model is not None:
            ok = _run_builtin_undistort(
                sparse, images, undist, progress, cancel_event,
                src_model=slang_src_model, sample_point_colors=True,
                device=device, gpu_lock=gpu_lock, backend=backend,
            )
        else:
            ok = _run_builtin_undistort(sparse, images, undist, progress, cancel_event)
    else:
        assert colmap is not None
        ok = _run(
            [colmap, "image_undistorter", "--image_path", str(images),
             "--input_path", str(_model_dir(sparse)), "--output_path", str(undist),
             "--output_type", "COLMAP"],
            progress, cancel_event,
        ) == 0
    if not ok:
        progress("[recon] undistortion FAILED")
        return None
    return undist, effective_mapper, mapped_database_digest


def _has_sparse_model(sparse: Path) -> bool:
    model = _model_dir(sparse)
    return any(
        all((model / f"{stem}.{ext}").is_file() for stem in ("cameras", "images", "points3D"))
        for ext in ("bin", "txt")
    )
