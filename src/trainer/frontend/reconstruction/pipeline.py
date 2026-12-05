# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Turn a folder of images or a video into a COLMAP dataset ``load_colmap`` can open:
(sharp keyframe selection ->) extract, match, map (glomap, else colmap) and undistort to pinhole.
Source files are never modified."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from trainer.data.colmap import _find_sparse_dir
from trainer.data.video import (
    MANIFEST_FILENAME,
    SelectionConfig,
    extract_keyframes,
    is_video_file,
    resolve_video_path,
)
from trainer.frontend.reconstruction.tools import ReconTools, gpu_flag

ProgressCallable = Callable[[str], None]

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_MATCH_VERB = {"exhaustive": "exhaustive_matcher",
               "sequential": "sequential_matcher",
               "vocab_tree": "vocab_tree_matcher"}
# GLOMAP's bundled older COLMAP refuses these tables as COLMAP 4.x writes them.
_GLOMAP_DROP = ("descriptors", "pose_priors")


def _has_images(d: Path) -> bool:
    return d.is_dir() and any(f.suffix.lower() in _IMAGE_EXTS for f in d.iterdir())


def classify_dataset(path: str | Path) -> str:
    """``"colmap"``, ``"images"``, ``"video"``, or ``"unknown"``."""
    p = Path(path)
    if is_video_file(p):
        return "video"
    if not p.is_dir():
        return "unknown"
    if _find_sparse_dir(p)[0] is not None:
        return "colmap"
    if _has_images(p) or _has_images(p / "images"):
        return "images"
    return "video" if resolve_video_path(p) is not None else "unknown"


def video_workspace_dir(video_path: str | Path) -> Path:
    """Derived sibling directory holding ``frames/`` and ``reconstruction/`` for a video."""
    p = Path(video_path)
    stem_dir = p.with_suffix("") if p.suffix else p.parent / f"{p.name}_video"
    if stem_dir.exists() and not stem_dir.is_dir():
        stem_dir = p.parent / f"{p.stem}_video"
    return stem_dir


def default_reconstruction_dir(source: str | Path) -> Path:
    """Default COLMAP output folder for an image directory or video source."""
    video = resolve_video_path(source)
    if video is not None:
        return video_workspace_dir(video) / "reconstruction"
    return Path(source) / "reconstruction"


def _run(cmd: list[str], progress: ProgressCallable) -> int:
    """Run a tool, relaying its output line by line. Arg list, never a shell string."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        progress(line.rstrip())
    return proc.wait()


def _run_on_gpu_else_cpu(colmap: str, verb: str, args: list[str], cuda: bool,
                         progress: ProgressCallable) -> bool:
    """Ask for the GPU, then retry on the CPU (a CUDA build can still fail on a bad driver)."""
    flag = gpu_flag(colmap, verb)
    for want in (["1", "0"] if cuda else ["0"]) if flag else [None]:
        extra = [flag, want] if want is not None else []
        progress(f"[recon] colmap {verb} (use_gpu={want or 'default'})")
        rc = _run([colmap, verb, *args, *extra], progress)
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


def _fresh(d: Path) -> Path:
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _model_dir(sparse: Path) -> Path:
    """Pick the largest reconstructed sub-model under ``sparse`` (or ``sparse`` itself)."""
    submodels = [d for d in sorted(sparse.iterdir())
                 if d.is_dir() and any(d.glob("cameras.*"))] if sparse.is_dir() else []
    if not submodels:
        return sparse
    return max(
        submodels,
        key=lambda d: (sum(f.stat().st_size for f in d.glob("images.*")), d.name == "0"),
    )


def _video_cache_valid(video_path: Path, frames_dir: Path,
                       config: SelectionConfig) -> bool:
    manifest_path = frames_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stat = video_path.resolve().stat()
        src = manifest.get("source") or {}
        return (src.get("size_bytes") == int(stat.st_size)
                and src.get("mtime_ns") == int(stat.st_mtime_ns)
                and manifest.get("config") == asdict(config))
    except (OSError, ValueError, TypeError):
        return False


def reconstruct(tools: ReconTools, dataset_dir: str | Path, out_dir: str | Path,
                matcher: str = "exhaustive",
                *,
                video_config: SelectionConfig | None = None,
                progress: ProgressCallable = lambda _m: None) -> Path | None:
    """images or video -> ``<out_dir>/sparse/0`` + ``<out_dir>/images``; None on failure.
    Idempotent: an ``out_dir`` that already holds a matching sparse model is returned as is."""
    out, dataset = Path(out_dir), Path(dataset_dir)
    video = resolve_video_path(dataset)
    cfg = video_config or SelectionConfig()
    frames_dir = (out.parent / "frames") if video is not None else None

    if classify_dataset(out) == "colmap":
        if video is None or (frames_dir is not None and _video_cache_valid(video, frames_dir, cfg)):
            progress(f"[recon] {out} already reconstructed; skipping")
            return out

    colmap = tools.resolve("colmap")
    if colmap is None:
        progress("[recon] no colmap - press 'Set up recon tools' first")
        return None

    progress("[stage] start")
    feature_extra: list[str] = []
    if video is not None:
        assert frames_dir is not None
        progress("[stage] frames")
        progress(f"[recon] analyzing video {video.name} (max_frames={cfg.max_frames})")
        try:
            extraction = extract_keyframes(
                video,
                frames_dir,
                cfg,
                progress=lambda done, total: progress(f"[recon] video frames [{done}/{total}]"),
            )
        except Exception as exc:  # noqa: BLE001
            progress(f"[recon] video frame extraction FAILED: {exc}")
            return None
        manifest = json.loads(extraction.manifest_path.read_text(encoding="utf-8"))
        summary = manifest["summary"]
        progress(
            f"[recon] selected {summary['selected_count']}/{manifest['video']['total_frames']} "
            f"sharp keyframes (discarded {summary['discarded_blurry_count']} blurry, "
            f"{summary['discarded_redundant_count']} redundant)"
        )
        images = extraction.frames_dir
        feature_extra = ["--ImageReader.single_camera", "1"]
    else:
        images = dataset / "images" if (dataset / "images").is_dir() else dataset

    work = _fresh(out / "_recon_work")
    database, sparse = work / "database.db", work / "sparse"
    sparse.mkdir()
    progress(f"[recon] images={images} out={out} matcher={matcher}; {tools.summary()}")

    progress("[stage] features")
    if not _run_on_gpu_else_cpu(colmap, "feature_extractor",
                                ["--database_path", str(database),
                                 "--image_path", str(images),
                                 *feature_extra],
                                tools.recon_cuda, progress):
        progress("[recon] feature extraction FAILED")
        return None

    progress("[stage] matching")
    verb = _MATCH_VERB.get(matcher, _MATCH_VERB["exhaustive"])
    if not _run_on_gpu_else_cpu(colmap, verb, ["--database_path", str(database)],
                                tools.recon_cuda, progress):
        progress(f"[recon] {verb} FAILED")
        return None

    progress("[stage] mapping")
    glomap = tools.resolve("glomap")
    rc = 1
    if glomap is not None:
        rc = _run([glomap, "mapper",
                   "--database_path", str(_glomap_database(database, work, progress)),
                   "--image_path", str(images), "--output_path", str(sparse)], progress)
        if rc != 0:
            progress(f"[recon] glomap mapper failed (rc={rc}); using colmap's mapper")
    if rc != 0:
        rc = _run([colmap, "mapper", "--database_path", str(database),
                   "--image_path", str(images), "--output_path", str(sparse)], progress)
    if rc != 0 or not any(sparse.rglob("cameras.*")):
        progress("[recon] mapping produced no reconstruction")
        return None

    progress("[stage] undistort")
    undist = _fresh(work / "undistort")
    if _run([colmap, "image_undistorter", "--image_path", str(images),
             "--input_path", str(_model_dir(sparse)), "--output_path", str(undist),
             "--output_type", "COLMAP"], progress) != 0:
        progress("[recon] undistortion FAILED")
        return None

    progress("[stage] arrange")
    model = _model_dir(undist / "sparse")
    final_sparse, final_images = _fresh(out / "sparse" / "0"), _fresh(out / "images")
    for f in model.iterdir():
        shutil.copy2(f, final_sparse / f.name)
    n = 0
    for f in (undist / "images").iterdir():
        if f.is_file():
            shutil.copy2(f, final_images / f.name)
            n += 1
    shutil.rmtree(work, ignore_errors=True)
    progress("[stage] done")
    progress(f"[recon] DONE -> {final_sparse} ({n} images)")
    return out
