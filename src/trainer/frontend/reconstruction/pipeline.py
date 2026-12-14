# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Turn a folder of photos or 360-degree panoramas into a COLMAP dataset ``load_colmap`` can open.

Supports standard perspective image sets (extract -> match -> map -> undistort) as well as
360-degree equirectangular panorama collections (virtual pinhole rig + Voronoi masks ->
COLMAP rig configuration -> rig-verified matching -> fixed-rig SfM). Source images are never
modified.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from trainer.data.colmap import _find_sparse_dir
from trainer.data.image_io import has_supported_images
from trainer.data.panorama import (
    PanoramaConfig,
    PanoramaLayout,
    detect_panorama_folder,
    render_panorama_rig,
)
from trainer.frontend.reconstruction.tools import ReconTools, gpu_flag

ProgressCallable = Callable[[str], None]

_MATCH_VERB = {"exhaustive": "exhaustive_matcher",
               "sequential": "sequential_matcher",
               "vocab_tree": "vocab_tree_matcher"}
# GLOMAP's bundled older COLMAP refuses these tables as COLMAP 4.x writes them.
_GLOMAP_DROP = ("descriptors", "pose_priors")
# COLMAP launches matcher + verifier pools concurrently (2x threads). Bundled Windows OpenBLAS
# crashes (0xC0000005) if concurrent callers exceed its compiled NUM_THREADS table (32/64).
_MAX_COLMAP_THREADS = 16
_NUM_THREADS_FLAG = re.compile(r"--(?:[\w]+\.)?num_threads\b")


def _has_images(d: Path) -> bool:
    return has_supported_images(d)


def _image_source_dir(dataset: Path) -> Path:
    images_sub = dataset / "images"
    return images_sub if images_sub.is_dir() else dataset


def classify_dataset(path: str | Path) -> str:
    """``"colmap"`` (a sparse model ``load_colmap`` can read), ``"images"``, or ``"unknown"``."""
    p = Path(path)
    if not p.is_dir():
        return "unknown"
    if _find_sparse_dir(p)[0] is not None:
        return "colmap"
    return "images" if _has_images(p) or _has_images(p / "images") else "unknown"


def is_panorama_dataset(path: str | Path) -> bool:
    """True when a raw image folder contains 360-degree equirectangular panoramas."""
    p = Path(path)
    if not p.is_dir():
        return False
    return detect_panorama_folder(_image_source_dir(p))


def _subprocess_env() -> dict[str, str]:
    """Keep BLAS/OpenMP single-threaded inside each COLMAP worker thread."""
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def _colmap_num_threads() -> int:
    return max(1, min(os.cpu_count() or 8, _MAX_COLMAP_THREADS))


def _run(cmd: list[str], progress: ProgressCallable) -> int:
    """Run a tool, relaying its output line by line. Arg list, never a shell string."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, errors="replace", env=_subprocess_env())
    assert proc.stdout is not None
    for line in proc.stdout:
        progress(line.rstrip())
    return proc.wait()


@lru_cache(maxsize=64)
def _probe_help(exe: str, verb: str) -> str:
    try:
        res = subprocess.run([exe, verb, "--help"], capture_output=True,
                             text=True, timeout=60, errors="replace", check=False,
                             env=_subprocess_env())
    except (OSError, subprocess.SubprocessError):
        return ""
    return (res.stdout or "") + (res.stderr or "")


def _supports_command(exe: str, verb: str) -> bool:
    help_text = _probe_help(exe, verb)
    return bool(help_text) and "not recognized" not in help_text.lower() and "--database_path" in help_text


def _supports_flag(exe: str, verb: str, flag: str) -> bool:
    return flag in _probe_help(exe, verb)


def _thread_flags(exe: str, verb: str) -> list[str]:
    """Cap COLMAP worker thread flags to stay safely below bundled OpenBLAS thread limits."""
    help_text = _probe_help(exe, verb)
    if not help_text:
        return []
    count = str(_colmap_num_threads())
    flags: list[str] = []
    seen: set[str] = set()
    for flag in _NUM_THREADS_FLAG.findall(help_text):
        if flag not in seen:
            seen.add(flag)
            flags.extend([flag, count])
    return flags


def _run_step_gpu_or_cpu(colmap: str, verb: str, args: list[str], cuda: bool,
                         progress: ProgressCallable) -> tuple[bool, bool]:
    """Try GPU when requested, then retry on CPU. Returns ``(succeeded, used_gpu)``."""
    flag = gpu_flag(colmap, verb)
    thread_args = _thread_flags(colmap, verb)
    for want in (["1", "0"] if cuda else ["0"]) if flag else [None]:
        extra = [flag, want] if want is not None else []
        progress(f"[recon] colmap {verb} (use_gpu={want or 'default'})")
        rc = _run([colmap, verb, *args, *thread_args, *extra], progress)
        if rc == 0:
            return True, want == "1"
        progress(f"[recon] colmap {verb} exited {rc}")
    return False, False


def _run_on_gpu_else_cpu(colmap: str, verb: str, args: list[str], cuda: bool,
                         progress: ProgressCallable) -> bool:
    """Ask for the GPU, then retry on the CPU (a CUDA build can still fail on a bad driver)."""
    ok, _used_gpu = _run_step_gpu_or_cpu(colmap, verb, args, cuda, progress)
    return ok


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
    """Select the largest reconstructed model directory under ``sparse`` (usually ``sparse/0``)."""
    candidates: list[Path] = []
    if any(sparse.glob("cameras.*")):
        candidates.append(sparse)
    for child in sorted(sparse.iterdir()):
        if child.is_dir() and any(child.glob("cameras.*")):
            candidates.append(child)
    if not candidates:
        return sparse / "0"

    def model_weight(d: Path) -> tuple[int, str]:
        for name in ("images.bin", "images.txt", "points3D.bin", "points3D.txt"):
            p = d / name
            if p.is_file():
                return (p.stat().st_size, d.name)
        return (0, d.name)

    return max(candidates, key=model_weight)


def _copy_image_tree(src_root: Path, dst_root: Path) -> int:
    """Copy every file under ``src_root`` into ``dst_root``, preserving nested subfolders."""
    copied = 0
    for src in sorted(src_root.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return copied


def _reconstruct_panorama(
    tools: ReconTools,
    colmap: str,
    images: Path,
    out: Path,
    work: Path,
    *,
    matcher: str,
    pano_layout: PanoramaLayout,
    pano_fov: float,
    max_pano_face_size: int | None,
    progress: ProgressCallable,
) -> Path | None:
    """Reconstruct 360-degree equirectangular panoramas via a virtual pinhole camera rig."""
    database = work / "database.db"
    sparse = work / "sparse"
    sparse.mkdir()
    rig_images = work / "rig_images"
    rig_masks = work / "rig_masks"

    progress("[stage] panorama")
    progress(f"[recon] detected 360-degree panoramas; projecting virtual rig ({pano_layout}, fov={pano_fov:g} deg)")
    try:
        rig_config, views, rendered_count = render_panorama_rig(
            images,
            rig_images,
            rig_masks,
            config=PanoramaConfig(layout=pano_layout, fov_deg=pano_fov),
            max_face_size=max_pano_face_size,
            exclude=(out,),
            progress=progress,
        )
    except (OSError, ValueError) as exc:
        progress(f"[recon] panorama projection FAILED: {exc}")
        return None
    progress(f"[recon] rendered {rendered_count} virtual pinhole views across {len(views)} rig cameras")

    rig_config_path = work / "rig_config.json"
    rig_config_path.write_text(json.dumps(rig_config, indent=2), encoding="utf-8")

    first_view = views[0]
    cam_params = f"{first_view.fx:.6f},{first_view.cx:.6f},{first_view.cy:.6f}"

    progress("[stage] features")
    extract_args = [
        "--database_path", str(database),
        "--image_path", str(rig_images),
        "--ImageReader.camera_model", "SIMPLE_PINHOLE",
        "--ImageReader.camera_params", cam_params,
        "--ImageReader.single_camera_per_folder", "1",
        "--ImageReader.mask_path", str(rig_masks),
    ]
    ok, cuda_active = _run_step_gpu_or_cpu(colmap, "feature_extractor", extract_args,
                                           tools.recon_cuda, progress)
    if not ok:
        progress("[recon] feature extraction FAILED")
        return None

    rig_configured = False
    if _supports_command(colmap, "rig_configurator"):
        progress("[recon] configuring panoramic rig geometry in COLMAP database")
        rc_rig = _run([colmap, "rig_configurator",
                       "--database_path", str(database),
                       "--rig_config_path", str(rig_config_path)], progress)
        if rc_rig == 0:
            rig_configured = True
        else:
            progress(f"[recon] rig_configurator exited {rc_rig}; continuing without rig constraints")

    progress("[stage] matching")
    verb = _MATCH_VERB.get(matcher, _MATCH_VERB["exhaustive"])
    match_args = ["--database_path", str(database)]
    if rig_configured:
        if _supports_flag(colmap, verb, "--FeatureMatching.rig_verification"):
            match_args.extend(["--FeatureMatching.rig_verification", "1"])
        if _supports_flag(colmap, verb, "--FeatureMatching.skip_image_pairs_in_same_frame"):
            match_args.extend(["--FeatureMatching.skip_image_pairs_in_same_frame", "1"])
    ok, cuda_active = _run_step_gpu_or_cpu(colmap, verb, match_args, cuda_active, progress)
    if not ok:
        progress(f"[recon] {verb} FAILED")
        return None

    progress("[stage] mapping")
    rc = 1
    # Prefer COLMAP 4's rig-aware global_mapper when available, falling back to incremental mapper.
    if rig_configured and _supports_command(colmap, "global_mapper"):
        global_args = [
            colmap, "global_mapper",
            "--database_path", str(database),
            "--image_path", str(rig_images),
            "--output_path", str(sparse),
            "--GlobalMapper.refine_sensor_from_rig", "0",
            "--GlobalMapper.ba_refine_focal_length", "0",
            "--GlobalMapper.ba_refine_principal_point", "0",
            "--GlobalMapper.ba_refine_extra_params", "0",
            *_thread_flags(colmap, "global_mapper"),
        ]
        if not cuda_active:
            if _supports_flag(colmap, "global_mapper", "--GlobalMapper.gp_use_gpu"):
                global_args.extend(["--GlobalMapper.gp_use_gpu", "0"])
            if _supports_flag(colmap, "global_mapper", "--GlobalMapper.ba_ceres_use_gpu"):
                global_args.extend(["--GlobalMapper.ba_ceres_use_gpu", "0"])
        rc = _run(global_args, progress)
        if rc != 0 or not any(sparse.rglob("cameras.*")):
            progress(f"[recon] colmap global_mapper failed (rc={rc}); falling back to incremental mapper")
            rc = 1

    if rc != 0:
        mapper_args = [
            colmap, "mapper",
            "--database_path", str(database),
            "--image_path", str(rig_images),
            "--output_path", str(sparse),
            "--Mapper.ba_refine_focal_length", "0",
            "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", "0",
            *_thread_flags(colmap, "mapper"),
        ]
        if rig_configured and _supports_flag(colmap, "mapper", "--Mapper.ba_refine_sensor_from_rig"):
            mapper_args.extend(["--Mapper.ba_refine_sensor_from_rig", "0"])
        rc = _run(mapper_args, progress)

    if rc != 0 or not any(sparse.rglob("cameras.*")):
        progress("[recon] panoramic mapping produced no reconstruction")
        return None

    # Virtual views are already distortion-free SIMPLE_PINHOLE, so no undistort step is needed.
    progress("[stage] arrange")
    model = _model_dir(sparse)
    final_sparse, final_images = _fresh(out / "sparse" / "0"), _fresh(out / "images")
    for f in model.iterdir():
        if f.is_file():
            shutil.copy2(f, final_sparse / f.name)
    n = _copy_image_tree(rig_images, final_images)
    shutil.rmtree(work, ignore_errors=True)
    progress("[stage] done")
    progress(f"[recon] DONE (360 panorama rig) -> {final_sparse} ({n} virtual pinhole views)")
    return out


def reconstruct(tools: ReconTools, dataset_dir: str | Path, out_dir: str | Path,
                matcher: str = "exhaustive",
                progress: ProgressCallable = lambda _m: None,
                *,
                input_mode: str = "auto",
                pano_layout: PanoramaLayout | str = PanoramaLayout.RINGS,
                pano_fov: float = 90.0,
                max_pano_face_size: int | None = None) -> Path | None:
    """images -> ``<out_dir>/sparse/0`` + ``<out_dir>/images``; None on failure.

    Idempotent: an ``out_dir`` that already holds a sparse model is returned as is.
    ``input_mode`` may be ``"auto"`` (detect 360-degree equirectangular panoramas),
    ``"pinhole"`` (standard perspective photos), or ``"panorama"`` (force panoramic rig SfM).
    """
    out, dataset = Path(out_dir), Path(dataset_dir)
    if classify_dataset(out) == "colmap":
        progress(f"[recon] {out} already reconstructed; skipping")
        return out
    colmap = tools.resolve("colmap")
    if colmap is None:
        progress("[recon] no colmap - press 'Set up recon tools' first")
        return None

    images = _image_source_dir(dataset)
    work = _fresh(out / "_recon_work")
    progress("[stage] start")
    progress(f"[recon] images={images} out={out} matcher={matcher} mode={input_mode}; {tools.summary()}")

    if input_mode not in ("auto", "pinhole", "panorama"):
        raise ValueError(f"unsupported reconstruction input_mode {input_mode!r}")
    use_panorama = (
        input_mode == "panorama"
        or (input_mode == "auto" and detect_panorama_folder(images, exclude=(out,)))
    )
    if use_panorama:
        return _reconstruct_panorama(
            tools, colmap, images, out, work,
            matcher=matcher,
            pano_layout=PanoramaLayout(pano_layout),
            pano_fov=float(pano_fov),
            max_pano_face_size=max_pano_face_size,
            progress=progress,
        )

    database, sparse = work / "database.db", work / "sparse"
    sparse.mkdir()

    progress("[stage] features")
    ok, cuda_active = _run_step_gpu_or_cpu(colmap, "feature_extractor",
                                           ["--database_path", str(database),
                                            "--image_path", str(images)],
                                           tools.recon_cuda, progress)
    if not ok:
        progress("[recon] feature extraction FAILED")
        return None

    progress("[stage] matching")
    verb = _MATCH_VERB.get(matcher, _MATCH_VERB["exhaustive"])
    if not _run_on_gpu_else_cpu(colmap, verb, ["--database_path", str(database)],
                                cuda_active, progress):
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
                   "--image_path", str(images), "--output_path", str(sparse),
                   *_thread_flags(colmap, "mapper")], progress)
    if rc != 0 or not any(sparse.rglob("cameras.*")):
        progress("[recon] mapping produced no reconstruction")
        return None

    progress("[stage] undistort")
    undist = _fresh(work / "undistort")
    if _run([colmap, "image_undistorter", "--image_path", str(images),
             "--input_path", str(_model_dir(sparse)), "--output_path", str(undist),
             "--output_type", "COLMAP",
             *_thread_flags(colmap, "image_undistorter")], progress) != 0:
        progress("[recon] undistortion FAILED")
        return None

    progress("[stage] arrange")
    model = _model_dir(undist / "sparse")
    final_sparse, final_images = _fresh(out / "sparse" / "0"), _fresh(out / "images")
    for f in model.iterdir():
        if f.is_file():
            shutil.copy2(f, final_sparse / f.name)
    n = _copy_image_tree(undist / "images", final_images)
    shutil.rmtree(work, ignore_errors=True)
    progress("[stage] done")
    progress(f"[recon] DONE -> {final_sparse} ({n} images)")
    return out
