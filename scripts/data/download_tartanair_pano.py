# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Download 360-degree equirectangular panorama scenes from COLMAP's TartanAir V2 subset.

Distributed under Creative Commons Attribution 4.0 (CC BY 4.0) by CMU AirLab and
packaged as SHA-256-verified shards by the COLMAP project. Converts each downloaded
scene into a standard COLMAP ``EQUIRECTANGULAR`` dataset (``images/`` + ``sparse/0/``)
ready for direct 3DGS training or raw-panorama SfM reconstruction.

    python scripts/data/download_tartanair_pano.py --scene ArchVizTinyHouseDay-easy-P006
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

from _dataset_fetch import (
    default_datasets_dir,
    dirs_present,
    extract_tar_safely,
    sha256_file,
    stream_to_file,
)

RELEASE_BASE_URL = (
    "https://github.com/colmap/colmap/releases/download/datasets-tartanair-v2-v1"
)

# Verified SHA-256 digests from colmap/colmap benchmark/reconstruction/evaluation/tartanair/tartanair_v2_checksums.json.
SHARD_CHECKSUMS: dict[int, str] = {
    0: "8b568dc7a500aef3db264c25429a18d480ee6096649500e57d26781908becd15",
    1: "6f3e3afe8a165d4ac0d1659cd3b914e2ef1d3ac743979fc2be0cc352afbe5e93",
    2: "dcd2cb7827380739453d9b5a1c1fde87129af730fb06fa7b39c6862fa5ee68d7",
    3: "9ec41dbdebb71f39cbc6371cdff9e030d69b46e9c0b0b3b0606ee0592dee5c84",
    4: "2016368a85bf13e0081f6f7897326b3a93bb5a71f598c61624904d02a5f834e8",
    5: "48ac3a98b4aa92f3697928b2ce70fad9f978662410cb1fd0fbc6b8bc612d5082",
    6: "90252bb06847dd804684bcc9588d2590685d3ff0cadd0fa17eda4573fa86fe21",
    7: "488cb15992b71f8dd1ed52f93e9ccb88d3aae3081e6de12ef755ec6b9710aa29",
    8: "9828a49bb69a99bbe1aadbb8543ebdabf6faac32ed46d5160149a47857e860ee",
    9: "9ace09456249a6f53fbbfe5baab39a3190c230b33b52a9094f746dd14204f217",
    10: "0658434a25c9ff22fb4624c63562fa896d7ec81dd66bfe99dd8b31ee8d8fb5fd",
    11: "caadbd918a6a9d6d72f9d28297748c8b72c56416b02d14ac10ec4eaa1d72dc27",
    12: "c7fe035a0257b74e71297b2571ba0f9028b8b81e47978a9dc4cc8790af9ccce0",
}

# Curated subset of architectural / indoor / urban scenes in shard 2 (~451 MB total).
SHARD_2_SCENES: tuple[str, ...] = (
    "Sewerage-easy-P008",
    "Sewerage-hard-P010",
    "AmericanDiner-hard-P002",
    "ArchVizTinyHouseDay-easy-P006",
    "ArchVizTinyHouseDay-hard-P003",
    "ArchVizTinyHouseNight-easy-P006",
    "CountryHouse-hard-P004",
    "House-easy-P000",
)

DEFAULT_SCENE = "ArchVizTinyHouseDay-easy-P006"

LICENSE_NOTICE = (
    "TartanAir V2 is licensed under CC BY 4.0 (CMU AirLab, https://tartanair.org/). "
    "Cite Wenshan Wang et al., 'TartanAir: A Dataset to Push the Limits of Visual SLAM', IROS 2020."
)

# TartanAir equirectangular convention (verified from colmap benchmark/evaluation/tartanair):
# +X is NED forward, +Y is down, +Z is left.
_NED_FROM_COLMAP = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
_COLMAP_EQUIRECT_MODEL_ID = 17


def _quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw / np.linalg.norm(q_xyzw))
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(R, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def _equirect_rays(width: int, height: int, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.arange(0, width, stride, dtype=np.float64) + 0.5
    ys = np.arange(0, height, stride, dtype=np.float64) + 0.5
    u, v = np.meshgrid(xs / width, ys / height)
    yaw = (2.0 * u - 1.0) * np.pi
    pitch = (1.0 - 2.0 * v) * (np.pi * 0.5)
    cos_p = np.cos(pitch)
    rays = np.column_stack([
        (np.sin(yaw) * cos_p).ravel(),
        (-np.sin(pitch)).ravel(),
        (np.cos(yaw) * cos_p).ravel(),
    ])
    return rays, u.ravel(), v.ravel()


def build_colmap_equirectangular_sparse(
    scene_dir: Path,
    *,
    max_init_points: int = 60_000,
    min_depth_m: float = 0.25,
    max_depth_m: float = 80.0,
) -> tuple[int, int]:
    """Write ``sparse/0/{cameras,images,points3D}.bin`` from TartanAir ``scene.json``, ``poses.txt``, and ``depth/``."""
    metadata = json.loads((scene_dir / "scene.json").read_text(encoding="utf-8"))
    width, height = (int(v) for v in metadata["image_size"])
    depth_scale = float(metadata.get("depth_scale", 8.0))

    pose_by_frame: dict[int, np.ndarray] = {}
    for line in (scene_dir / "poses.txt").read_text(encoding="ascii").splitlines():
        parts = line.split()
        if parts:
            pose_by_frame[int(parts[0])] = np.array([float(x) for x in parts[1:8]], dtype=np.float64)

    frames = metadata["frames"]
    world_from_cams: list[tuple[np.ndarray, np.ndarray]] = []
    cam_from_worlds: list[tuple[np.ndarray, np.ndarray]] = []
    for frame in frames:
        pose = pose_by_frame[int(frame["source_frame"])]
        t_ned = pose[:3]
        R_ned = _quat_xyzw_to_rotmat(pose[3:7])
        R_w2c_inv = R_ned @ _NED_FROM_COLMAP
        t_w2c_inv = t_ned
        R_c2w_inv = R_w2c_inv.T
        t_c2w_inv = -R_c2w_inv @ t_w2c_inv
        world_from_cams.append((R_w2c_inv, t_w2c_inv))
        cam_from_worlds.append((R_c2w_inv, t_c2w_inv))

    sparse_dir = scene_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # 1. cameras.bin: single EQUIRECTANGULAR camera (model_id=17, params=(w, h)).
    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iIQQ2d", 1, _COLMAP_EQUIRECT_MODEL_ID, width, height, float(width), float(height)))

    # 2. images.bin: registered equirectangular frames.
    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(frames)))
        for image_id, (frame, (R, t)) in enumerate(zip(frames, cam_from_worlds), start=1):
            qw, qx, qy, qz = _rotmat_to_quat_wxyz(R)
            f.write(struct.pack("<i4d3di", image_id, qw, qx, qy, qz, float(t[0]), float(t[1]), float(t[2]), 1))
            f.write(frame["image_name"].encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))  # 0 2D feature points

    # 3. points3D.bin: colored 3D cloud unprojected from depth maps across frames.
    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    depth_dir = scene_dir / "depth"
    images_dir = scene_dir / "images"
    if depth_dir.is_dir():
        frame_indices = np.linspace(0, len(frames) - 1, min(len(frames), 25), dtype=int)
        cached_rays: tuple[int, int, np.ndarray, np.ndarray, np.ndarray] | None = None
        for idx in frame_indices:
            frame = frames[int(idx)]
            dpath = depth_dir / frame["depth_name"]
            ipath = images_dir / frame["image_name"]
            if not (dpath.is_file() and ipath.is_file()):
                continue
            depth_u16 = np.asarray(Image.open(dpath), dtype=np.uint16)
            dh, dw = depth_u16.shape[:2]
            stride = 4
            if cached_rays is None or cached_rays[:2] != (dw, dh):
                rays, u_norm, v_norm = _equirect_rays(dw, dh, stride)
                cached_rays = (dw, dh, rays, u_norm, v_norm)
            else:
                _, _, rays, u_norm, v_norm = cached_rays
            d_m = depth_u16[::stride, ::stride].reshape(-1).astype(np.float64) / depth_scale
            valid = (d_m >= min_depth_m) & (d_m <= max_depth_m)
            if not np.any(valid):
                continue
            R_wc, t_wc = world_from_cams[int(idx)]
            pts_cam = rays[valid] * d_m[valid, None]
            pts_world = (R_wc @ pts_cam.T).T + t_wc
            rgb_img = np.asarray(Image.open(ipath).convert("RGB"), dtype=np.uint8)
            ih, iw = rgb_img.shape[:2]
            px = np.clip((u_norm[valid] * iw).astype(np.int64), 0, iw - 1)
            py = np.clip((v_norm[valid] * ih).astype(np.int64), 0, ih - 1)
            pts_list.append(pts_world)
            rgb_list.append(rgb_img[py, px])

    if pts_list:
        all_pts = np.concatenate(pts_list, axis=0)
        all_rgb = np.concatenate(rgb_list, axis=0)
        if len(all_pts) > max_init_points:
            rng = np.random.default_rng(42)
            keep = rng.choice(len(all_pts), size=max_init_points, replace=False)
            all_pts = all_pts[keep]
            all_rgb = all_rgb[keep]
    else:
        all_pts = np.zeros((0, 3), dtype=np.float64)
        all_rgb = np.zeros((0, 3), dtype=np.uint8)

    with (sparse_dir / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(all_pts)))
        rec = struct.Struct("<Q3d3BdQ")
        for pid, (xyz, rgb) in enumerate(zip(all_pts, all_rgb), start=1):
            f.write(rec.pack(
                pid, float(xyz[0]), float(xyz[1]), float(xyz[2]),
                int(rgb[0]), int(rgb[1]), int(rgb[2]), 0.0, 0,
            ))

    return len(frames), len(all_pts)


def _find_extracted_scenes(root: Path) -> dict[str, Path]:
    """Locate extracted TartanAir scene directories (each contains ``scene.json``)."""
    scenes: dict[str, Path] = {}
    for meta in sorted(root.rglob("scene.json")):
        scene_dir = meta.parent
        scenes[scene_dir.name] = scene_dir
    return scenes


def download_shard(
    shard: int,
    dest: Path,
    *,
    only_scenes: tuple[str, ...] | None,
    force: bool,
    keep_archive: bool,
) -> list[Path]:
    """Fetch, SHA-256 verify, extract, and convert TartanAir V2 panoramic scene(s)."""
    if shard not in SHARD_CHECKSUMS:
        raise ValueError(f"unknown TartanAir V2 shard {shard}; valid range is 0..{max(SHARD_CHECKSUMS)}")

    out_root = dest / "tartanair_pano"
    if not force and only_scenes and dirs_present(out_root, only_scenes):
        ready = [out_root / s for s in only_scenes]
        for scene_dir in ready:
            if not (scene_dir / "sparse" / "0" / "cameras.bin").is_file():
                n_img, n_pts = build_colmap_equirectangular_sparse(scene_dir)
                print(f"[tartanair] wrote COLMAP EQUIRECTANGULAR model for {scene_dir.name} ({n_img} panos, {n_pts:,} pts)")
        print(f"[tartanair] {', '.join(only_scenes)} already present at {out_root} - skipping (use --force).")
        return ready

    filename = f"tartanair-v2-v1-shard-{shard:03d}.tar"
    url = f"{RELEASE_BASE_URL}/{filename}"
    expected_sha = SHARD_CHECKSUMS[shard]

    tmp = dest / ".download_tmp"
    tar_path = tmp / filename
    if tar_path.is_file() and sha256_file(tar_path) == expected_sha:
        print(f"[tartanair] reusing verified archive {tar_path}")
    else:
        print(f"[tartanair] downloading {url}")
        stream_to_file(url, tar_path)
        actual_sha = sha256_file(tar_path)
        if actual_sha != expected_sha:
            tar_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
        print(f"[tartanair] verified SHA-256 ({actual_sha[:16]}...)")

    staging = tmp / f"tartanair_shard_{shard:03d}_extract"
    print(f"[tartanair] extracting {filename} ...")
    extract_tar_safely(tar_path, staging)

    found = _find_extracted_scenes(staging)
    wanted = set(only_scenes) if only_scenes else set(found)
    missing = wanted - set(found)
    if missing:
        shutil.rmtree(staging, ignore_errors=True)
        raise RuntimeError(
            f"scene(s) {sorted(missing)} not found in shard {shard}; "
            f"available: {sorted(found)}"
        )

    placed: list[Path] = []
    out_root.mkdir(parents=True, exist_ok=True)
    for name in sorted(wanted):
        src = found[name]
        dst = out_root / name
        if dst.exists():
            if not force:
                placed.append(dst)
                continue
            shutil.rmtree(dst)
        shutil.move(str(src), str(dst))
        n_img, n_pts = build_colmap_equirectangular_sparse(dst)
        print(f"[tartanair] ready -> {dst} ({n_img} 360 panos, {n_pts:,} depth-seeded points)")
        placed.append(dst)

    shutil.rmtree(staging, ignore_errors=True)
    if not keep_archive:
        tar_path.unlink(missing_ok=True)
    return placed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download TartanAir V2 360-degree equirectangular panorama scenes into datasets/tartanair_pano/."
    )
    parser.add_argument(
        "--shard", type=int, default=2,
        help="COLMAP TartanAir V2 release shard index 0..12 (default: 2, domestic/architectural scenes).",
    )
    parser.add_argument(
        "--scene", nargs="*", default=[DEFAULT_SCENE],
        help=f"Scene name(s) to keep from the shard (default: {DEFAULT_SCENE}). "
             "Pass --all-in-shard to keep every scene in the shard.",
    )
    parser.add_argument(
        "--all-in-shard", action="store_true",
        help="Keep all 8 scenes from the downloaded shard.",
    )
    parser.add_argument(
        "--dest", type=Path, default=default_datasets_dir(),
        help="Destination parent folder (default: repo datasets/).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing scenes.")
    parser.add_argument("--keep-archive", action="store_true", help="Keep the downloaded .tar shard.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(LICENSE_NOTICE)
    args.dest.mkdir(parents=True, exist_ok=True)
    only = None if args.all_in_shard else tuple(args.scene)
    try:
        download_shard(
            args.shard,
            args.dest,
            only_scenes=only,
            force=args.force,
            keep_archive=args.keep_archive,
        )
    except (RuntimeError, ValueError, tarfile.TarError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tmp = args.dest / ".download_tmp"
    if tmp.is_dir() and not any(tmp.iterdir()):
        tmp.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
