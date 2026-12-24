# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Unit and synthetic GPU integration tests for undistortion and Slang reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from _ui_testkit import Recorder, RecordingPanel

from trainer.backend.sfm import (
    CameraModelId,
    SfMCamera,
    SfMImage,
    colmap_project_points,
    read_colmap_sparse,
    rotmat_to_quat_wxyz,
    undistort_sparse_model,
    write_colmap_sparse,
)
from trainer.backend.sfm.colmap_io import ColmapSparseModel, SparseCameraRecord, SparseImageRecord
from trainer.data.colmap import load_colmap
from trainer.frontend.cli import build_parser
from trainer.frontend.reconstruction import pipeline as pl
from trainer.frontend.reconstruction import tools as tl
from trainer.frontend.reconstruction.progress import reconstruction_parser
from trainer.frontend.reconstruction.tools import ReconTools
from trainer.frontend.viewer.session import (
    KIND_IMAGES,
    MAPPERS,
    MODE_HUB,
    DatasetInfo,
    Session,
    ToolsState,
)
from trainer.frontend.viewer.ui.sections import Actions, dataset_section
from test_reconstruction import _fake_feature_extraction
from test_sfm_mapper import _build_synthetic_sfm_database, _look_at_rotation

ROOT = Path(__file__).resolve().parent.parent


def _render_synthetic_distorted_image(
    width: int,
    height: int,
    model_id: CameraModelId,
    params: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
    pts_world: np.ndarray,
    pts_rgb: np.ndarray,
) -> np.ndarray:
    """Render a smooth synthetic distorted BGR image from colored 3D landmarks."""
    yy, xx = np.mgrid[0:height, 0:width]
    bg_b = (40.0 + 35.0 * (xx / max(width - 1, 1))).astype(np.uint8)
    bg_g = (30.0 + 35.0 * (yy / max(height - 1, 1))).astype(np.uint8)
    bg_r = np.full((height, width), 45, dtype=np.uint8)
    canvas = np.stack([bg_b, bg_g, bg_r], axis=-1)

    p_cam = (rot @ pts_world.T).T + trans
    in_front = p_cam[:, 2] > 0.3
    px = colmap_project_points(p_cam[in_front], model_id, params)
    colors = pts_rgb[in_front]

    for (x_c, y_c), rgb in zip(px.tolist(), colors.tolist()):
        cx_i = int(round(x_c - 0.5))
        cy_i = int(round(y_c - 0.5))
        if 0 <= cx_i < width and 0 <= cy_i < height:
            bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            cv2.circle(canvas, (cx_i, cy_i), 4, bgr, thickness=-1, lineType=cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------
# CPU Unit Tests
# ---------------------------------------------------------------------------


def test_undistort_multiple_camera_groups_matches_single_worker(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    images_dir = tmp_path / "input"
    images_dir.mkdir()
    cameras = {
        i: SparseCameraRecord(i, CameraModelId.SIMPLE_RADIAL, 64, 48,
                              np.array([50.0 + i, 32.0, 24.0, distortion]))
        for i, distortion in ((1, -0.1), (2, 0.05), (3, 0.0), (4, -0.04))
    }
    images = []
    for i, camera_id in enumerate((1, 1, 2, 3, 4), 1):
        name = f"image_{i}.png"
        assert cv2.imwrite(str(images_dir / name), rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
        images.append(SparseImageRecord(
            i, np.array([1., 0., 0., 0.]), np.zeros(3), camera_id, name,
            np.zeros((0, 2)), np.zeros(0, dtype=np.int64),
        ))
    model = ColmapSparseModel(cameras, images, [])
    for workers in (1, 4):
        undistort_sparse_model(tmp_path / "unused", images_dir, tmp_path / f"out_{workers}",
                               src_model=model, num_workers=workers)

    for im in images:
        single = cv2.imread(str(tmp_path / "out_1" / "images" / im.name))
        parallel = cv2.imread(str(tmp_path / "out_4" / "images" / im.name))
        np.testing.assert_array_equal(single, parallel)
    assert (tmp_path / "out_4" / "images" / "image_4.png").read_bytes() == (
        images_dir / "image_4.png"
    ).read_bytes()
    for workers in (1, 4):
        assert len(read_colmap_sparse(tmp_path / f"out_{workers}" / "sparse" / "0").images) == 5

    # Singleton groups should also use the bounded CPU pool when an existing GPU
    # device is supplied. No device methods are needed for these groups.
    singleton_model = ColmapSparseModel(cameras, images[2:], [])
    undistort_sparse_model(tmp_path / "unused", images_dir, tmp_path / "with_device",
                           src_model=singleton_model, num_workers=4, device=object())
    for im in singleton_model.images:
        expected = cv2.imread(str(tmp_path / "out_4" / "images" / im.name))
        actual = cv2.imread(str(tmp_path / "with_device" / "images" / im.name))
        np.testing.assert_array_equal(actual, expected)


def test_m4_strict_ascii_and_cli_hub_mapper_wiring(tmp_path: Path, monkeypatch) -> None:
    full_ascii_files = [
        ROOT / "src" / "trainer" / "backend" / "sfm" / "undistort.py",
        ROOT / "src" / "trainer" / "backend" / "sfm" / "__init__.py",
        ROOT / "src" / "trainer" / "frontend" / "reconstruction" / "pipeline.py",
        ROOT / "src" / "trainer" / "frontend" / "reconstruction" / "tools.py",
        ROOT / "src" / "trainer" / "frontend" / "viewer" / "viewer.py",
        Path(__file__).resolve(),
    ]
    for path in full_ascii_files:
        text = path.read_text(encoding="utf-8")
        assert text.isascii(), f"Non-ASCII character found in {path}"

    # Verify CLI --recon-mapper choices and default.
    parser = build_parser()
    assert parser.parse_args([]).recon_mapper == "auto"
    for choice in ("auto", "slang", "glomap", "colmap"):
        assert parser.parse_args(["--recon-mapper", choice]).recon_mapper == choice
    with pytest.raises(SystemExit):
        parser.parse_args(["--recon-mapper", "invalid_mapper"])

    # Verify Session mapper state & Hub panel combo wiring.
    session = Session(MODE_HUB)
    assert session.mapper == "auto"
    assert MAPPERS == ("auto", "slang", "glomap", "colmap")
    session.set_mapper("slang")
    assert session.mapper == "slang"
    session.clear_session()
    assert session.mapper == "slang"  # preserved across clear_session()

    session.dataset_ready(DatasetInfo(path="D:/photos", kind=KIND_IMAGES, scene_dir=""))
    session.tools(ToolsState.READY)
    panel, recorder = RecordingPanel(), Recorder()
    view = session.view()
    actions = Actions(select_mapper=lambda idx: (session.set_mapper_index(idx), recorder.action("select_mapper")(idx)))
    dataset_section(panel, view, actions)
    combo = panel.only("combo", caption="  SfM mapper")
    assert combo.shown and combo.enabled
    combo.change(1)
    assert session.mapper == "slang"
    assert recorder.names == ["select_mapper"]

    # Verify ReconTools.setup(require_glomap=False) does not force-download glomap when colmap is ready.
    colmap_exe = tmp_path / "colmap-cuda" / "bin" / "colmap"
    colmap_exe.parent.mkdir(parents=True)
    colmap_exe.write_text("", encoding="utf-8")
    colmap_exe.chmod(0o755)
    monkeypatch.setattr(tl.shutil, "which", lambda _n: None)
    monkeypatch.setattr(tl, "_download", lambda *_a, **_k: pytest.fail("unexpected glomap download"))
    tools = ReconTools(colmap_bin=str(colmap_exe), tools_dir=tmp_path / "tools")
    assert tools.setup(require_glomap=False) is True
    assert "slang" in tools.summary(mapper="slang")


@pytest.mark.parametrize(
    "model_id,params",
    [
        (CameraModelId.SIMPLE_RADIAL, np.array([410.0, 320.0, 240.0, -0.11], dtype=np.float64)),
        (
            CameraModelId.OPENCV,
            np.array([415.0, 405.0, 322.0, 238.0, -0.09, 0.025, 0.003, -0.002], dtype=np.float64),
        ),
    ],
)
def test_undistort_sparse_model_simple_radial_and_opencv_loadable_by_load_colmap(
    tmp_path: Path,
    model_id: CameraModelId,
    params: np.ndarray,
) -> None:
    rng = np.random.default_rng(909)
    width, height = 640, 480
    num_views = 4
    num_pts = 36

    pts_world = rng.uniform(-0.7, 0.7, size=(num_pts, 3))
    pts_rgb = rng.integers(60, 245, size=(num_pts, 3), dtype=np.uint8)

    cameras = [
        SfMCamera(
            camera_idx=0,
            orig_camera_id=1,
            model_id=model_id,
            width=width,
            height=height,
            params=params.copy(),
            has_prior_focal_length=True,
        )
    ]
    # Include a nested relative path ("nested/view_03.png") to verify nested path preservation.
    names = ["view_00.png", "view_01.png", "view_02.png", "nested/view_03.png"]
    images = [
        SfMImage(image_idx=i, orig_image_id=i + 1, name=names[i], camera_idx=0)
        for i in range(num_views)
    ]

    rots = np.zeros((num_views, 3, 3), dtype=np.float64)
    trans = np.zeros((num_views, 3), dtype=np.float64)
    keypoints: list[np.ndarray] = []
    img_in_dir = tmp_path / "raw_images"
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for i in range(num_views):
        ang = 2.0 * np.pi * i / num_views
        eye = np.array([3.2 * np.cos(ang), 0.3, 3.2 * np.sin(ang)], dtype=np.float64)
        rots[i] = _look_at_rotation(eye, np.zeros(3), up)
        trans[i] = -rots[i] @ eye
        p_cam = (rots[i] @ pts_world.T).T + trans[i]
        keypoints.append(colmap_project_points(p_cam, model_id, params))

        rendered = _render_synthetic_distorted_image(
            width, height, model_id, params, rots[i], trans[i], pts_world, pts_rgb
        )
        dst_img = img_in_dir / names[i]
        dst_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst_img), rendered)

    quats = rotmat_to_quat_wxyz(rots)
    offsets = np.arange(0, (num_pts + 1) * num_views, num_views, dtype=np.int64)
    track_imgs = np.tile(np.arange(num_views, dtype=np.int32), num_pts)
    track_feats = np.repeat(np.arange(num_pts, dtype=np.int32), num_views)

    sparse_in = write_colmap_sparse(
        tmp_path / "distorted_sparse" / "0",
        cameras=cameras,
        images=images,
        keypoints=keypoints,
        registered_mask=np.ones(num_views, dtype=bool),
        cam_quats=quats,
        cam_translations=trans,
        pt_positions=pts_world,
        track_offsets=offsets,
        track_img_idxs=track_imgs,
        track_feat_idxs=track_feats,
        point_colors=pts_rgb,
    )

    out_dir = tmp_path / "undistorted_scene"
    prog_lines: list[str] = []
    undistort_sparse_model(sparse_in, img_in_dir, out_dir, progress=prog_lines.append)

    total = num_views + 1
    assert prog_lines[:-1] == [
        f"[undistort] processed image [{i}/{total}]" for i in range(1, total)
    ]
    assert prog_lines[-1] == f"[undistort] wrote undistorted sparse model [{total}/{total}]"
    assert (out_dir / "images" / "nested" / "view_03.png").is_file()

    # 1. Verify undistorted sparse model has PINHOLE camera and < 0.25 px reprojection error.
    undist_model = read_colmap_sparse(out_dir / "sparse" / "0")
    pinhole_cam = undist_model.cameras[1]
    assert pinhole_cam.model_id == CameraModelId.PINHOLE

    for i, im_rec in enumerate(undist_model.images):
        p_cam = (rots[i] @ pts_world.T).T + trans[i]
        expected_pinhole_xy = colmap_project_points(
            p_cam, CameraModelId.PINHOLE, pinhole_cam.params
        )
        reproj_err = np.linalg.norm(im_rec.points2d_xy - expected_pinhole_xy, axis=1)
        assert float(np.max(reproj_err)) < 0.25

    # 2. Verify trainer.data.colmap.load_colmap opens output_dir cleanly.
    colmap_ds = load_colmap(out_dir)
    assert len(colmap_ds.images) == num_views
    assert colmap_ds.initial_points["means"].shape == (num_pts, 3)
    assert np.all(np.isfinite(colmap_ds.initial_points["means"]))


def test_reconstruct_mapper_dispatch_auto_fallback_and_progress_parser(
    tmp_path: Path, monkeypatch, write_sparse_scene
) -> None:
    scene_dir = tmp_path / "scene"
    (scene_dir / "images").mkdir(parents=True)
    (scene_dir / "images" / "a.jpg").write_bytes(b"img")

    colmap_exe = tmp_path / "c" / "bin" / "colmap"
    colmap_exe.parent.mkdir(parents=True)
    colmap_exe.write_text("", encoding="utf-8")
    colmap_exe.chmod(0o755)
    monkeypatch.setattr(tl.shutil, "which", lambda _n: None)
    monkeypatch.setattr(pl, "gpu_flag", lambda _e, _v, _cancel: None)

    calls: list[str] = []

    def fake_run(cmd: list[str], progress, _cancel_event) -> int:
        verb = cmd[1]
        calls.append(f"{Path(cmd[0]).name}:{verb}")
        progress("Processed [1/2]")
        progress("Processed [2/2]")
        if verb == "feature_extractor":
            _fake_feature_extraction(cmd)
        elif verb == "mapper":
            m_dir = Path(cmd[cmd.index("--output_path") + 1]) / "0"
            write_sparse_scene(m_dir)
        elif verb == "image_undistorter":
            u_dir = Path(cmd[cmd.index("--output_path") + 1])
            write_sparse_scene(u_dir / "sparse", u_dir / "images")
        return 0

    monkeypatch.setattr(pl, "_run", fake_run)

    # Case 1: mapper="slang" runs feature_extractor + matcher, then built-in Slang mapper + undistorter.
    def fake_slang_mapper(database, images, sparse, *, backend, device, gpu_lock, progress, cancel_event) -> bool:
        calls.append(f"slang:{backend}")
        progress("[sfm] [1/9] reading COLMAP database")
        progress("[sfm] [9/9] writing COLMAP sparse reconstruction")
        write_sparse_scene(sparse / "0")
        return True

    def fake_builtin_undistort(sparse, images, undist, progress, cancel_event) -> bool:
        calls.append("builtin:undistort")
        progress("[undistort] processed image [1/1]")
        write_sparse_scene(undist / "sparse" / "0", undist / "images")
        return True

    monkeypatch.setattr(pl, "_run_slang_mapper", fake_slang_mapper)
    monkeypatch.setattr(pl, "_run_builtin_undistort", fake_builtin_undistort)

    tools = ReconTools(colmap_bin=str(colmap_exe), tools_dir=tmp_path / "tools")
    lines: list[str] = []
    out1 = tmp_path / "out_slang"
    assert pl.reconstruct(tools, scene_dir, out1, mapper="slang", progress=lines.append) == out1
    assert calls == [
        "colmap:feature_extractor",
        "colmap:exhaustive_matcher",
        "slang:vulkan",
        "builtin:undistort",
    ]

    # Verify ProgressParser monotonically reaches 1.0 ("done").
    parser = reconstruction_parser()
    fractions = [
        p.fraction for ln in lines if (p := parser.feed(ln)) is not None
    ]
    assert fractions == sorted(fractions)
    assert parser.progress.fraction == 1.0
    assert parser.progress.label == "done"

    # Case 2: mapper="auto" (no glomap) falls back to colmap mapper + image_undistorter when Slang fails.
    calls.clear()
    lines.clear()
    monkeypatch.setattr(
        pl,
        "_run_slang_mapper",
        lambda *_a, progress, **_k: (progress("[recon] slang global mapper failed: boom"), False)[1],
    )
    out2 = tmp_path / "out_auto_fallback"
    assert pl.reconstruct(tools, scene_dir, out2, mapper="auto", progress=lines.append) == out2
    assert calls == [
        "colmap:feature_extractor",
        "colmap:exhaustive_matcher",
        "colmap:mapper",
        "colmap:image_undistorter",
    ]
    assert any("falling back to colmap" in ln for ln in lines)

    fallback = json.loads((out2 / pl.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert fallback["request"]["primary_mapper"] == "slang"
    assert fallback["effective_mapper"] == "colmap"
    assert fallback["fallback"]

    calls.clear()
    monkeypatch.setattr(pl, "_run_slang_mapper", fake_slang_mapper)
    assert pl.reconstruct(tools, scene_dir, out2, mapper="auto") == out2
    assert "slang:vulkan" in calls
    actual = json.loads((out2 / pl.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert actual["effective_mapper"] == "slang"
    assert not actual["fallback"]

    # Case 3: mapper="colmap" runs colmap directly without trying Slang.
    calls.clear()
    out3 = tmp_path / "out_colmap"
    assert pl.reconstruct(tools, scene_dir, out3, mapper="colmap") == out3
    assert calls == [
        "colmap:feature_extractor",
        "colmap:exhaustive_matcher",
        "colmap:mapper",
        "colmap:image_undistorter",
    ]


# ---------------------------------------------------------------------------
# End-to-End Synthetic GPU Integration Test
# ---------------------------------------------------------------------------


def test_gpu_end_to_end_reconstruct_slang_produces_loadable_colmap_dataset(
    gpu_device, tmp_path: Path, monkeypatch
) -> None:
    """Reconstruct a folder of synthetic distorted images + pre-seeded database.db without colmap binary."""
    monkeypatch.setattr(tl.shutil, "which", lambda _n: None)

    capture_dir = tmp_path / "synthetic_capture"
    img_dir = capture_dir / "images"
    img_dir.mkdir(parents=True)
    db_path = capture_dir / "database.db"

    gt = _build_synthetic_sfm_database(
        db_path,
        num_views=10,
        num_points=130,
        noise_px=0.2,
        outlier_pair_fraction=0.08,
        seed=8181,
    )

    # Render matching synthetic distorted RGB PNG images for every view in database.db.
    rng = np.random.default_rng(8182)
    pts_rgb = rng.integers(50, 245, size=(gt["pt_positions"].shape[0], 3), dtype=np.uint8)

    from trainer.backend.sfm import read_colmap_database

    db = read_colmap_database(db_path)
    assert len(db.images) == 10 and db.pairs
    for idx, im in enumerate(db.images):
        rendered = _render_synthetic_distorted_image(
            1280,
            960,
            CameraModelId.SIMPLE_RADIAL,
            gt["true_params"],
            gt["cam_rotations"][idx],
            gt["cam_translations"][idx],
            gt["pt_positions"],
            pts_rgb,
        )
        assert cv2.imwrite(str(img_dir / im.name), rendered)
    db_path.touch()

    # Empty ReconTools: neither colmap nor glomap installed!
    tools = ReconTools(tools_dir=tmp_path / "empty_tools")
    assert tools.resolve("colmap") is None
    assert tools.resolve("glomap") is None

    out_dir = tmp_path / "recon_out"
    lines: list[str] = []
    result_path = pl.reconstruct(
        tools,
        capture_dir,
        out_dir,
        mapper="slang",
        device=gpu_device,
        progress=lines.append,
    )
    assert result_path == out_dir, "\n".join(lines)
    assert pl.classify_dataset(out_dir) == "colmap"

    # Verify progress parser reaches 1.0 cleanly.
    parser = reconstruction_parser()
    for ln in lines:
        parser.feed(ln)
    assert parser.progress.fraction == 1.0

    # Load into PERF-GS ColmapDataset via load_colmap and verify cameras + point cloud.
    dataset = load_colmap(out_dir)
    assert len(dataset.images) == 10
    for entry in dataset.images:
        assert entry.camera.image_size == (1280, 960)
        assert np.all(np.isfinite(entry.camera.view_matrix))
        assert np.all(np.isfinite(entry.camera.proj_matrix))
        assert (dataset.image_dir / entry.image_name).is_file()

    means = dataset.initial_points["means"]
    assert means.shape[0] >= 80
    for key in ("means", "log_scales", "rot_quats", "opacities", "color_logits"):
        assert np.all(np.isfinite(dataset.initial_points[key])), f"non-finite {key}"
    assert dataset.scene_extent > 0.1


def test_database_snapshot_reuses_wal_matches_and_rejects_stale_images(
    tmp_path, monkeypatch, write_sparse_scene,
):
    import os
    import sqlite3
    from contextlib import closing

    from trainer.backend.sfm import encode_pair_id
    from trainer.frontend.reconstruction.database import reusable_database
    from test_sfm_mapper import _create_colmap_schema

    images = tmp_path / "images"
    write_sparse_scene(tmp_path / "unused-model", images)
    database = tmp_path / "database.db"
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        _create_colmap_schema(conn)
        conn.execute("CREATE TABLE descriptors (image_id, rows, cols, data)")
        conn.execute(
            "INSERT INTO cameras VALUES (1, 0, 16, 16, ?, 1)",
            (np.array([16, 8, 8], dtype="<f8").tobytes(),),
        )
        coords = np.arange(60, dtype="<f4").reshape(-1, 2).tobytes()
        for image_id, name in enumerate(("a.jpg", "b.jpg"), 1):
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (image_id, name))
            conn.execute("INSERT INTO keypoints VALUES (?, 30, 2, ?)", (image_id, coords))
            conn.execute("INSERT INTO descriptors VALUES (?, 30, 128, ?)", (image_id, bytes(30 * 128)))
        conn.commit()
        snapshot = tmp_path / "features.db"
        assert reusable_database(database, images, snapshot=snapshot)[0] == "features"

        ids = np.arange(30, dtype="<u4")
        pairs = np.column_stack((ids, ids)).astype("<u4").tobytes()
        conn.execute("INSERT INTO matches VALUES (?, 30, 2, ?)", (encode_pair_id(1, 2), pairs))
        conn.commit()
        snapshot = tmp_path / "matched.db"
        assert reusable_database(database, images, snapshot=snapshot)[0] == "matched"
        with closing(sqlite3.connect(snapshot)) as saved:
            assert saved.execute("SELECT COUNT(*) FROM matches").fetchone() == (1,)

        mapped_databases = []

        def fake_mapper(database, _images, sparse, **_kwargs):
            mapped_databases.append(database)
            write_sparse_scene(sparse / "0")
            return True

        def fake_undistort(_sparse, _images, undist, *_args):
            write_sparse_scene(undist / "sparse", undist / "images")
            return True

        monkeypatch.setattr(tl.shutil, "which", lambda _n: None)
        monkeypatch.setattr(pl, "_run_slang_mapper", fake_mapper)
        monkeypatch.setattr(pl, "_run_builtin_undistort", fake_undistort)
        tools = ReconTools(tools_dir=tmp_path / "empty-tools")
        out = tmp_path / "out"
        assert pl.reconstruct(tools, tmp_path, out, mapper="slang") == out
        manifest = json.loads((out / pl.MANIFEST_NAME).read_text(encoding="utf-8"))
        digest = manifest["request"]["input_database_sha256"]
        assert manifest["mapped_database_sha256"] == digest
        assert pl.reconstruct(tools, tmp_path, out, mapper="slang") == out
        assert len(mapped_databases) == 1

        # A committed WAL update does not require the main DB file to change.
        conn.execute("PRAGMA user_version = 7")
        conn.commit()
        assert pl.reconstruct(tools, tmp_path, out, mapper="slang") == out
        assert len(mapped_databases) == 2
        manifest = json.loads((out / pl.MANIFEST_NAME).read_text(encoding="utf-8"))
        assert manifest["request"]["input_database_sha256"] != digest

        newer = database.with_name("database.db-wal").stat().st_mtime_ns + 5_000_000_000
        os.utime(images / "a.jpg", ns=(newer, newer))
        snapshot = tmp_path / "stale.db"
        state, reason = reusable_database(database, images, snapshot=snapshot)
        assert state == "missing"
        assert "newer than the database" in reason
        assert not snapshot.exists()


def test_snapshot_classifies_copied_database_after_concurrent_delete(tmp_path: Path, monkeypatch) -> None:
    import os
    import sqlite3
    from contextlib import closing
    from PIL import Image
    from test_sfm_mapper import _create_colmap_schema
    from trainer.backend.sfm import encode_pair_id
    from trainer.frontend.reconstruction import database as db

    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.png", "b.png"):
        Image.new("RGB", (16, 16)).save(images / name, compress_level=0)
    source = tmp_path / "database.db"
    with closing(sqlite3.connect(source)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        _create_colmap_schema(conn)
        conn.execute("CREATE TABLE descriptors (image_id, rows, cols, data)")
        conn.execute(
            "INSERT INTO cameras VALUES (1, 0, 16, 16, ?, 1)",
            (np.array([16.0, 8.0, 8.0], dtype="<f8").tobytes(),),
        )
        for i, name in enumerate(("a.png", "b.png"), 1):
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (i, name))
            conn.execute(
                "INSERT INTO keypoints VALUES (?, 30, 2, ?)",
                (i, np.ones((30, 2), dtype="<f4").tobytes()),
            )
            conn.execute(
                "INSERT INTO descriptors VALUES (?, 30, 128, ?)",
                (i, bytes(30 * 128)),
            )
        ids = np.arange(30, dtype="<u4")
        conn.execute(
            "INSERT INTO matches VALUES (?, 30, 2, ?)",
            (encode_pair_id(1, 2), np.column_stack((ids, ids)).astype("<u4").tobytes()),
        )
        conn.commit()
        original = db.has_usable_colmap_pairs

        def delete_after_check(path: Path, **kwargs) -> bool:
            result = original(path, **kwargs)
            conn.execute("DELETE FROM matches")
            conn.commit()
            return result

        snapshot = tmp_path / "snapshot.db"
        with monkeypatch.context() as mp:
            mp.setattr(db, "has_usable_colmap_pairs", delete_after_check)
            assert db.reusable_database(
                source, images, snapshot=snapshot, include_descriptors=False,
            )[0] == "matched"
        with closing(sqlite3.connect(snapshot)) as saved:
            assert saved.execute("SELECT COUNT(*) FROM matches").fetchone() == (1,)
            assert saved.execute("SELECT COUNT(*) FROM descriptors").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM matches").fetchone() == (0,)

        # Even with an older/restored timestamp, image content invalidates provenance.
        path = images / "a.png"
        stat = path.stat()
        Image.new("RGB", (16, 16), "red").save(path, compress_level=0)
        assert path.stat().st_size == stat.st_size
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert db.reusable_database(source, images)[0] == "missing"

    # Read-only DB directories must not discard valid matched databases.
    conn_ro = sqlite3.connect(source)
    try:
        conn_ro.execute(
            "INSERT INTO matches VALUES (?, 30, 2, ?)",
            (encode_pair_id(1, 2), np.column_stack((ids, ids)).astype("<u4").tobytes()),
        )
        conn_ro.commit()
    finally:
        conn_ro.close()
    source.with_name(f".{source.name}.images.json").unlink(missing_ok=True)
    with monkeypatch.context() as mp:
        mp.setattr(db, "NamedTemporaryFile", lambda *a, **k: (_ for _ in ()).throw(PermissionError("ro")))
        assert db.reusable_database(source, images)[0] == "matched"


def test_real_undistortion_rejects_empty_publication(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from PIL import Image
    from trainer.backend.sfm.colmap_io import SparsePoint3DRecord

    source = tmp_path / "dataset"
    images = source / "images"
    images.mkdir(parents=True)
    records = []
    for i in range(2):
        name = f"{i}.png"
        Image.new("RGB", (32, 32)).save(images / name)
        records.append(SparseImageRecord(
            i + 1, np.array([1.0, 0.0, 0.0, 0.0]), np.array([-float(i), 0.0, 0.0]),
            1, name, np.array([[100.0, 100.0]]), np.array([1], dtype=np.int64),
        ))
    model = ColmapSparseModel(
        {1: SparseCameraRecord(1, CameraModelId.PINHOLE, 32, 32, np.array([25.0, 25.0, 16.0, 16.0]))},
        records,
        [SparsePoint3DRecord(
            1, np.array([3.0, 3.0, 1.0]), np.array([128] * 3, dtype=np.uint8),
            0.0, np.array([1, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32),
        )],
    )
    exe = tmp_path / "colmap.exe"
    exe.write_bytes(b"fake")
    tools = ReconTools(colmap_bin=str(exe), tools_dir=tmp_path / "tools")

    def prepare(database: Path, *args, **kwargs) -> bool:
        database.write_bytes(b"db")
        return True

    monkeypatch.setattr(pl, "_prepare_database", prepare)
    monkeypatch.setattr(pl, "_run_slang_mapper", lambda *a, **k: SimpleNamespace(sparse_model=model))
    out = tmp_path / "published"
    assert pl.reconstruct(tools, source, out, mapper="slang") is None
    assert not out.exists()


@pytest.mark.parametrize("absolute", [False, True])
def test_export_rejects_outside_image(tmp_path: Path, absolute: bool) -> None:
    from PIL import Image

    images = tmp_path / "images"
    images.mkdir()
    external = tmp_path / "outside.png"
    Image.new("RGB", (16, 16), "red").save(external)
    name = str(external) if absolute else "../outside.png"
    cam = SfMCamera(0, 1, CameraModelId.SIMPLE_PINHOLE, 16, 16, np.array([16.0, 8.0, 8.0]), True)
    with pytest.raises(ValueError, match="image path escapes"):
        write_colmap_sparse(
            tmp_path / "sparse",
            cameras=[cam],
            images=[SfMImage(0, 1, name, 0)],
            keypoints=[np.array([[8.0, 8.0]])],
            registered_mask=np.ones(1, dtype=bool),
            cam_quats=np.array([[1.0, 0.0, 0.0, 0.0]]),
            cam_translations=np.zeros((1, 3)),
            pt_positions=np.empty((0, 3)),
            track_offsets=np.array([0]),
            track_img_idxs=np.empty(0, dtype=np.int32),
            track_feat_idxs=np.empty(0, dtype=np.int32),
            image_dir=images,
        )


def test_streaming_undistortion_releases_decodes_with_nonreentrant_lock(
    gpu_device, tmp_path: Path, monkeypatch,
) -> None:
    import gc
    import weakref
    from threading import Lock
    from PIL import Image
    from trainer.backend.sfm import undistort as u

    images = tmp_path / "images"
    images.mkdir()
    records = []
    for i in range(24):
        name = f"{i}.png"
        Image.new("RGB", (32, 32), "red").save(images / name)
        records.append(SparseImageRecord(
            i + 1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3),
            1, name, np.empty((0, 2)), np.empty(0, dtype=np.int64),
        ))
    model = ColmapSparseModel(
        {1: SparseCameraRecord(1, CameraModelId.SIMPLE_RADIAL, 32, 32, np.array([25.0, 16.0, 16.0, 0.1]))},
        records, [],
    )
    refs: list[weakref.ref] = []
    pack = u._pack_uint8_to_bgra_u32

    def track(raw):
        result = pack(raw)
        refs.append(weakref.ref(result[0]))
        return result

    monkeypatch.setattr(u, "_pack_uint8_to_bgra_u32", track)
    counts: list[int] = []

    def report(line: str) -> None:
        if "processed image" in line:
            gc.collect()
            counts.append(sum(ref() is not None for ref in refs))

    undistort_sparse_model(
        tmp_path, images, tmp_path / "out", src_model=model,
        device=gpu_device, gpu_lock=Lock(), num_workers=2, progress=report,
    )
    assert len(refs) == 24 and len(counts) == 24
    assert max(counts) <= 4 and counts[-1] == 0


def test_recompute_and_prune_points3d_empty_points2d() -> None:
    from trainer.backend.sfm.colmap_io import SparsePoint3DRecord
    from trainer.backend.sfm.undistort import _recompute_and_prune_points3d

    cams = {1: SparseCameraRecord(1, CameraModelId.PINHOLE, 64, 48, np.array([50.0, 50.0, 32.0, 24.0]))}
    imgs = [
        SparseImageRecord(
            1, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1, "a.png",
            np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.int64),
        ),
    ]
    pts3d = [
        SparsePoint3DRecord(
            1, np.array([0.0, 0.0, 5.0]), np.array([128, 128, 128], dtype=np.uint8),
            0.0, np.array([1], dtype=np.int32), np.array([0], dtype=np.int32),
        ),
    ]
    assert _recompute_and_prune_points3d(cams, imgs, pts3d, {}) == []


def test_reusable_database_erofs_and_cancel_cleanup(tmp_path: Path, monkeypatch) -> None:
    import errno
    import os
    import sqlite3
    from contextlib import closing
    from threading import Event
    from PIL import Image
    from test_sfm_mapper import _create_colmap_schema
    from trainer.backend.sfm import ReconstructionCancelledError, encode_pair_id
    from trainer.frontend.reconstruction import database as db

    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.png", "b.png"):
        Image.new("RGB", (16, 16)).save(images / name)
    source = tmp_path / "database.db"
    with closing(sqlite3.connect(source)) as conn:
        _create_colmap_schema(conn)
        conn.execute("CREATE TABLE descriptors (image_id, rows, cols, data)")
        conn.execute(
            "INSERT INTO cameras VALUES (1, 0, 16, 16, ?, 1)",
            (np.array([16.0, 8.0, 8.0], dtype="<f8").tobytes(),),
        )
        for i, name in enumerate(("a.png", "b.png"), 1):
            conn.execute("INSERT INTO images VALUES (?, ?, 1)", (i, name))
            conn.execute("INSERT INTO keypoints VALUES (?, 30, 2, ?)", (i, np.ones((30, 2), dtype="<f4").tobytes()))
            conn.execute("INSERT INTO descriptors VALUES (?, 30, 128, ?)", (i, bytes(30 * 128)))
        ids = np.arange(30, dtype="<u4")
        conn.execute(
            "INSERT INTO matches VALUES (?, 30, 2, ?)",
            (encode_pair_id(1, 2), np.column_stack((ids, ids)).astype("<u4").tobytes()),
        )
        conn.commit()

    # Read-only filesystem (EROFS) on provenance write must still reuse valid DB.
    with monkeypatch.context() as mp:
        mp.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EROFS, "ro fs")))
        state, note = db.reusable_database(source, images)
        assert state == "matched" and note == ""
    with monkeypatch.context() as mp:
        mp.setattr(db, "NamedTemporaryFile", lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EROFS, "ro fs")))
        state, note = db.reusable_database(source, images)
        assert state == "matched" and note == ""

    # Non-hardlink fallback must not overwrite an existing differing provenance file.
    prov = source.with_name(f".{source.name}.images.json")
    prov.write_text(json.dumps({"images_sha256": "other"}), encoding="ascii")
    with monkeypatch.context() as mp:
        mp.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("no link")))
        with pytest.raises(ValueError, match="provenance"):
            db._record_provenance(prov, "newdigest")
    assert json.loads(prov.read_text(encoding="ascii"))["images_sha256"] == "other"
    prov.unlink()

    # Cancellation during backup must unlink partial snapshot.
    snapshot = tmp_path / "cancelled.db"
    cancel_ev = Event()
    orig_check = db.check_cancelled
    calls = 0

    def cancel_in_backup(ev) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            ev.set()
        orig_check(ev)

    with monkeypatch.context() as mp:
        mp.setattr(db, "check_cancelled", cancel_in_backup)
        with pytest.raises(ReconstructionCancelledError):
            db.reusable_database(source, images, snapshot=snapshot, cancel_event=cancel_ev)
    assert not snapshot.exists()


def test_safe_image_path_rejects_empty_dot_and_dir(tmp_path: Path) -> None:
    from trainer.backend.sfm.colmap_io import safe_image_path

    root = tmp_path / "imgs"
    root.mkdir()
    (root / "nested").mkdir()
    for bad in ("", "   ", ".", "nested", "sub/.."):
        with pytest.raises(ValueError):
            safe_image_path(root, bad)


def test_record_provenance_concurrent_hardlink_fallback(tmp_path: Path, monkeypatch) -> None:
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from trainer.frontend.reconstruction import database as db

    prov = tmp_path / ".database.db.images.json"
    monkeypatch.setattr(os, "link", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("no link")))

    stop_reader = Event()
    read_errors: list[Exception] = []

    def reader() -> None:
        while not stop_reader.is_set():
            if prov.exists():
                try:
                    db._verify_provenance_digest(prov, "abc")
                except Exception as exc:  # noqa: BLE001
                    read_errors.append(exc)

    with ThreadPoolExecutor(max_workers=4) as pool:
        r_fut = pool.submit(reader)
        w1 = pool.submit(db._record_provenance, prov, "abc")
        w2 = pool.submit(db._record_provenance, prov, "abc")
        assert w1.result() is True and w2.result() is True
        stop_reader.set()
        r_fut.result()
    assert not read_errors

    prov_conflict = tmp_path / ".conflict.db.images.json"
    orig_replace = os.replace
    replacing = Event()
    release_replace = Event()

    def pause_first_replace(src, dst) -> None:
        if not replacing.is_set():
            replacing.set()
            release_replace.wait(2.0)
        orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", pause_first_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_a = pool.submit(db._record_provenance, prov_conflict, "digest_a")
        assert replacing.wait(2.0)
        f_b = pool.submit(db._record_provenance, prov_conflict, "digest_b")
        release_replace.set()
        outcomes = []
        for fut in (f_a, f_b):
            try:
                outcomes.append(("ok", fut.result()))
            except ValueError as exc:
                outcomes.append(("err", str(exc)))
    assert ("ok", True) in outcomes
    assert any(kind == "err" and "provenance" in msg for kind, msg in outcomes)


def test_posix_file_locks_enforce_timeout_and_unlock(tmp_path: Path, monkeypatch) -> None:
    import errno
    import os
    import sys
    import types
    from trainer.frontend import stbn_download
    from trainer.frontend.reconstruction import pipeline

    calls: list[int] = []
    held = False

    def fake_flock(_fd: int, op: int) -> None:
        nonlocal held
        calls.append(op)
        if op & 4:  # LOCK_NB (non-blocking)
            if held:
                raise OSError(errno.EAGAIN, "busy")
            held = True
        elif op == 8:  # LOCK_UN
            held = False

    fake_fcntl = types.SimpleNamespace(LOCK_EX=2, LOCK_NB=4, LOCK_UN=8, flock=fake_flock)
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    monkeypatch.setattr(os, "name", "posix")

    held = False
    with stbn_download._cache_lock(tmp_path / "stbn", timeout_s=0.1):
        assert held is True
    assert held is False
    assert calls[-1] == 8

    held = True
    with pytest.raises(TimeoutError):
        with stbn_download._cache_lock(tmp_path / "stbn", timeout_s=0.05):
            pass

    held = False
    calls.clear()
    out_path = tmp_path / "out"
    with pipeline._publication_lock(out_path, timeout_s=0.1):
        assert held is True
    assert held is False
    assert calls[-1] == 8

    held = True
    with pytest.raises(TimeoutError):
        with pipeline._publication_lock(out_path, timeout_s=0.05):
            pass


def test_record_provenance_hardlink_vs_fallback_race(tmp_path: Path, monkeypatch) -> None:
    import os
    import threading
    from trainer.frontend.reconstruction import database as db

    prov = tmp_path / ".mixed.db.images.json"
    real_link = os.link
    real_replace = os.replace
    in_replace = threading.Event()
    release_replace = threading.Event()

    def selective_link(src, dst) -> None:
        if threading.current_thread().name == "fallback":
            raise PermissionError("no hardlink for fallback")
        real_link(src, dst)

    def gated_replace(src, dst) -> None:
        in_replace.set()
        assert release_replace.wait(5.0)
        real_replace(src, dst)

    monkeypatch.setattr(os, "link", selective_link)
    monkeypatch.setattr(os, "replace", gated_replace)
    results: list[tuple[str, object]] = []

    def writer(digest: str) -> None:
        try:
            results.append((digest, db._record_provenance(prov, digest)))
        except Exception as exc:  # noqa: BLE001
            results.append((digest, exc))

    t_fb = threading.Thread(name="fallback", target=writer, args=("fallback",))
    t_hl = threading.Thread(name="hardlink", target=writer, args=("hardlink",))
    t_fb.start()
    assert in_replace.wait(2.0)
    t_hl.start()
    release_replace.set()
    t_fb.join(timeout=5.0)
    t_hl.join(timeout=5.0)

    assert len(results) == 2
    assert any(digest == "fallback" and outcome is True for digest, outcome in results)
    assert any(
        digest == "hardlink" and isinstance(outcome, ValueError) and "provenance" in str(outcome)
        for digest, outcome in results
    )
    assert json.loads(prov.read_text(encoding="ascii"))["images_sha256"] == "fallback"
