# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Unit tests for the benchmark regression gate (pure CPU, no GPU required)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import benchmark_check as gate


def _row(**overrides) -> gate.BenchmarkRow:
    base = dict(
        preset="balanced",
        scene="bicycle",
        train_loop_s=20.0,
        psnr_db=25.10,
        ssim=0.7545,
        final_gaussians=2_490_000,
        vram_bytes=int(2.80 * 1024**3),
        sort_overflows=0,
        heldout_sort_overflows=0,
        steps=3000,
        gpu="AMD Radeon RX 7900 XT",
    )
    base.update(overrides)
    return gate.BenchmarkRow(**base)


def test_identical_rows_pass_cleanly() -> None:
    ref = _row()
    report = gate.compare_rows([ref], [ref])
    assert report.status == "PASS"
    assert len(report.verdicts) == 1
    assert report.verdicts[0].reasons == ()


def test_speed_regression_warns_then_fails() -> None:
    ref = _row(train_loop_s=20.0)
    warn = gate.compare_rows([ref], [replace(ref, train_loop_s=20.8)])   # +4.0%
    fail = gate.compare_rows([ref], [replace(ref, train_loop_s=21.5)])   # +7.5%
    assert warn.status == "WARN" and "train time" in warn.verdicts[0].reasons[0]
    assert fail.status == "FAIL" and "train time" in fail.verdicts[0].reasons[0]


def test_psnr_and_ssim_drops_are_caught() -> None:
    ref = _row(psnr_db=25.10, ssim=0.7545)
    assert gate.compare_rows([ref], [replace(ref, psnr_db=25.03)]).status == "WARN"
    assert gate.compare_rows([ref], [replace(ref, psnr_db=24.95)]).status == "FAIL"
    assert gate.compare_rows([ref], [replace(ref, ssim=0.7525)]).status == "WARN"
    assert gate.compare_rows([ref], [replace(ref, ssim=0.7505)]).status == "FAIL"


def test_splat_bloat_and_vram_jump_are_caught() -> None:
    ref = _row(final_gaussians=2_000_000, vram_bytes=int(3.0 * 1024**3))
    assert gate.compare_rows([ref], [replace(ref, final_gaussians=2_140_000)]).status == "WARN"
    assert gate.compare_rows([ref], [replace(ref, final_gaussians=2_250_000)]).status == "FAIL"
    assert gate.compare_rows([ref], [replace(ref, vram_bytes=ref.vram_bytes + 80 * 1024**2)]).status == "WARN"
    assert gate.compare_rows([ref], [replace(ref, vram_bytes=ref.vram_bytes + 160 * 1024**2)]).status == "FAIL"


def test_any_sort_overflow_fails_immediately() -> None:
    ref = _row()
    report = gate.compare_rows([ref], [replace(ref, sort_overflows=1)])
    assert report.status == "FAIL"
    assert any("sort overflows" in r for r in report.verdicts[0].reasons)


def test_load_checked_in_csvs_and_auto_match_gpu() -> None:
    expected_default_keys = {
        (preset, scene) for preset in gate.DEFAULT_PRESETS for scene in gate.DEFAULT_SCENES
    }
    for gpu in (
        "NVIDIA GeForce RTX 4090",
        "NVIDIA GeForce RTX 4080",
        "AMD Radeon RX 7900 XT",
        "NVIDIA GeForce RTX 4050 Laptop GPU",
    ):
        csv_path = gate.find_default_baseline_csv(gpu)
        assert csv_path is not None and csv_path.is_file(), gpu
        rows = gate.load_rows(csv_path)
        keys = {r.key for r in rows}
        assert expected_default_keys <= keys, (gpu, sorted(expected_default_keys - keys))
        if gpu == "NVIDIA GeForce RTX 4050 Laptop GPU":
            all_keys = {(p, s) for p in gate.DEFAULT_PRESETS for s in gate.ALL_SCENES}
            assert all_keys <= keys


def test_scene_suites_and_default_selection() -> None:
    default_args = gate.build_parser().parse_args([])
    assert gate.resolve_scenes(default_args.scenes) == list(gate.MIPNERF360_SCENES)
    assert len(gate.resolve_scenes("mipnerf360")) == 9
    assert len(gate.resolve_scenes("all")) == 13
    assert gate.resolve_scenes("quick") == ["bicycle", "kitchen"]
    assert gate.resolve_scenes("quick,stump,bicycle") == ["bicycle", "kitchen", "stump"]
    assert gate.resolve_scenes("tandt,db") == ["train", "truck", "drjohnson", "playroom"]


def test_missing_baseline_scenes_fail_fast_before_running(tmp_path, monkeypatch, capsys) -> None:
    base_file = tmp_path / "base.json"
    gate.save_snapshot(base_file, [_row(preset="ultrafast", scene="bicycle")], {})
    monkeypatch.setattr(gate, "probe_gpu", lambda backend: "Test GPU")

    def _must_not_run(*args, **kwargs):
        raise AssertionError("run_suite should not be called when baseline is missing scenes")

    monkeypatch.setattr(gate, "run_suite", _must_not_run)
    rc = gate.main(["--scenes", "bicycle,truck", "--presets", "ultrafast", "--baseline", str(base_file)])
    assert rc == 2
    assert "truck" in capsys.readouterr().err


def test_snapshot_roundtrip_and_offline_cli_exit_code(tmp_path, capsys) -> None:
    base_rows = [_row(scene="bicycle"), _row(scene="kitchen", train_loop_s=35.0, psnr_db=31.0)]
    ok_rows = [replace(r, train_loop_s=r.train_loop_s * 0.98) for r in base_rows]
    bad_rows = [replace(base_rows[0], psnr_db=24.5), base_rows[1]]

    base_file = tmp_path / "base.json"
    ok_file = tmp_path / "ok.json"
    bad_file = tmp_path / "bad.json"
    md_file = tmp_path / "report.md"
    gate.save_snapshot(base_file, base_rows, {"gpu": "AMD Radeon RX 7900 XT"})
    gate.save_snapshot(ok_file, ok_rows, {"gpu": "AMD Radeon RX 7900 XT"})
    gate.save_snapshot(bad_file, bad_rows, {"gpu": "AMD Radeon RX 7900 XT"})

    assert gate.main(["--compare", str(base_file), str(ok_file), "--markdown", str(md_file)]) == 0
    report_text = md_file.read_text(encoding="utf-8")
    assert "### Benchmark Gate: **PASS**" in report_text
    assert "*mean (2)*" in report_text

    assert gate.main(["--compare", str(base_file), str(bad_file)]) == 1
    assert "### Benchmark Gate: **FAIL**" in capsys.readouterr().out


def test_ensure_stbn_assets_downloads_once_and_mirrors_to_worktree(tmp_path, monkeypatch) -> None:
    import numpy as np
    from trainer.backend.render import stbn_table
    from trainer.frontend import stbn_download

    repo_root = tmp_path / "repo"
    worktree = tmp_path / "wt"
    repo_root.mkdir()
    worktree.mkdir()

    downloads: list[Path] = []

    def fake_download(cache_dir=None, *, force=False, keep_zip=False, log=print):
        target = stbn_table.nvidia_volume_path(cache_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        vol = np.zeros(
            (stbn_table.NVIDIA_SLICES, stbn_table.NVIDIA_HEIGHT, stbn_table.NVIDIA_WIDTH),
            dtype=np.uint8,
        )
        np.save(target, vol)
        downloads.append(Path(cache_dir))
        return target

    monkeypatch.setattr(stbn_download, "download", fake_download)

    vol = gate.ensure_stbn_assets(dataset_root=repo_root, code_root=worktree)
    assert vol == stbn_table.nvidia_volume_path(repo_root / ".stbn")
    assert len(downloads) == 1
    assert stbn_download.is_valid_nvidia_volume(stbn_table.nvidia_volume_path(repo_root / ".stbn"))
    assert stbn_download.is_valid_nvidia_volume(stbn_table.nvidia_volume_path(worktree / ".stbn"))

    # Subsequent calls reuse the populated cache without downloading again.
    gate.ensure_stbn_assets(dataset_root=repo_root, code_root=worktree)
    assert len(downloads) == 1


def test_run_suite_ensures_stbn_only_for_uncached_stbn_presets(tmp_path, monkeypatch) -> None:
    import json
    import subprocess

    dataset_root = tmp_path / "repo"
    code_root = tmp_path / "wt"
    (dataset_root / "datasets" / "360_v2" / "bicycle").mkdir(parents=True)
    (code_root / "src").mkdir(parents=True)

    monkeypatch.setattr(gate, "source_fingerprint", lambda _root: ("deadbeef00", "1234567890"))
    ensured: list[tuple[Path, Path | None]] = []
    monkeypatch.setattr(
        gate,
        "ensure_stbn_assets",
        lambda dataset_root=gate.REPO_ROOT, code_root=None: ensured.append((dataset_root, code_root)),
    )

    def fake_run(cmd, cwd, env, check):
        run_name = cmd[cmd.index("--run-name") + 1]
        out_dir = Path(cwd) / "outputs" / "train" / run_name
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "run_report.json").write_text(json.dumps({
            "timing": {"train_wall_s": 10.0},
            "quality": {"psnr_srgb": 27.0, "ssim_srgb": 0.8},
            "model": {"n_gaussians": 1_000_000},
            "iters_completed": 3000,
            "device": {"adapter_name": "Test GPU"},
        }), encoding="utf-8")
        (out_dir / "test_psnr.json").write_text(json.dumps({
            "vram_usage_bytes": 1024**3,
            "sort_overflows": 0,
            "heldout_sort_overflows": 0,
        }), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(gate.subprocess, "run", fake_run)

    # Balanced does not use STBN -> ensure_stbn_assets not called.
    gate.run_suite(code_root, ["bicycle"], ["balanced"], dataset_root=dataset_root)
    assert ensured == []

    # Uncached ultrafast run -> ensure_stbn_assets called once with both roots.
    gate.run_suite(code_root, ["bicycle"], ["ultrafast"], dataset_root=dataset_root)
    assert ensured == [(dataset_root, code_root)]

    # Cached ultrafast re-run without --force -> ensure_stbn_assets not called again.
    ensured.clear()
    gate.run_suite(code_root, ["bicycle"], ["ultrafast"], dataset_root=dataset_root)
    assert ensured == []
