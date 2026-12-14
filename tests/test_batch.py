# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import json
from pathlib import Path
from types import SimpleNamespace

from trainer.frontend import batch


def test_batch_runs_combinations_and_continues_after_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commands = []

    def run(command, *, check):
        commands.append(command)
        assert check is False
        run_name = command[command.index("--run-name") + 1]
        output = Path("outputs/train") / run_name / "output.ply"
        if len(commands) != 2:
            output.parent.mkdir(parents=True)
            output.write_text("model")
            (output.parent / "config.json").write_text('{"iters": 20}')
            (output.parent / "log.jsonl").write_text('{"event": "train_complete", "iters": 20}\n')
        return SimpleNamespace(returncode=1 if len(commands) == 2 else 0)

    monkeypatch.setattr(batch.subprocess, "run", run)
    args = batch.build_parser().parse_args([
        "--scene", "scene-a", "--scene", "scene-b", "--preset", "balanced",
        "--preset", "quality", "--iters", "20", "--backend", "vulkan",
    ])
    assert batch.run_batch(args) == 1
    jobs = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert [(Path(j["scene"]).name, j["preset"], j["status"]) for j in jobs] == [
        ("scene-a", "balanced", "completed"), ("scene-a", "quality", "failed"),
        ("scene-b", "balanced", "completed"), ("scene-b", "quality", "completed"),
    ]
    assert jobs[0]["settings"]["iters"] == 20
    manifest_dir = next(Path("outputs/train").glob("batch-*"))
    assert (manifest_dir / jobs[0]["output"]).read_text() == "model"
    assert json.loads((manifest_dir / jobs[0]["config"]).read_text())["iters"] == 20
    assert "code 1" in jobs[1]["error"]
    assert len({c[c.index("--run-name") + 1] for c in commands}) == 4
    assert all("--save-ply" in c and "--no-viewer" in c and c[c.index("--iters") + 1] == "20"
               for c in commands)


def test_batch_records_interrupt_and_leaves_remaining_jobs_pending(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(batch.subprocess, "run", interrupt)
    args = batch.build_parser().parse_args(["--scene", "a", "--scene", "b"])
    assert batch.run_batch(args) == 130
    jobs = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert [j["status"] for j in jobs] == ["interrupted", "pending"]
    assert all(j["preset"] == "balanced" for j in jobs)


def test_batch_requires_export_for_success(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    args = batch.build_parser().parse_args(["--scene", "a"])
    assert batch.run_batch(args) == 1
    jobs = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert jobs[0]["status"] == "failed"


def test_batch_detects_partial_training_and_convergence(tmp_path):
    (tmp_path / "config.json").write_text('{"iters": 3000}')
    log = tmp_path / "log.jsonl"
    log.write_text('{"event": "train_complete", "iters": 20}\n')
    assert not batch._finished_training(tmp_path)
    log.write_text('{"event": "train_complete", "iters": 20}\n'
                   '{"event": "training_stop", "stop_reason": "interrupted"}\n')
    assert not batch._finished_training(tmp_path)
    log.write_text('{"event": "train_complete", "iters": 20}\n'
                   '{"event": "training_stop", "stop_reason": "plateau"}\n')
    assert batch._finished_training(tmp_path)


def test_batch_continues_if_a_process_cannot_start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def run(command, *, check):
        calls.append(command)
        if len(calls) == 1:
            raise OSError("process unavailable")
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(batch.subprocess, "run", run)
    args = batch.build_parser().parse_args(["--scene", "a", "--scene", "b"])
    assert batch.run_batch(args) == 1
    jobs = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert len(calls) == 2
    assert jobs[0]["status"] == "failed" and jobs[0]["error"] == "process unavailable"
