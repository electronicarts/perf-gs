# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

import json
from pathlib import Path
from types import SimpleNamespace

from _ui_testkit import RecordingPanel

from trainer.frontend.cli import build_parser
from trainer.frontend.batch_manifest import write_manifest
from trainer.frontend.hub import TrainingHub
from trainer.frontend.settings import TrainingSetup
from trainer.frontend.viewer.session import BATCH_PAGE_SIZE, DatasetInfo, MODE_HUB, ResultInfo, Session
from trainer.frontend.viewer.ui.sections import Actions, batch_section


def make_hub():
    args = build_parser().parse_args(["--hub"])
    state = Session(MODE_HUB, setup=TrainingSetup.from_args(args))
    viewer = SimpleNamespace(state=state, is_alive=lambda: True, stop_requested=lambda: False)
    hub = TrainingHub(SimpleNamespace(args=args, _viewer=viewer, viewer=viewer))
    return state, hub


def enqueue(state, hub, scene, preset):
    state.dataset_ready(DatasetInfo(path=scene, scene_dir=scene))
    state.setup.set_index("preset", ("ultrafast", "balanced", "quality", "quality+").index(preset))
    hub._hub_add_batch()


def test_hub_batch_uses_saved_settings_and_continues_after_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "scene-a", "balanced")
    enqueue(state, hub, "scene-b", "quality")
    enqueue(state, hub, "scene-c", "balanced")
    state.setup.set("iters", 9999)
    calls = []

    def train(scene, setup):
        calls.append((Path(scene).name, setup.get("preset"), setup.get("iters")))
        state.reset_for_new_run()
        if Path(scene).name == "scene-b":
            state.training_failed("bad scene")
        else:
            state.training_completed(ResultInfo(iterations=10))

    def export(path):
        path.write_text("model")
        state.result_exported(str(path), 0.0)
        return True

    monkeypatch.setattr(hub, "_hub_train_scene", train)
    monkeypatch.setattr(hub, "_hub_export_to", export)
    hub._hub_start_batch()
    assert calls == [("scene-a", "balanced", 3000), ("scene-b", "quality", 3500),
                     ("scene-c", "balanced", 3000)]
    assert [job.status for job in hub._batch] == ["completed", "failed", "completed"]
    assert all(Path(job.output).is_file() for job in (hub._batch[0], hub._batch[2]))
    assert "bad scene" in state.batch_snapshot().lines[1]
    assert not state.batch_snapshot().active and state.batch_snapshot().pending == 0


def test_hub_manifest_tracks_jobs_config_and_failures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "scene-a", "balanced")
    enqueue(state, hub, "scene-b", "quality")
    run_dir = tmp_path / "actual-run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text('{"resolved": {"width": 100}}')
    progress = []

    def train(scene, setup):
        path = next(Path("outputs/train").glob("batch-*/batch.json"))
        progress.append(json.loads(path.read_text()))
        state.reset_for_new_run()
        if Path(scene).name == "scene-b":
            state.training_failed("bad scene")
        else:
            state.training_completed(ResultInfo(iterations=10, run_dir=str(run_dir)))

    def export(path):
        path.write_text("model")
        state.result_exported(str(path), 0.0)
        return True

    monkeypatch.setattr(hub, "_hub_train_scene", train)
    monkeypatch.setattr(hub, "_hub_export_to", export)
    hub._hub_start_batch()
    path = next(Path("outputs/train").glob("batch-*/batch.json"))
    jobs = json.loads(path.read_text())
    assert [j["status"] for j in progress[0]] == ["running", "pending"]
    assert [j["status"] for j in progress[1]] == ["completed", "running"]
    assert [j["status"] for j in jobs] == ["completed", "failed"]
    assert jobs[0]["scene"] == str((tmp_path / "scene-a").resolve())
    assert jobs[0]["settings"]["iters"] == 3000
    assert (path.parent / jobs[0]["output"]).read_text() == "model"
    assert Path(jobs[0]["config"]) == run_dir / "config.json"
    assert jobs[1]["error"] == "bad scene" and jobs[1]["output"] is None


def test_hub_batch_stop_leaves_remaining_jobs_pending(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "a", "balanced")
    enqueue(state, hub, "b", "balanced")
    monkeypatch.setattr(hub, "_hub_train_scene", lambda *a: state.training_completed(ResultInfo(iterations=10)))
    hub.app.viewer.stop_requested = lambda: True
    hub._hub_start_batch()
    assert [job.status for job in hub._batch] == ["stopped", "pending"]
    assert state.batch_snapshot().pending == 1
    assert state.snapshot().unexported
    jobs = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert [job["status"] for job in jobs] == ["stopped", "pending"]


def test_hub_batch_failed_export_preserves_model_and_remaining_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "a", "balanced")
    enqueue(state, hub, "b", "balanced")
    monkeypatch.setattr(hub, "_hub_train_scene", lambda *a: state.training_completed(ResultInfo(iterations=10)))

    def fail_export(path):
        state.result_failed("disk full")
        return False

    monkeypatch.setattr(hub, "_hub_export_to", fail_export)
    hub._hub_start_batch()
    assert [job.status for job in hub._batch] == ["failed", "pending"]
    assert state.snapshot().unexported and "disk full" in state.batch_snapshot().lines[0]
    jobs = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert jobs[0]["status"] == "failed" and jobs[0]["error"] == "disk full"
    assert jobs[1]["status"] == "pending"


def test_hub_batch_keeps_partial_model_when_training_ends_early(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "a", "balanced")
    enqueue(state, hub, "b", "balanced")
    monkeypatch.setattr(hub, "_hub_train_scene", lambda *a: state.training_completed(
        ResultInfo(iterations=10, target_iterations=3000)))
    exports = []
    monkeypatch.setattr(hub, "_hub_export_to", exports.append)
    hub._hub_start_batch()
    assert [job.status for job in hub._batch] == ["failed", "pending"]
    assert state.snapshot().unexported and "ended early" in state.batch_snapshot().lines[0]
    assert not exports


def test_hub_batch_continues_after_unexpected_setup_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "a", "balanced")
    enqueue(state, hub, "b", "balanced")

    def train(scene, setup):
        if Path(scene).name == "a":
            raise RuntimeError("could not attach scene")
        state.training_completed(ResultInfo(iterations=3000, target_iterations=3000))

    def export(path):
        path.write_text("model")
        state.result_exported(str(path), 0.0)
        return True

    monkeypatch.setattr(hub, "_hub_train_scene", train)
    monkeypatch.setattr(hub, "_hub_export_to", export)
    hub._hub_start_batch()
    assert [job.status for job in hub._batch] == ["failed", "completed"]
    assert "could not attach scene" in hub._batch[0].error


def test_hub_batch_requires_confirmation_before_discard_and_stbn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "a", "ultrafast")
    state.training_completed(ResultInfo(iterations=10))
    monkeypatch.setattr(hub, "_stbn_download_needed", lambda setup: True)
    hub._hub_start_batch()
    assert state.snapshot().confirm.command == "batch_discard"
    state.take_confirm(accept=True)
    hub._hub_start_batch(allow_discard=True)
    assert state.snapshot().confirm.command == "batch_accept_stbn"
    assert state.snapshot().unexported and hub._batch[0].status == "pending"


def test_batch_panel_tracks_queue_and_disables_controls_while_running():
    state, hub = make_hub()
    state.dataset_ready(DatasetInfo(path="scene", scene_dir="scene"))
    panel, view = RecordingPanel(), state.view()
    batch_section(panel, view, Actions())
    assert panel.find("Add to queue").shown and panel.find("Add to queue").enabled
    hub._hub_add_batch()
    view.sample()
    assert "pending: scene" in panel.screen()
    assert any(widget.shown and widget.rendered() == "pending: scene · balanced"
               for widget in panel.of("text"))
    assert [widget.label for widget in panel.of("button") if widget.shown and widget.label == "X"] == ["X"]
    assert not any("pending: scene" in widget.label for widget in panel.of("button") if widget.shown)
    assert panel.find("Start queue").enabled
    hub._publish_batch(active=True)
    state.training_initializing(3000)
    view.sample()
    assert not panel.find("Add to queue").shown
    assert not panel.find("Start queue").shown
    assert not view.can_drop


def test_remove_queue_entry_uses_stable_id_and_pages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    for _ in range(BATCH_PAGE_SIZE + 2):
        enqueue(state, hub, "same-scene", "balanced")
    removed = []
    panel, view = RecordingPanel(), state.view()
    batch_section(panel, view, Actions(remove_batch=removed.append, change_batch_page=state.change_batch_page))
    assert panel.find("Next queue page").shown
    state.change_batch_page(1)
    view.sample()
    rows = [button for button in panel.of("button") if button.shown and button.label == "X"]
    assert len(rows) == 2
    rows[1].click()
    removed_id = removed[0]
    hub._hub_remove_batch(removed_id)
    hub._hub_remove_batch(removed_id)  # A repeated or stale click cannot remove the next row.
    assert len(hub._batch) == BATCH_PAGE_SIZE + 1
    assert all(job.id != removed_id for job in hub._batch)
    state.change_batch_page(-1)
    view.sample()
    rows = [button for button in panel.of("button") if button.shown and button.label == "X"]
    assert len(rows) == BATCH_PAGE_SIZE


def test_removing_entry_is_disabled_during_batch():
    state, hub = make_hub()
    enqueue(state, hub, "scene", "balanced")
    job_id = hub._batch[0].id
    hub._publish_batch(active=True)
    hub._hub_remove_batch(job_id)
    assert [job.id for job in hub._batch] == [job_id]


def test_remove_queue_command_is_serviced_by_hub(monkeypatch):
    state, hub = make_hub()
    enqueue(state, hub, "a", "balanced")
    enqueue(state, hub, "b", "quality")
    job_id = hub._batch[0].id
    alive = iter((True, False))
    hub.app.viewer.is_alive = lambda: next(alive)
    monkeypatch.setattr("trainer.frontend.hub.time.sleep", lambda _: None)
    state.request(f"remove_batch:{job_id}")
    hub._hub_choose_scene(None)
    assert len(hub._batch) == 1 and hub._batch[0].settings["preset"] == "quality"


def test_removing_middle_entry_then_runs_remaining_jobs_in_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    for scene in ("a", "b", "c"):
        enqueue(state, hub, scene, "balanced")

    panel, view = RecordingPanel(), state.view()
    batch_section(panel, view, Actions(remove_batch=hub._hub_remove_batch))
    buttons = [button for button in panel.of("button") if button.shown and button.label == "X"]
    buttons[1].click()
    assert [Path(job.scene).name for job in hub._batch] == ["a", "c"]

    trained = []

    def train(scene, setup):
        trained.append(Path(scene).name)
        state.reset_for_new_run()
        state.training_completed(ResultInfo(iterations=10))

    def export(path):
        path.write_text("model")
        state.result_exported(str(path), 0.0)
        return True

    monkeypatch.setattr(hub, "_hub_train_scene", train)
    monkeypatch.setattr(hub, "_hub_export_to", export)
    hub._hub_start_batch()

    manifest = json.loads(next(Path("outputs/train").glob("batch-*/batch.json")).read_text())
    assert trained == ["a", "c"]
    assert [(Path(job["scene"]).name, job["status"], job["output"]) for job in manifest] == [
        ("a", "completed", "001/output.ply"), ("c", "completed", "002/output.ply")]


def test_manifest_error_prevents_training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "scene", "balanced")

    def fail_write(*args):
        raise OSError("disk full")

    trained = []
    monkeypatch.setattr("trainer.frontend.hub.write_manifest", fail_write)
    monkeypatch.setattr(hub, "_hub_train_scene", lambda *args: trained.append(args))
    hub._hub_start_batch()
    assert not trained and hub._batch[0].status == "pending"
    assert any("disk full" in notice.text for notice in state.snapshot().notices)


def test_manifest_error_between_jobs_preserves_completed_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, hub = make_hub()
    enqueue(state, hub, "a", "balanced")
    enqueue(state, hub, "b", "balanced")
    saves = []
    trained = []

    def save(path, jobs):
        saves.append(path)
        if len(saves) == 4:
            raise OSError("disk full")
        write_manifest(path, jobs)

    def train(scene, setup):
        trained.append(scene)
        state.training_completed(ResultInfo(iterations=10))

    def export(path):
        path.write_text("model")
        state.result_exported(str(path), 0.0)
        return True

    monkeypatch.setattr("trainer.frontend.hub.write_manifest", save)
    monkeypatch.setattr(hub, "_hub_train_scene", train)
    monkeypatch.setattr(hub, "_hub_export_to", export)
    hub._hub_start_batch()
    jobs = json.loads(saves[0].read_text())
    assert len(trained) == 1
    assert [job.status for job in hub._batch] == ["completed", "pending"]
    assert [job["status"] for job in jobs] == ["completed", "pending"]
    assert (saves[0].parent / jobs[0]["output"]).read_text() == "model"
