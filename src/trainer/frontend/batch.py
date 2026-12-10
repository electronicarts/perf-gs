# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Run scene and preset combinations sequentially using the headless trainer."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

from trainer.frontend.batch_manifest import write_manifest
from trainer.frontend.settings import PRESETS


def _finished_training(run_dir: Path) -> bool:
    """The trainer can export a partial model even when training ended early."""
    try:
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        completed = stop = None
        with (run_dir / "log.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("event") == "train_complete":
                    completed = event
                elif event.get("event") == "training_stop":
                    stop = event
        if completed is None:
            return False
        if stop is not None:
            return stop.get("stop_reason") in ("plateau", "iteration_limit")
        return int(config["iters"]) > 0 and int(completed["iters"]) >= int(config["iters"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", action="append", required=True, metavar="PATH",
                        help="COLMAP scene folder; repeat for multiple scenes")
    parser.add_argument("--preset", action="append", choices=tuple(PRESETS),
                        help="training preset; repeat for multiple presets (default: balanced)")
    parser.add_argument("--iters", type=int, help="override iterations for every run")
    parser.add_argument("--downsample", type=int, help="override image downsampling for every run")
    parser.add_argument("--backend", choices=("vulkan", "d3d12"), help="GPU backend")
    return parser


def run_batch(args: argparse.Namespace) -> int:
    root = Path("outputs/train")
    root.mkdir(parents=True, exist_ok=True)
    batch_dir = Path(tempfile.mkdtemp(prefix="batch-", dir=root))
    jobs = [
        {"index": index, "scene": str(Path(scene).expanduser().resolve()), "preset": preset,
         "settings": {"preset": preset, "iters": args.iters, "downsample": args.downsample,
                      "backend": args.backend},
         "status": "pending", "output": f"{index:03d}/output.ply",
         "config": f"{index:03d}/config.json", "error_log": f"{index:03d}/errors.log"}
        for index, (scene, preset) in enumerate(product(args.scene, args.preset or ["balanced"]), 1)
    ]
    summary = batch_dir / "batch.json"

    def save() -> None:
        write_manifest(summary, jobs)

    save()
    print(f"Batch: {batch_dir} ({len(jobs)} runs)", flush=True)
    for index, job in enumerate(jobs, 1):
        command = [sys.executable, "-m", "trainer.frontend.app", "--no-viewer", "--save-ply",
                   "--scene", job["scene"], "--preset", job["preset"],
                   "--run-name", f"{batch_dir.name}/{index:03d}"]
        for option in ("iters", "downsample", "backend"):
            value = getattr(args, option)
            if value is not None:
                command.extend((f"--{option}", str(value)))
        job["status"] = "running"
        save()
        print(f"\n[{index}/{len(jobs)}] {job['scene']} ({job['preset']})", flush=True)
        started = time.monotonic()
        try:
            result = subprocess.run(command, check=False)
        except KeyboardInterrupt:
            job["status"] = "interrupted"
            job["seconds"] = round(time.monotonic() - started, 2)
            save()
            print(f"\nBatch interrupted. Summary: {summary}", flush=True)
            return 130
        except OSError as error:
            job["status"] = "failed"
            job["error"] = str(error)
            job["seconds"] = round(time.monotonic() - started, 2)
            save()
            print(f"[{index}/{len(jobs)}] failed to launch: {error}", flush=True)
            continue
        job["seconds"] = round(time.monotonic() - started, 2)
        job["exit_code"] = result.returncode
        output = batch_dir / job["output"]
        job["status"] = ("completed" if result.returncode == 0 and output.is_file()
                         and _finished_training(output.parent) else "failed")
        if job["status"] == "failed":
            job["error"] = (f"Trainer exited with code {result.returncode}"
                            if result.returncode else "Training did not finish or output is missing")
        save()
        print(f"[{index}/{len(jobs)}] {job['status']} in {job['seconds']:.1f}s", flush=True)

    print(f"\nBatch summary: {summary}")
    for job in jobs:
        print(f"  {job['status']:9} {job['preset']:9} {job['scene']} -> {batch_dir / job['output']}")
    return 0 if all(job["status"] == "completed" for job in jobs) else 1


def main() -> None:
    raise SystemExit(run_batch(build_parser().parse_args()))


if __name__ == "__main__":
    main()
