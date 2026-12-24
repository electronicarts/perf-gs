# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Run a PERF-GS experiment on the two InstantGS development scenes, sequentially.

Example: python scripts/running/instantgs_ablation.py --name pruning10 --truck datasets/tandt/truck -- --optimizer-prune-fraction 0.1
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="experiment label")
    parser.add_argument("--bicycle", type=Path, default=REPO / "datasets/360_v2/bicycle")
    parser.add_argument("--truck", type=Path, default=REPO / "datasets/tandt/truck")
    parser.add_argument("--scenes", nargs="+", choices=("bicycle", "truck"), default=("bicycle", "truck"))
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", default="balanced")
    parser.add_argument("--backend", default="vulkan", choices=("vulkan", "d3d12"))
    parser.add_argument("flags", nargs=argparse.REMAINDER, help="trainer arguments after --")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("--name must contain only letters, digits, hyphens and underscores")
    flags = args.flags[1:] if args.flags[:1] == ["--"] else args.flags
    scenes = {"bicycle": (args.bicycle, 4), "truck": (args.truck, 2)}
    for scene in args.scenes:
        if not scenes[scene][0].is_dir():
            parser.error(f"Dataset directory missing for {scene}: {scenes[scene][0]}")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    name = f"{args.name}_{stamp}"
    output = REPO / "outputs/instantgs_ablation" / name
    output.mkdir(parents=True)
    columns = ("scene", "run_name", "iters", "psnr_srgb", "ssim_srgb", "train_wall_s",
               "setup_wall_s", "process_wall_s", "optimizer_pruned_total",
               "n_gaussians", "max_splats", "peak_sort_pairs", "sort_overflows",
               "heldout_sort_overflows", "vram_usage_bytes")
    failures = []
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for scene in args.scenes:
            path, scale = scenes[scene]
            run = f"instantgs_{name}_{scene}"
            log_path = output / f"{scene}.log"
            cmd = [sys.executable, "-m", "trainer.frontend.app", "--scene", str(path.resolve()),
                   "--downsample", str(scale), "--preset", args.preset, "--iters", str(args.iters),
                   "--seed", str(args.seed), "--backend", args.backend, "--no-viewer",
                   "--final-test-psnr", "--run-report", *flags, "--run-name", run]
            print(f"[ablation] Starting {run}", flush=True)
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
            report_path = REPO / "outputs/train" / run / "run_report.json"
            psnr_path = report_path.with_name("test_psnr.json")
            if result.returncode or not report_path.is_file() or not psnr_path.is_file():
                print(f"[ablation] Failed {scene}; see {log_path}", flush=True)
                failures.append(scene)
                continue
            data = json.loads(psnr_path.read_text(encoding="utf-8"))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            density_log = report_path.with_name("densify_log.jsonl")
            pruned = 0
            if density_log.is_file():
                pruned = sum(json.loads(line).get("optimizer_pruned", 0)
                             for line in density_log.read_text(encoding="utf-8").splitlines() if line.strip())
            row = {**{key: data.get(key) for key in columns}, "scene": scene, "run_name": run,
                   "ssim_srgb": report["quality"]["ssim_srgb"],
                   "setup_wall_s": report["timing"].get("setup_wall_s"),
                   "process_wall_s": report["timing"]["process_wall_s"],
                   "optimizer_pruned_total": pruned}
            writer.writerow(row)
            file.flush()
            print(f"[ablation] {scene}: {row['train_wall_s']:.3f}s, {row['psnr_srgb']:.3f} dB, "
                  f"SSIM {row['ssim_srgb']:.4f}, {row['n_gaussians']:,} splats", flush=True)
    print(f"[ablation] Results: {output / 'results.csv'}", flush=True)
    if failures:
        sys.exit(f"Failed scenes: {', '.join(failures)}")


if __name__ == "__main__":
    main()
