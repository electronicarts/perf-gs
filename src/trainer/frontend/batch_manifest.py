# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Write batch results without leaving a partially written manifest."""
import json
from pathlib import Path


def write_manifest(path: Path, jobs: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(jobs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
