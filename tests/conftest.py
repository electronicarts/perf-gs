# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Shared pytest setup for CPU and GPU tests and standalone scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import slangpy as spy

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

_RUNNING_SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts" / "running")
if _RUNNING_SCRIPTS not in sys.path:
    sys.path.append(_RUNNING_SCRIPTS)

from _gpu_testkit import (  # noqa: E402
    BACKENDS,
    close_pooled_devices,
    configure_required_backends,
    get_gpu_device,
    install_kernel_cache,
    pooled_devices,
)

_GPU_FIXTURE_NAMES = frozenset({"gpu_device", "math_module", "copy_gpu", "sh_pipeline"})


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--require-backends",
        action="store",
        default="",
        help="Comma-separated GPU backends (e.g. 'vulkan,d3d12') that fail instead of skipping when unavailable.",
    )


def pytest_configure(config: pytest.Config) -> None:
    configure_required_backends(str(config.getoption("--require-backends") or ""))
    install_kernel_cache()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    close_pooled_devices()


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    gpu_mark = pytest.mark.gpu
    for item in items:
        fixturenames = getattr(item, "fixturenames", ())
        if _GPU_FIXTURE_NAMES.intersection(fixturenames):
            item.add_marker(gpu_mark)


@pytest.fixture(autouse=True)
def close_test_devices():
    """Release ad-hoc per-test devices while keeping the session GPU pool alive."""
    existing = set(spy.Device.get_created_devices()) | set(pooled_devices())
    yield
    keep = existing | set(pooled_devices())
    for device in spy.Device.get_created_devices():
        if device not in keep:
            device.close()


@pytest.fixture(scope="session", params=BACKENDS)
def gpu_device(request: pytest.FixtureRequest) -> spy.Device:
    return get_gpu_device(request.param)


@pytest.fixture(scope="session")
def math_module(gpu_device):
    return spy.Module.load_from_file(gpu_device, str(Path(__file__).with_name("shaders") / "math_tests.slang"))


@pytest.fixture
def write_sparse_scene():
    """A two-view PINHOLE model and matching rasters for pipeline tests."""
    from PIL import Image

    def write_model(sparse: Path, images: Path | None = None) -> None:
        sparse.mkdir(parents=True, exist_ok=True)
        (sparse / "cameras.txt").write_text("1 PINHOLE 16 16 16 16 8 8\n", encoding="ascii")
        (sparse / "images.txt").write_text(
            "1 1 0 0 0 0 0 0 1 a.jpg\n8 8 1\n"
            "2 1 0 0 0 -1 0 0 1 b.jpg\n4 8 1\n",
            encoding="ascii",
        )
        (sparse / "points3D.txt").write_text(
            "1 0 0 4 128 128 128 0 1 0 2 0\n", encoding="ascii",
        )
        if images is not None:
            images.mkdir(parents=True, exist_ok=True)
            for name in ("a.jpg", "b.jpg"):
                Image.new("RGB", (16, 16)).save(images / name)

    return write_model
