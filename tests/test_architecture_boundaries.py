# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Executable architecture boundaries introduced by the refactor."""

from __future__ import annotations

import ast
from pathlib import Path

from trainer.backend.memory import buffers
from trainer.config import config
from trainer.config.config_types import DensificationMode
from trainer.backend.densify.simple_densifier import SimpleDensifier


ROOT = Path(__file__).resolve().parent.parent


def test_densify_modules_do_not_reach_into_pipeline_privates() -> None:
    private_uses = []
    for path in (ROOT / "src/trainer/backend/densify").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not node.attr.startswith("_"):
                continue
            if isinstance(node.value, ast.Name) and node.value.id == "pipeline":
                private_uses.append((path.name, node.lineno, node.attr))
    assert private_uses == []


def test_simple_densifier_has_narrow_constructor() -> None:
    parameter_names = tuple(SimpleDensifier.__init__.__annotations__)
    assert "pipeline" not in parameter_names
    assert "buffers" not in parameter_names
    assert {"primitive", "adam", "resources", "eta", "scan", "kernels", "commands"} \
        <= set(parameter_names)


def test_capability_resources_are_real_dataclasses() -> None:
    # These are allocation owners, not Protocols or ad-hoc dict wrappers.
    for capability in (
        buffers.PrimitiveStorage,
        buffers.AdamResources,
        buffers.ScanResources,
        buffers.DensificationResources,
        buffers.EtaResources,
        buffers.GeometryResources,
    ):
        assert hasattr(capability, "__dataclass_fields__")


def test_pipeline_configuration_is_responsibility_scoped() -> None:
    assert not hasattr(config, "RenderConfig")
    assert tuple(config.RasterConfig.__dataclass_fields__) == (
        "z_near_cull", "cluster_cull", "mip_enabled", "kernel_size")
    assert tuple(config.CompositorConfig.__dataclass_fields__) == (
        "extinction_hardness",)
    assert tuple(config.LossConfig.__dataclass_fields__) == (
        "alpha_weight", "ssim_weight", "l2_weight")
    assert tuple(config.GeometrySupervisionConfig.__dataclass_fields__) == (
        "depth_weight", "normal_weight", "curvature_weight",
        "depth_scale", "model", "model_path")
    assert tuple(config.RegularizationConfig.__dataclass_fields__) == (
        "opacity_weight", "scale_weight")


def test_fastgs_importance_path_is_absent() -> None:
    forbidden_symbols = {
        "importance_score", "importance_score_accum", "FastGS",
        "densify_score", "growth_budget", "prune_budget",
        "error_mask", "l1_map", "l1_minmax", "loss_thresh",
    }
    production = []
    for root in (ROOT / "src" / "trainer", ROOT / "shaders"):
        for path in root.rglob("*"):
            if path.suffix in {".py", ".slang"}:
                production.append(path.read_text(encoding="utf-8"))
    text = "\n".join(production)
    assert all(symbol not in text for symbol in forbidden_symbols)
    assert tuple(mode.value for mode in DensificationMode) == (
        "none", "simple", "structure_aware")
    for field in (
        "importance_score_accum", "growth_budget", "prune_budget",
        "error_mask", "l1_map", "l1_minmax", "densify_score",
    ):
        assert field not in buffers.GaussianBuffers.__dataclass_fields__
    for shader in (
        "clear_importance.slang", "compute_error_mask.slang",
        "decide_actions.slang", "score_forward.slang",
    ):
        assert not (ROOT / "shaders" / "densify" / shader).exists()


def _imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append((node.lineno, node.module))
        elif isinstance(node, ast.Import):
            modules.extend((node.lineno, alias.name) for alias in node.names)
    return modules


def test_backend_never_imports_frontend() -> None:
    """The frontend drives the backend engine; the engine must never depend on
    the application layer. Enforces the frontend/backend split as an executable
    boundary."""
    backend = ROOT / "src" / "trainer" / "backend"
    offenders = [
        (path.relative_to(ROOT).as_posix(), lineno, module)
        for path in backend.rglob("*.py")
        for lineno, module in _imported_modules(path)
        if module.startswith("trainer.frontend")
    ]
    assert offenders == []


def test_shared_layers_do_not_import_frontend_or_backend() -> None:
    """config/data/common are the shared kernel: they must not reach
    up into either the frontend or the backend."""
    offenders = []
    for layer in ("config", "data", "common"):
        for path in (ROOT / "src" / "trainer" / layer).rglob("*.py"):
            for lineno, module in _imported_modules(path):
                if module.startswith(("trainer.frontend", "trainer.backend")):
                    offenders.append((path.relative_to(ROOT).as_posix(), lineno, module))
    assert offenders == []


def test_backend_compute_passes_share_base_and_densifier_hierarchy() -> None:
    from trainer.backend.compute.algorithms import PrefixScan, RadixSort
    from trainer.backend.compute.passes import ComputePass
    from trainer.backend.densify.densifier import Densifier
    from trainer.backend.densify.morton import MortonReorder
    from trainer.backend.densify.opacity import OpacityReset
    from trainer.backend.densify.removal import RemovalPruner
    from trainer.backend.densify.statistics import DensifyStatistics
    from trainer.backend.densify.structure_densifier import StructureDensifier
    from trainer.backend.densify.structure_tensor import StructureTensor
    from trainer.backend.memory.arena import ArenaCommitter
    from trainer.backend.optimize.adam import AdamOptimizer
    from trainer.backend.optimize.regularization import Regularizer
    from trainer.backend.render.backward import RasterBackward
    from trainer.backend.render.geometry import GeometrySupervision, GeometryVisualizer
    from trainer.backend.render.losses import ImageLoss
    from trainer.backend.render.mip_filter import MipFilter
    from trainer.backend.render.rasterizer import Rasterizer

    recordable = (
        Rasterizer, ImageLoss, RasterBackward, MipFilter, GeometryVisualizer,
        Regularizer, AdamOptimizer,
        MortonReorder, SimpleDensifier, StructureDensifier, StructureTensor, RemovalPruner,
    )
    multi_op = (
        PrefixScan, RadixSort, ArenaCommitter, DensifyStatistics,
        OpacityReset, GeometrySupervision,
    )

    for cls in (*recordable, *multi_op):
        assert issubclass(cls, ComputePass), cls.__name__
        assert cls.KERNELS, f"{cls.__name__} must declare KERNELS"
    for cls in recordable:
        assert callable(getattr(cls, "record", None)), f"{cls.__name__} must define record()"

    for densifier in (SimpleDensifier, StructureDensifier):
        assert issubclass(densifier, Densifier)
        assert set(Densifier.KERNELS) <= set(densifier.KERNELS)


def test_compute_pass_merges_inherited_and_extra_kernels() -> None:
    from types import SimpleNamespace
    from trainer.backend.compute.passes import ComputePass

    class BasePass(ComputePass):
        KERNELS = {"a": ("base.slang", "a"), "b": ("base.slang", "b")}

    class ChildPass(BasePass):
        KERNELS = {"b": ("child.slang", "b2"), "c": ("child.slang", "c")}
        EXTRA = {"d": ("extra.slang", "d")}

    loaded = {}
    library = SimpleNamespace(load=lambda specs: loaded.update(specs) or SimpleNamespace(**specs))
    instance = ChildPass(commands=None, kernels=library, extra_kernels=(ChildPass.EXTRA,))  # type: ignore[arg-type]

    assert BasePass.KERNELS == {"a": ("base.slang", "a"), "b": ("base.slang", "b")}
    assert ChildPass.KERNELS == {
        "a": ("base.slang", "a"),
        "b": ("child.slang", "b2"),
        "c": ("child.slang", "c"),
    }
    assert loaded == {**ChildPass.KERNELS, "d": ("extra.slang", "d")}
    assert instance._k.d == ("extra.slang", "d")


def test_command_recorder_after_submit_defers_until_submit_succeeds() -> None:
    import pytest
    from types import SimpleNamespace
    from trainer.backend.compute.gpu import CommandRecorder, SubmitHandle

    events = []

    class FakeRuntime:
        def command_batch(self, label: str):
            events.append(("begin", label))
            return SimpleNamespace(label=label)

        def submit(self, batch):
            events.append(("submit", batch.label))
            return SubmitHandle(7)

    recorder = CommandRecorder(FakeRuntime())  # type: ignore[arg-type]
    with recorder.recording("ok"):
        recorder.after_submit(lambda: events.append(("commit", "ok")))
        assert ("commit", "ok") not in events
    assert events == [("begin", "ok"), ("submit", "ok"), ("commit", "ok")]

    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with recorder.recording("fail"):
            recorder.after_submit(lambda: events.append(("commit", "fail")))
            raise RuntimeError("boom")
    assert events == [("begin", "fail")]

    # Outside a batch, commits run immediately.
    events.clear()
    recorder.after_submit(lambda: events.append(("immediate",)))
    assert events == [("immediate",)]
