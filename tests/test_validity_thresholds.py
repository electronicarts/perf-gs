# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The binary training mask and resampled alpha have distinct thresholds."""

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from trainer.data.validity import FULL_ALPHA_SUPPORT_THRESHOLD, VALIDITY_ALPHA_THRESHOLD
from trainer.frontend.evaluation.validity import view_validity


def test_python_and_shader_validity_thresholds_match():
    shader = Path(__file__).resolve().parents[1] / "shaders" / "common" / "validity.slang"
    match = re.search(r"VALIDITY_ALPHA_THRESHOLD\s*=\s*([0-9.]+)", shader.read_text())
    assert match is not None
    assert float(match.group(1)) == VALIDITY_ALPHA_THRESHOLD
    assert FULL_ALPHA_SUPPORT_THRESHOLD > VALIDITY_ALPHA_THRESHOLD


def test_evaluation_binary_validity_includes_rgba8_half_step():
    alpha = np.array([0, 127, 128, 255], dtype=np.float32) / 255
    target = np.zeros((1, 4, 4), dtype=np.float32)
    target[0, :, 3] = alpha
    entry = SimpleNamespace(remap=SimpleNamespace(valid_mask=True))
    np.testing.assert_array_equal(view_validity(entry, target), [[False, False, True, True]])
