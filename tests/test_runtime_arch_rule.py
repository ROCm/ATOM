# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""No module in ``atom/`` names aiter's build target, ``chip_info.get_gfx``,
in its code (comments and strings aside).

aiter's ``get_gfx`` answers the build target, ``GPU_ARCHS`` (the last entry
of a list; ``native`` a probe); ``get_gfx_runtime`` answers the GPU the
process runs on. Every arch decision ATOM makes -- a kernel, a layout, a
gate -- is for the GPU it runs on, so it asks ``get_gfx_runtime``. However a
read imports or reaches it, it names ``get_gfx``.

``atom/plugin/`` (code run inside vLLM / SGLang) is not scanned."""

import io
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "atom"
PLUGIN = PACKAGE / "plugin"
BUILD_TARGET = "get_gfx"


def build_target_names(source: str) -> list[int]:
    """The lines of ``source`` whose code names ``get_gfx``."""
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [
        token.start[0]
        for token in tokens
        if token.type == tokenize.NAME and token.string == BUILD_TARGET
    ]


def test_no_build_target_read_in_atom():
    paths = [p for p in sorted(PACKAGE.rglob("*.py")) if PLUGIN not in p.parents]
    bad = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in paths
        for line in build_target_names(path.read_text(encoding="utf-8"))
    ]
    assert not bad, (
        "aiter's chip_info.get_gfx is the build target (GPU_ARCHS); an arch "
        "decision for the GPU this process runs on asks get_gfx_runtime:\n"
        + "\n".join(bad)
    )


@pytest.mark.parametrize(
    "source, lines",
    [
        ("from aiter.jit.utils.chip_info import get_gfx as gfx", [1]),
        ("from aiter.jit.utils import chip_info as ci\nci.get_gfx()", [2]),
        ("from aiter.jit.utils.chip_info import get_gfx_runtime", []),
        ("# get_gfx() is the build target\nname = 'get_gfx'", []),
    ],
)
def test_only_code_names_count(source, lines):
    assert build_target_names(source) == lines
