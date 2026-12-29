# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi hook allocates every program's scratch uncached (hi ``Kernel.buffers(uncached=)``: a hand-off's
polls never hit a stale cache line): every program buffer goes through the one helper. The arena and the hi
runtime's ``MonoKernel.buffers``, which need FlyDSL and aiter, are in
tests/compile_only/test_deepseek_v41_mono_hi_scratch_uncached.py."""

import ast
import re
from pathlib import Path

MONO = Path(__file__).resolve().parents[1] / "atom/models/deepseek_v41/mono"


def test_every_program_buffer_goes_through_the_helper():
    """Every scratch allocation in the hook (``hi_runner``, ``hi_draft``) goes through ``_buffers`` (a new program's
    buffers would otherwise fall back to cached scratch): no ``.buffers(device=`` call outside it; the layer programs,
    the heads, the Engram kv launch, the draft's CTX write and its stages each allocate through it.
    """
    draft = (MONO / "hi_draft.py").read_text()
    src = (MONO / "hi_runner.py").read_text() + draft
    tree = ast.parse(draft)
    (fn,) = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_buffers"
    ]
    helper = ast.get_source_segment(draft, fn)
    assert not re.findall(r"\.buffers\(device=[^)]*\)", src.replace(helper, ""))
    assert (
        len(re.findall(r"= _buffers\(\s*self\.", src)) == 5
        and len(re.findall(r"_Arena\(", src)) == 2
    )
