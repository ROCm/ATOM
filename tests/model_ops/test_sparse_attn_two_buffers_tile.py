# SPDX-License-Identifier: MIT
"""`sparse_attn_two_buffers`'s head-tile choice, host arithmetic a CPU runner
checks: the module is loaded with an import-only Triton stand-in where Triton
is not installed, and the stand-in leaves `sys.modules` as it found it."""

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from aiter_stub import importable

_MODULE = "atom.model_ops.sparse_attn_two_buffers"


def _two_buffers():
    if importable("triton"):
        return importlib.import_module(_MODULE)
    fake_triton = ModuleType("triton")
    fake_language = ModuleType("triton.language")
    fake_triton.__path__ = []
    fake_triton.language = fake_language
    fake_triton.jit = lambda function: function
    fake_language.constexpr = object
    name = "_sparse_attn_two_buffers_cpu_contract"
    source = Path(__file__).parents[2] / "atom/model_ops/sparse_attn_two_buffers.py"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    saved = {k: sys.modules.get(k) for k in ("triton", "triton.language")}
    sys.modules["triton"] = fake_triton
    sys.modules["triton.language"] = fake_language
    try:
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return module


def test_the_head_tile_fits_in_lds():
    two_buffers = _two_buffers()
    narrow, wide = two_buffers._NARROW, two_buffers._WIDE
    # D 512 BF16: the 64-head block and a 16-key tile take 80 KiB.
    assert two_buffers._head_tile(95, 512, 16, 2, 160 * 1024) == narrow
    assert two_buffers._head_tile(100, 512, 16, 2, 160 * 1024) == wide
    assert two_buffers._head_tile(320, 512, 16, 2, 64 * 1024) == narrow
    assert two_buffers._head_tile(320, 128, 32, 2, 64 * 1024) == wide
