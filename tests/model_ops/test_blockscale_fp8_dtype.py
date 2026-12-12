# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP8 of the blockscale quantization (``FP8_DTYPE``, ``FP8_MAX``,
``FP8_TL_DTYPE``): aiter's for the GPU it found; in a process with no GPU,
where aiter gives ``uint8``, the one of the arch ``GPU_ARCHS`` declares, so the
module imports there."""

import pytest
import torch

pytest.importorskip("aiter", reason="the module reads aiter's fp8 dtype")
tl = pytest.importorskip("triton.language")

from atom.model_ops.blockscale_kernels import quantization as q

FN, FNUZ = torch.float8_e4m3fn, torch.float8_e4m3fnuz


@pytest.mark.parametrize(
    "declared, want",
    [
        (None, FN),
        ("", FN),
        ("gfx942", FNUZ),
        ("gfx950", FN),
        ("gfx942;gfx950", FN),  # the last entry, as aiter's get_gfx reads it
        ("gfx950;gfx942", FNUZ),
        ("gfx90a", FN),  # no FP8 in aiter's table
    ],
)
def test_with_no_gpu_the_declared_arch_names_the_fp8(monkeypatch, declared, want):
    monkeypatch.setattr(q.dtypes, "fp8", torch.uint8)
    if declared is None:
        monkeypatch.delenv("GPU_ARCHS", raising=False)
    else:
        monkeypatch.setenv("GPU_ARCHS", declared)
    assert q._fp8_dtype() is want


@pytest.mark.parametrize("found, declared", [(FNUZ, "gfx950"), (FN, "gfx942")])
def test_the_gpu_aiter_found_wins_over_the_declaration(monkeypatch, found, declared):
    monkeypatch.setattr(q.dtypes, "fp8", found)
    monkeypatch.setenv("GPU_ARCHS", declared)
    assert q._fp8_dtype() is found


def test_the_three_forms_agree():
    assert q.FP8_DTYPE.is_floating_point
    assert q.FP8_MAX.value == torch.finfo(q.FP8_DTYPE).max
    fnuz = q.FP8_DTYPE is FNUZ
    assert q.FP8_TL_DTYPE.value == (tl.float8e4b8 if fnuz else tl.float8e4nv)
