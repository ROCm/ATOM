# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""index_stream's FP4 top-k kernels as they are built, with the kernel stack and no GPU:
no vector register is spilled, and the conversions of 32 small floats, which write their
result in several passes, never have it on top of what they still read."""

import re
import subprocess

import pytest

from atom.model_ops import stream_gemm
from atom.model_ops.index_stream import decode_topk_fp4, prefill_topk_fp4

BUILDS = {
    "prefill": lambda: prefill_topk_fp4._build.__wrapped__(),
    "decode, 1 row a request": lambda: decode_topk_fp4._build.__wrapped__(1),
    "decode, 7 rows a request": lambda: decode_topk_fp4._build.__wrapped__(7),
}
KERNELS = {"prefill": prefill_topk_fp4._KERNELS}
# To E2M3 and back: 32 values under one scale.
CONVERSION = re.compile(
    r"^\tv_cvt_scalef32_(2xpk16_fp6_f32|pk32_f32_fp6) (.*)$", re.MULTILINE
)


def assembly(monkeypatch, build) -> str:
    """What hipcc makes of a source with the flags and constants of its module."""
    asked = []
    monkeypatch.setattr(stream_gemm, "_compile", lambda *call: asked.append(call))
    build()
    ((source, _, defines, flags),) = asked
    command = ["hipcc", "--offload-arch=gfx950", "-O3", "-std=c++17", "-w", *flags]
    command += [f"-D{name}={value}" for name, value in defines.items()]
    command += ["-S", "--cuda-device-only", str(source), "-o", "-"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def registers(operand: str) -> set[int]:
    first, last = re.fullmatch(r"v\[?(\d+)(?::(\d+)\])?", operand).groups()
    return set(range(int(first), int(last or first) + 1))


@pytest.mark.parametrize("name", BUILDS)
def test_conversions_keep_their_result_off_their_sources(monkeypatch, name):
    text = assembly(monkeypatch, BUILDS[name])
    found = CONVERSION.findall(text)
    assert {kind for kind, _ in found} == {"2xpk16_fp6_f32", "pk32_f32_fp6"}
    for kind, operands in found:
        result, *sources = map(registers, operands.split(", "))
        assert len(result) == (6 if kind.startswith("2xpk16") else 32)
        assert not result & set().union(*sources), operands
    spills = re.findall(r"^ +\.vgpr_spill_count: +(\d+)$", text, re.MULTILINE)
    kernels = KERNELS.get(name, decode_topk_fp4._KERNELS)
    assert spills == ["0"] * len(kernels)
