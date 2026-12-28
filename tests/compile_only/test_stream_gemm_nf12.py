# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_STREAM_GEMM_NF12 with the kernel stack and no GPU: every kernel of nf12.csv
builds without spilling a register, and AITER's GEMM in a compiled graph reaches a weight
of which only the 12 bits are left."""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from aiter import tuned_gemm
from aiter.tuned_gemm import tgemm
from torch import nn

from atom.model_ops import stream_gemm
from atom.model_ops.stream_gemm import nf12_weights

BF16 = torch.bfloat16


def _registers(key) -> dict[str, int]:
    """The resources of one kernel, from the metadata of its assembly."""
    rows, n, k = key
    config = nf12_weights.table()[key]
    defines = {"MR": rows, "NN": n, "KK": k, **config._asdict()}
    command = ["hipcc", "--offload-arch=gfx950", "-O3", "-std=c++17", "-w", "-S"]
    command += [f"-D{name}={value}" for name, value in defines.items()]
    command += ["--cuda-device-only", str(nf12_weights._SRC), "-o", "-"]
    text = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return {
        name: int(v)
        for name, v in re.findall(r"^[\s-]+\.(\w+): +(\d+)$", text, re.MULTILINE)
    }


def test_every_kernel_of_the_table_builds():
    with ThreadPoolExecutor(8) as pool:
        made = dict(
            zip(nf12_weights.table(), pool.map(_registers, nf12_weights.table()))
        )
    for key, used in made.items():
        assert used["vgpr_spill_count"] == used["sgpr_spill_count"] == 0, key
        assert used["private_segment_fixed_size"] == 0, key
        assert used["group_segment_fixed_size"] <= 160 * 1024, key
        assert used["vgpr_count"] <= 512 and used["agpr_count"] <= 256, key


@pytest.fixture
def held(monkeypatch):
    """`[64, 256]` has kernels; the hook is in front of AITER's GEMM."""
    config = nf12_weights.Config(S=1, WGS=8, LW=1, DB=3, DA=3, SOFT=0, START=0)
    monkeypatch.setattr(nf12_weights, "table", lambda: {(64, 64, 256): config})
    nf12_weights.lookup.cache_clear()
    monkeypatch.setattr(stream_gemm, "_gfx950_256", lambda: True)
    monkeypatch.setattr(stream_gemm, "build", lambda keys: None)
    native = tuned_gemm._gemm_a16w16
    assert stream_gemm.install(torch.device("cpu"))
    yield nf12_weights
    tuned_gemm._gemm_a16w16 = native
    stream_gemm.twelve_bits.clear()
    nf12_weights.lookup.cache_clear()


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        weight = (torch.randn(64, 256) * 0.02).to(BF16)
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x):
        return tgemm.mm(x + 1, self.weight, None, otype=BF16) * 2


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_a_compiled_gemm_on_a_weight_in_12_bits(held, backend, release):
    """On a CPU no kernel serves the call, so without the BF16 memory it must decode the
    weight: the graph handed over the storage that is known, size and strides intact."""
    layer, x = _Layer(), torch.randn(5, 256).to(BF16)
    want = layer(x)
    held.hold("w", layer.weight, release)
    assert held.is_released(layer.weight) == release
    compiled = torch.compile(layer, backend=backend, fullgraph=True)
    for _ in range(2):
        assert torch.equal(compiled(x), want)
