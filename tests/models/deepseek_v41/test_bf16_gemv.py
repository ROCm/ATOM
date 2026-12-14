# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""gfx942's one-row BF16 GEMV: which calls take it, and its products."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

with atom_without_aiter() as _load:
    gemv = _load("atom.model_ops.bf16_gemv")

SHAPES = list(gemv._CONFIGS)


def _meta(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, dtype=dtype, device="meta")


@pytest.mark.parametrize("n, k, otype", SHAPES)
def test_one_bf16_row_of_each_listed_shape_takes_the_gemv(monkeypatch, n, k, otype):
    monkeypatch.setattr(gemv, "_on_gfx942", lambda: True)
    weight = _meta(n, k)
    expected = (otype, *gemv._CONFIGS[(n, k, otype)])
    for x in (_meta(1, k), _meta(1, 1, k)):
        assert gemv.bf16_gemv_config(x, weight, None, otype) == expected
    out = _meta(1, n, dtype=otype)
    assert gemv.bf16_gemv_config(_meta(1, k), weight, None, otype, out) == expected
    if otype == torch.bfloat16:
        assert gemv.bf16_gemv_config(_meta(1, k), weight) == expected


@pytest.mark.parametrize(
    "change",
    [
        "another arch",
        "a bias",
        "two rows",
        "an fp16 row",
        "an fp32 weight",
        "a transposed weight",
        "an unlisted shape",
        "an unlisted output dtype",
        "an out of another dtype",
    ],
)
def test_every_other_call_keeps_tgemm(monkeypatch, change):
    monkeypatch.setattr(gemv, "_on_gfx942", lambda: change != "another arch")
    n, k = 32, 5120
    x, weight, bias, otype, out = _meta(1, k), _meta(n, k), None, None, None
    if change == "a bias":
        bias = _meta(n)
    elif change == "two rows":
        x = _meta(2, k)
    elif change == "an fp16 row":
        x = _meta(1, k, dtype=torch.float16)
    elif change == "an fp32 weight":
        weight = _meta(n, k, dtype=torch.float32)
    elif change == "a transposed weight":
        weight = _meta(k, n).t()
    elif change == "an unlisted shape":
        weight = _meta(384, k)
    elif change == "an unlisted output dtype":
        otype = torch.float32
    elif change == "an out of another dtype":
        out = _meta(1, n, dtype=torch.float32)
    assert gemv.bf16_gemv_config(x, weight, bias, otype, out) is None


def test_linear_and_lm_head_send_one_row_to_the_gemv(linear_modules, monkeypatch):
    """A BF16 `LinearBase` and the LM head's vocab shard take the GEMV for one
    row and `tgemm.mm` for two."""
    from torch import nn

    from atom.model_ops import embed_head

    linear, group = linear_modules
    group.world_size = 1
    monkeypatch.setattr(gemv, "_on_gfx942", lambda: True)
    calls = []

    def run_gemv(x, weight, config, out=None):
        calls.append(("gemv", tuple(x.shape), config[0], out))
        return "gemv"

    def mm(x, weight, bias=None, otype=None, out=None):
        calls.append(("tgemm", tuple(x.shape), otype, out))
        return "tgemm"

    for module in (linear, embed_head):
        monkeypatch.setattr(module, "bf16_gemv", run_gemv)
        monkeypatch.setattr(module, "tgemm", SimpleNamespace(mm=mm))

    wproj = linear.ReplicatedLinear(5120, 32, bias=False)
    wproj.weight.data = wproj.weight.data.to(torch.bfloat16)
    assert wproj.quant_type.value == linear.QuantType.No.value
    wproj.forward(torch.zeros(1, 5120, dtype=torch.bfloat16))
    wproj.forward(torch.zeros(2, 5120, dtype=torch.bfloat16))

    head = embed_head.ParallelLMHead.__new__(embed_head.ParallelLMHead)
    nn.Module.__init__(head)
    head.weight, head.bias = _meta(32320, 5120), None
    head.local_logits(_meta(1, 5120))
    head.local_logits(_meta(2, 5120))

    assert calls == [
        ("gemv", (1, 5120), torch.bfloat16, None),
        ("tgemm", (2, 5120), torch.bfloat16, None),
        ("gemv", (1, 5120), torch.bfloat16, None),
        ("tgemm", (2, 5120), None, None),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
@pytest.mark.parametrize("n, k, otype", SHAPES)
def test_the_gemv_rounds_each_fp32_sum_once(n, k, otype):
    """Within one output rounding of the exact product, the same on every
    call, into `out`, and in a captured graph."""
    if not gemv._on_gfx942():
        pytest.skip("gfx942's one-row GEMV")
    torch.manual_seed(n + k)
    x = torch.randn(1, k, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(n, k, device="cuda") / k**0.5).to(torch.bfloat16)
    config = gemv.bf16_gemv_config(x, weight, None, otype)
    assert config is not None
    got = gemv.bf16_gemv(x, weight, config)
    exact = x.double() @ weight.double().T
    assert got.shape == (1, n) and got.dtype == otype
    if otype == torch.bfloat16:
        # summed in another order than `exact`, so a rounding tie may land one ulp off
        assert (got != exact.to(otype)).float().mean().item() <= 0.01
        torch.testing.assert_close(got.double(), exact, rtol=2**-7, atol=1e-5)
    else:
        torch.testing.assert_close(got.double(), exact, rtol=1e-5, atol=1e-5)
    assert torch.equal(gemv.bf16_gemv(x, weight, config), got)
    out = torch.empty(1, 1, n, dtype=otype, device="cuda")
    assert gemv.bf16_gemv(x.view(1, 1, k), weight, config, out) is out
    assert torch.equal(out.view(1, n), got)

    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gemv.bf16_gemv(x, weight, config)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        captured = gemv.bf16_gemv(x, weight, config)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, got)
