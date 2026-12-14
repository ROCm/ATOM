# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1's router GEMV: which decode widths take it on each arch, and on gfx942
the one-token Triton GEMV's logits."""

import pytest
import torch
from conftest import require_gpu_stack

require_gpu_stack("flydsl")

from atom.model_ops.deepseek_v41 import router


@pytest.mark.parametrize(
    "gfx, tokens, takes",
    [
        ("gfx942", 1, True),
        ("gfx942", 2, False),
        ("gfx950", 1, True),
        ("gfx950", router.MAX_TOKENS, True),
        ("gfx950", router.MAX_TOKENS + 1, False),
        ("gfx1250", 1, False),
    ],
)
def test_the_widths_each_arch_routes_with_the_gemv(monkeypatch, gfx, tokens, takes):
    monkeypatch.setattr(router, "get_gfx", lambda: gfx)
    x = torch.empty(tokens, router.HIDDEN, dtype=torch.bfloat16)
    weight = torch.empty(router.EXPERTS, router.HIDDEN, dtype=torch.bfloat16)
    assert router.router_supported(x, weight) is takes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ROCm GPU required")
def test_the_gfx942_gemv_rounds_the_fp32_logits_once():
    """Within one bf16 rounding of an fp32 product, the same on every call and
    in a captured graph."""
    if router.get_gfx() != "gfx942":
        pytest.skip("the gfx942 router GEMV")
    torch.manual_seed(0)
    x = torch.randn(1, router.HIDDEN, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(router.EXPERTS, router.HIDDEN, device="cuda") * 0.02).to(
        torch.bfloat16
    )
    assert router.router_supported(x, weight)
    got = router.router_logits(x, weight)
    exact = x.float() @ weight.float().T
    assert got.shape == (1, router.EXPERTS) and got.dtype == torch.bfloat16
    # summed in another order than `exact`, so a rounding tie may land one ulp off
    assert (got != exact.to(torch.bfloat16)).float().mean().item() <= 0.01
    torch.testing.assert_close(got.float(), exact, rtol=2**-7, atol=1e-5)
    assert torch.equal(router.router_logits(x, weight), got)

    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.stream(stream):
        router.router_logits(x, weight)  # compile outside the capture
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        captured = router.router_logits(x, weight)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, got)
    with pytest.raises(AssertionError):
        router.router_logits(x.expand(2, -1).contiguous(), weight)
