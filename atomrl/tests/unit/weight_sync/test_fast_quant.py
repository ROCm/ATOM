# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Batched per-block FP8 quantization matches vLLM's per-expert ``per_block_cast_to_fp8``."""

import contextlib

import pytest
import torch
from atomrl.weight_sync.adapters.rollouts.vllm import fast_quant

FP8 = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8).max)


def _align(x, y):
    return (x + y - 1) // y * y


def vllm_reference(x, block=(128, 128)):
    """``vllm.utils.deep_gemm.per_block_cast_to_fp8`` (v0.34.0), unchanged."""
    m, n = x.shape
    bm, bn = block
    xp = torch.zeros((_align(m, bm), _align(n, bn)), dtype=x.dtype)
    xp[:m, :n] = x
    xv = xp.view(-1, bm, xp.size(1) // bn, bn)
    amax = xv.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    sf = amax / FP8_MAX
    xs = (xv * (1.0 / sf)).to(FP8)
    return xs.view_as(xp)[:m, :n].contiguous(), sf.view(xv.size(0), xv.size(2))


def vllm_reference_kw(x, block_size, use_ue8m0):
    assert not use_ue8m0
    return vllm_reference(x, tuple(block_size))


def _run(w, **kw):
    e, m, n = w.shape
    q = torch.empty(w.shape, dtype=FP8)
    s = torch.empty(e, m // 128, n // 128, dtype=torch.float32)
    ok = fast_quant.batched_per_block_cast(vllm_reference_kw, w, [128, 128], q, s)
    return ok, q, s


@pytest.mark.parametrize("shape", [(3, 256, 384), (5, 128, 128), (2, 512, 256)])
def test_matches_per_expert_reference(shape):
    torch.manual_seed(0)
    w = (torch.randn(shape) * 3).to(torch.bfloat16)
    ok, q, s = _run(w)
    assert ok
    for i in range(shape[0]):
        rq, rs = vllm_reference(w[i])
        assert torch.equal(q[i].view(torch.uint8), rq.view(torch.uint8))
        assert torch.equal(s[i], rs)


def test_chunking_does_not_change_the_result(monkeypatch):
    torch.manual_seed(1)
    w = torch.randn(7, 256, 128).to(torch.bfloat16)
    _, q0, s0 = _run(w)
    monkeypatch.setattr(
        fast_quant, "_CHUNK_ELEMS", 256 * 128 * 2 + 5
    )  # 2 experts a time
    _, q1, s1 = _run(w)
    assert torch.equal(q0.view(torch.uint8), q1.view(torch.uint8))
    assert torch.equal(s0, s1)


def test_zero_blocks_use_the_amax_floor():
    w = torch.zeros(2, 128, 256, dtype=torch.bfloat16)
    w[1, :, 128:] = 1.0
    _, q, s = _run(w)
    for i in range(2):
        rq, rs = vllm_reference(w[i])
        assert torch.equal(q[i].view(torch.uint8), rq.view(torch.uint8))
        assert torch.equal(s[i], rs)


def test_off_block_shapes_are_left_to_vllm():
    w = torch.randn(2, 192, 128).to(torch.bfloat16)
    q = torch.empty(w.shape, dtype=FP8)
    s = torch.empty(2, 2, 1)
    assert not fast_quant.batched_per_block_cast(vllm_reference_kw, w, [128, 128], q, s)


def test_install_without_vllm_is_a_no_op():
    with contextlib.suppress(Exception):
        import vllm.model_executor.layers.quantization.online.fp8  # noqa: F401

        pytest.skip("vLLM importable: covered on the cluster")
    h = fast_quant.install()
    assert h.cls is None
    h.undo()
