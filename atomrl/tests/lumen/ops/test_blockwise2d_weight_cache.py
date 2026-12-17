# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The blockwise2d weight cache: reused within an optimizer step, bit-identical to a fresh quantization,
and recomputed after an optimizer step or when the weight's storage moves (parameter offload).
"""

import weakref

import pytest
import torch

pytest.importorskip("aiter")

from atomrl.lumen.ops.quantize import linear as lin

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="FP8 quantization needs a GPU"
)


@pytest.fixture(autouse=True)
def _cache_on():
    lin.set_blockwise2d_weight_pow2_scale(True)
    lin.set_blockwise2d_weight_cache(True)
    yield
    lin.set_blockwise2d_weight_cache(False)
    lin.set_blockwise2d_weight_pow2_scale(False)


def _fresh(w):
    return lin.quantize_input(
        w.contiguous(), "blockwise2d", torch.float8_e4m3fn, 128, is_weight=True
    )


def test_reused_within_a_step_and_identical_to_fresh():
    w = torch.nn.Parameter(torch.randn(256, 384, device="cuda", dtype=torch.bfloat16))
    first = lin._cached_blockwise2d_weight(w, torch.float8_e4m3fn, 128)
    again = lin._cached_blockwise2d_weight(w, torch.float8_e4m3fn, 128)
    fresh = _fresh(w)
    assert again is first
    assert torch.equal(first.data.view(torch.uint8), fresh.data.view(torch.uint8))
    assert torch.equal(first.scale, fresh.scale)


def test_recomputed_after_an_optimizer_step():
    w = torch.nn.Parameter(torch.randn(256, 384, device="cuda", dtype=torch.bfloat16))
    opt = torch.optim.SGD([w], lr=1.0)
    before = weakref.ref(lin._cached_blockwise2d_weight(w, torch.float8_e4m3fn, 128))
    assert before() is not None
    w.grad = torch.ones_like(w)
    opt.step()
    assert before() is None
    after = lin._cached_blockwise2d_weight(w, torch.float8_e4m3fn, 128)
    assert torch.equal(after.data.view(torch.uint8), _fresh(w).data.view(torch.uint8))


def test_recomputed_when_the_storage_moves():
    w = torch.nn.Parameter(torch.randn(256, 384, device="cuda", dtype=torch.bfloat16))
    before = lin._cached_blockwise2d_weight(w, torch.float8_e4m3fn, 128)
    w.data = (
        w.data * 2
    ).clone()  # what an offload / reload round trip does to the storage
    after = lin._cached_blockwise2d_weight(w, torch.float8_e4m3fn, 128)
    assert after is not before
    assert torch.equal(after.scale, _fresh(w).scale)
