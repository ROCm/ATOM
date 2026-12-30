# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Real portable QSA launches, MI308X routing and FP32 attention oracle."""

import pytest
import torch

from atom.model_ops.qwen4_exp.ops import qsa


def _make_inputs(num_tokens, *, fp8=False, decode=True):
    torch.manual_seed(num_tokens)
    num_heads, kv_heads, head_dim = 16, 2, 256
    topk = 2051
    page_size = 64
    num_reqs = (num_tokens + 3) // 4
    num_pages = num_reqs * ((topk + page_size - 1) // page_size)
    q = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    k = torch.randn(
        num_pages, page_size, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    v = torch.randn_like(k) * 0.2
    indices = (
        torch.arange(topk, dtype=torch.int32, device="cuda")
        .expand(num_tokens, -1)
        .contiguous()
    )
    indices[0] = -1
    indices[1, 65:] = -1
    indices[2, 1025:] = -1
    requests = torch.arange(num_tokens, dtype=torch.int32, device="cuda") // 4
    requests[-1] = -1
    inputs = {
        "q": q * 0.2,
        "k_cache": k * 0.2,
        "v_cache": v,
        "logical_indices": indices,
        "block_table": torch.randperm(num_pages, device="cuda")
        .to(torch.int32)
        .view(num_reqs, -1),
        "token_to_request": requests,
        "num_decode_requests": num_reqs if decode else None,
    }
    if fp8:
        for name in ("k", "v"):
            cache = inputs[f"{name}_cache"]
            scale = torch.rand(cache.shape[:3], device="cuda") * 0.005 + 0.005
            inputs[f"{name}_cache"] = (cache.float() / scale[..., None]).to(
                qsa.FP8_DTYPE
            )
            inputs[f"{name}_scale"] = scale
    return inputs


def _assert_attention_oracle(inputs, output):
    """Independent FP32 softmax over physical pages, not another QSA launch."""
    q = inputs["q"]
    rows = sorted({0, 1, 2, 3, q.shape[0] // 2, q.shape[0] - 2, q.shape[0] - 1})
    groups = torch.arange(q.shape[1], device=q.device) // (
        q.shape[1] // inputs["k_cache"].shape[2]
    )
    for row in rows:
        request = int(inputs["token_to_request"][row])
        indices = inputs["logical_indices"][row]
        indices = indices[indices >= 0].long()
        if request < 0 or indices.numel() == 0:
            expected = torch.zeros_like(q[row], dtype=torch.float32)
        else:
            page_size = inputs["k_cache"].shape[1]
            pages = inputs["block_table"][request, indices // page_size].long()
            offsets = indices % page_size
            caches = []
            for name in ("k", "v"):
                cache = inputs[f"{name}_cache"]
                if f"{name}_scale" in inputs:
                    # Gather storage bytes: PyTorch need not implement FP8 indexing.
                    cache = (
                        cache.view(torch.uint8)[pages, offsets]
                        .view(cache.dtype)
                        .float()
                    )
                    cache *= inputs[f"{name}_scale"][pages, offsets, :, None]
                else:
                    cache = cache[pages, offsets].float()
                caches.append(cache[:, groups].transpose(0, 1))
            keys, values = caches
            scores = (q[row].float()[:, None, :] * keys).sum(-1) * q.shape[2] ** -0.5
            expected = (scores.softmax(-1)[..., None] * values).sum(1)
        torch.testing.assert_close(output[row].float(), expected, atol=1e-3, rtol=1e-2)


def _device_identity(monkeypatch, *, gfx="gfx942", cu=80):
    """Vary device metadata only; every attention and reduction kernel is real."""
    monkeypatch.setattr(qsa, "is_mi308x", lambda: gfx == "gfx942" and cu == 80)
    monkeypatch.setattr(qsa, "get_cu_num", lambda: cu)
    monkeypatch.setattr(qsa, "get_gfx_runtime", lambda: gfx)
    # These tests cover the native portable entry, not the gfx1250 specialization.
    monkeypatch.setattr(qsa, "qsa_gfx1250_supports", lambda *args: False)


def _observe_launch(monkeypatch, expected_splits, expected_modifier, inputs):
    real_kernel = qsa._sparse_paged_gqa
    launches = []

    class ObservedKernel:
        def __getitem__(self, grid):
            launcher = real_kernel[grid]

            def call(*args, **kwargs):
                assert kwargs["KV_CACHE_MODIFIER"] == expected_modifier
                assert kwargs["KV_SPLITS"] == expected_splits
                assert grid == (inputs["q"].shape[0], 2, expected_splits)
                target = args[8]
                if expected_splits == 1:
                    assert target.shape == inputs["q"].shape
                    assert target.dtype == inputs["q"].dtype
                else:
                    assert target.shape == (
                        *inputs["q"].shape[:2],
                        expected_splits,
                        256,
                    )
                    assert target.dtype == torch.float32
                launches.append((grid, kwargs["KV_CACHE_MODIFIER"]))
                return launcher(*args, **kwargs)

            return call

    monkeypatch.setattr(qsa, "_sparse_paged_gqa", ObservedKernel())
    return launches, real_kernel


@pytest.mark.parametrize(
    "num_tokens, expected_splits, generic_splits, expected_modifier",
    [
        (17, 8, 8, ".cg"),
        (32, 4, 4, ".cg"),
        (33, 8, 4, ""),
        (128, 8, 1, ""),
        (256, 8, 1, ""),
        (257, 4, 1, ""),
        (512, 4, 1, ""),
    ],
)
def test_qsa_sparse_paged_gqa_split_k_and_l1_parity(
    monkeypatch, num_tokens, expected_splits, generic_splits, expected_modifier
):
    inputs = _make_inputs(num_tokens)
    _device_identity(monkeypatch)
    launches, real_kernel = _observe_launch(
        monkeypatch, expected_splits, expected_modifier, inputs
    )
    automatic = qsa.qsa_sparse_paged_gqa(**inputs)
    assert len(launches) == 1
    _assert_attention_oracle(inputs, automatic)
    monkeypatch.setattr(qsa, "_sparse_paged_gqa", real_kernel)
    monkeypatch.setattr(qsa, "is_mi308x", lambda: False)
    for splits in sorted({1, generic_splits, expected_splits}):
        baseline = qsa.qsa_sparse_paged_gqa(**inputs, kv_splits=splits)
        torch.testing.assert_close(automatic, baseline, atol=1e-3, rtol=1e-2)


@pytest.mark.parametrize(
    "decode, fp8, gfx, cu, expected_splits",
    [
        (False, False, "gfx942", 80, 1),
        (True, True, "gfx942", 80, 1),
        (False, True, "gfx942", 80, 1),
        (True, False, "gfx942", 304, 4),
        (True, False, "gfx950", 80, 1),
        (True, False, "gfx1250", 80, 1),
    ],
    ids=[
        "prefill",
        "fp8-decode",
        "fp8-prefill",
        "mi300x",
        "gfx950",
        "gfx1250-native",
    ],
)
def test_public_entry_exclusions(monkeypatch, decode, fp8, gfx, cu, expected_splits):
    inputs = _make_inputs(128, fp8=fp8, decode=decode)
    _device_identity(monkeypatch, gfx=gfx, cu=cu)
    launches, real_kernel = _observe_launch(monkeypatch, expected_splits, ".cg", inputs)
    output = qsa.qsa_sparse_paged_gqa(**inputs)
    assert len(launches) == 1
    _assert_attention_oracle(inputs, output)
    monkeypatch.setattr(qsa, "_sparse_paged_gqa", real_kernel)
    baseline = qsa.qsa_sparse_paged_gqa(**inputs, kv_splits=1)
    torch.testing.assert_close(output, baseline, atol=1e-3, rtol=1e-2)
