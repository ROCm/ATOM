# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Direct AITER selector, target-ID and graph-lifetime tests on gfx942."""

import os

import pytest
import torch

from atom.plugin.sglang.patches.qwen4_exp_target_argmax_patch import greedy_target_ids

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="requires a ROCm GPU and the AITER runtime",
)


@pytest.fixture(autouse=True)
def supported_device():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx942":
        pytest.skip("Qwen4Exp target argmax is enabled on gfx942")


# c32 with the model recipe's four verify tokens reaches 128 logits rows.
@pytest.mark.parametrize("rows", [1, 3, 4, 8, 128])
def test_real_selector_preserves_target_ids(rows, monkeypatch):
    import aiter

    real_select = aiter.topk_select
    calls = []

    def select(logits, k, *, tie):
        calls.append((k, tie))
        return real_select(logits, k, tie=tie)

    monkeypatch.setattr(aiter, "topk_select", select)
    vocab = int(os.environ.get("QWEN_ARGMAX_TEST_VOCAB", "248320"))
    assert vocab > 16
    generator = torch.Generator(device="cuda").manual_seed(20261127 + rows)
    base = (
        torch.randn(rows, vocab, generator=generator, device="cuda")
        .to(torch.bfloat16)
        .float()
    )
    ties = base.clone()
    ties[:, 3] = 1000
    ties[:, -2] = 1000
    masked = torch.full_like(base, -float("inf"))
    masked[:, 7] = 1
    all_masked = torch.full_like(base, -float("inf"))
    zeros = torch.zeros_like(base)
    zeros[:, ::2] = -0.0
    nonfinite = base.clone()
    nonfinite[:, 0] = float("inf")
    nonfinite[:, 4] = float("nan")
    nonfinite[:, -1] = -float("nan")
    sanitized = torch.nan_to_num(nonfinite, nan=-1e30, posinf=1e30, neginf=-1e30)
    # Exercise the helper on synthetic post-transform logits; this does not test
    # their placement in a live SGLang verification call.
    biased = base.clone()
    biased[:, 9] += 1000
    for name, logits in [
        ("bf16_values_in_fp32", base),
        ("lowest_id_ties", ties),
        ("mask", masked),
        ("all_masked", all_masked),
        ("signed_zero", zeros),
        ("nan_and_inf_unsanitized", nonfinite),
        ("sanitized", sanitized),
        ("bias_or_watermark", biased),
        ("row_offset", base[1:]),
    ]:
        if logits.shape[0] == 0:
            continue
        before = logits.clone()
        calls.clear()
        got = greedy_target_ids(logits, _topk_select=aiter.topk_select)
        assert calls == [(1, "low")], name
        expected = torch.argmax(logits, dim=-1)
        assert got.dtype == torch.int64 and got.shape == (logits.shape[0],)
        assert torch.equal(got, expected), name
        assert torch.equal(logits.view(torch.int32), before.view(torch.int32)), name


def test_noncontiguous_outer_rows_keep_original_argmax(monkeypatch):
    import aiter

    vocab = int(os.environ.get("QWEN_ARGMAX_TEST_VOCAB", "248320"))
    logits = torch.randn(8, vocab, device="cuda")[::2]
    assert not logits.is_contiguous()

    def unexpected(*args, **kwargs):
        raise AssertionError("strided outer rows must keep torch.argmax")

    monkeypatch.setattr(aiter, "topk_select", unexpected)
    assert torch.equal(
        greedy_target_ids(logits, _topk_select=aiter.topk_select),
        torch.argmax(logits, dim=-1),
    )


def test_target_argmax_graph_replays_changed_logits():
    import aiter

    vocab = int(os.environ.get("QWEN_ARGMAX_TEST_VOCAB", "248320"))
    logits = torch.zeros(4, vocab, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        greedy_target_ids(logits, _topk_select=aiter.topk_select)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids = greedy_target_ids(logits, _topk_select=aiter.topk_select)
    output_ptr = ids.data_ptr()

    finite = torch.zeros_like(logits)
    finite[
        torch.arange(4, device="cuda"),
        torch.tensor([9, 17, vocab - 2, 1], device="cuda"),
    ] = 100
    masked = torch.full_like(logits, -float("inf"))
    masked[0, 3] = masked[0, -2] = 100
    masked[2] = 0
    masked[2, ::2] = -0.0
    masked[3, 7] = 1
    nonfinite = torch.zeros_like(logits)
    nonfinite[0, 0] = float("inf")
    nonfinite[0, 4] = float("nan")
    nonfinite[0, -1] = -float("nan")
    nonfinite[1, 2] = -float("nan")
    nonfinite[1, 13] = float("nan")
    nonfinite[2, 5] = nonfinite[2, 29] = float("inf")
    nonfinite[3, 31] = 100

    results = []
    for values in (finite, masked, nonfinite):
        logits.copy_(values)
        before = logits.view(torch.int32).clone()
        expected = torch.argmax(logits, dim=-1)
        graph.replay()
        torch.cuda.synchronize()
        assert ids.dtype == torch.int64 and ids.shape == (4,)
        assert ids.data_ptr() == output_ptr
        assert torch.equal(ids, expected)
        assert torch.equal(logits.view(torch.int32), before)
        results.append(tuple(ids.tolist()))
    assert len(set(results)) == 3
