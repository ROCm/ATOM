# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Production ATOM scorer dispatch, real GPU kernels and an independent oracle."""

import pytest
import torch

from atom.model_ops.qwen4_exp.ops.qsa import qsa_paged_mqa_logits


@pytest.mark.arch("gfx942", "gfx950")
@pytest.mark.parametrize(
    "heads,head_dim,compress_ratio,page_size,strided_table,expected_flydsl",
    [
        (4, 128, 4, 16, False, True),
        (8, 128, 4, 16, False, False),
        (4, 64, 4, 16, False, False),
        (4, 128, 2, 16, False, False),
        (4, 128, 4, 32, False, False),
        (4, 128, 4, 16, True, False),
    ],
    ids=["supported", "heads-8", "dim-64", "ratio-2", "page-32", "strided-table"],
)
def test_production_scorer_dispatch_matches_native_and_cpu_oracle(
    heads,
    head_dim,
    compress_ratio,
    page_size,
    strided_table,
    expected_flydsl,
    record_property,
):
    num_tokens, num_pages, num_columns = 257, 16, 53
    generator = torch.Generator(device="cuda").manual_seed(4278)
    query = (
        torch.randn(num_tokens, heads, head_dim, device="cuda", generator=generator)
        * 0.1
    ).bfloat16()
    cache = (
        torch.randn(
            num_pages, page_size, 1, head_dim, device="cuda", generator=generator
        )
        * 0.1
    ).bfloat16()
    table = torch.tensor([[9, 1, 7, 2, 5, 0, 3, 8]], device="cuda", dtype=torch.int32)
    if strided_table:
        storage = torch.full((1, 16), -1, device="cuda", dtype=torch.int32)
        storage[:, ::2] = table
        table = storage[:, ::2]
    positions = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    requests = torch.zeros(num_tokens, device="cuda", dtype=torch.int32)
    contexts = torch.tensor([num_tokens], device="cuda", dtype=torch.int32)
    starts = torch.full((num_tokens,), -17, device="cuda", dtype=torch.int32)

    def score(allow_flydsl):
        return qsa_paged_mqa_logits(
            query,
            cache,
            table,
            requests,
            positions,
            contexts,
            compress_ratio=compress_ratio,
            score_divisor=7.0,
            max_columns=num_columns,
            row_starts=starts,
            allow_flydsl=allow_flydsl,
        )

    native, native_visible = score(False)
    score(True)  # Compile before recording the actual execution path.
    torch.cuda.synchronize()
    starts.fill_(-17)
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        actual, visible = score(True)
        torch.cuda.synchronize()
    kernels = sorted(
        {
            event.name
            for event in profile.events()
            if event.device_type == torch.autograd.DeviceType.CUDA
        }
    )
    record_property("executed_scorer_kernels", str(kernels))
    assert (
        any("qsa_logits_layout_kernel" in name for name in kernels) is expected_flydsl
    ), kernels
    if not expected_flydsl:
        assert any("qsa_paged_mqa_logits" in name for name in kernels), kernels

    assert actual.shape == (num_tokens, num_columns)
    assert actual.dtype == torch.float32
    assert visible.shape == (num_tokens,) and visible.dtype == torch.int32
    torch.testing.assert_close(visible, native_visible, rtol=0, atol=0)
    expected_visible = torch.minimum(
        (positions + 1) // compress_ratio, contexts[0] // compress_ratio
    )
    torch.testing.assert_close(visible, expected_visible, rtol=0, atol=0)
    torch.testing.assert_close(starts, torch.zeros_like(starts), rtol=0, atol=0)

    # Gather the actual physical pages on CPU; no backend scorer supplies this oracle.
    columns = torch.arange(num_columns)
    keys = cache.cpu()[
        table.cpu()[0, columns // page_size].long(), columns % page_size, 0
    ].float()
    expected = (
        torch.einsum("rhd,kd->rhk", query.cpu().float(), keys).relu().sum(1) / 7.0
    )
    mask = columns[None, :] < expected_visible.cpu()[:, None]
    torch.testing.assert_close(
        actual.cpu()[mask], native.cpu()[mask], rtol=2e-5, atol=1e-5
    )
    torch.testing.assert_close(actual.cpu()[mask], expected[mask], rtol=2e-5, atol=1e-5)
