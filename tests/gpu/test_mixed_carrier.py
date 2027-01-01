# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The DSpark context writer on the GPU, fed the padded mixed carrier. The
carrier's row checks are in tests/test_mixed_carrier.py."""

from types import SimpleNamespace

import pytest
import torch

from atom.utils.forward_context import AttnState


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
@pytest.mark.parametrize(
    "prefill_lengths,decode_lengths,running_bs",
    [([5, 4], [8, 8], 8), ([5] * 24, [8], 32), ([5, 4], [1, 3], 4)],
)
def test_dspark_context_writer_consumes_padded_mixed_carrier(
    monkeypatch, fp8, prefill_lengths, decode_lengths, running_bs
):
    from aiter import dtypes

    from atom.model_ops.attentions.deepseek_v4_attn import _mixed_carrier
    from atom.model_ops.attentions.pool_layout.v4_pool_geometry import (
        DENSE_RATIO,
        UnifiedPoolGeometry,
    )
    from atom.model_ops.v4_kernels.state_writes import swa_write_reference
    from atom.models.deepseek_v4_dspark import DSparkLayer
    from atom.utils import forward_context

    lengths = prefill_lengths + decode_lengths
    n_p, n_d = len(prefill_lengths), len(decode_lengths)
    slots = list(range(len(lengths), 0, -1))

    def meta(counts, request_slots, state):
        cu = torch.tensor([0, *counts], device="cuda", dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        batch_ids = torch.zeros(sum(counts), device="cuda", dtype=torch.int32)
        return SimpleNamespace(
            cu_seqlens_q=cu,
            state_slot_out=torch.tensor(
                request_slots, device="cuda", dtype=torch.int32
            ),
            max_seqlen_q=max(counts),
            max_seqlen_k=128,
            has_cached=True,
            total_kv=0,
            state=state,
            # What a serving decode carries: `batch_id_per_q_token` then masks
            # the carrier's prefill rows, which the context write must not.
            swa_dest_rows={},
            batch_id_per_q_token=batch_ids,
            swa_batch_ids=batch_ids,
        )

    carrier = _mixed_carrier(
        meta(prefill_lengths, slots[:n_p], AttnState.PREFILL_PREFIX),
        meta(decode_lengths, slots[n_p:], AttnState.DECODE),
        n_p,
        n_d,
        sum(prefill_lengths),
        sum(decode_lengths),
        running_bs,
    )
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(running_bs=running_bs), attn_metadata=carrier
        ),
    )
    geometry = UnifiedPoolGeometry(
        [DENSE_RATIO],
        num_blocks=2,
        num_slots=len(lengths) + 1,
        ring_slots=11,
        block_size=256,
    )
    window = geometry.window_params(DENSE_RATIO)
    positions = torch.cat(
        [torch.arange(20 * i, 20 * i + count) for i, count in enumerate(lengths)]
    ).to(device="cuda", dtype=torch.int64)
    dims = [512, 64] if fp8 else [576]
    types = [dtypes.fp8, torch.bfloat16] if fp8 else [torch.bfloat16]
    rows = tuple(
        (torch.arange(sum(lengths) * dim, device="cuda").reshape(-1, dim) % 17).to(
            dtype
        )
        for dim, dtype in zip(dims, types)
    )
    planes = [
        torch.full((geometry.plane_rows, dim), -1, device="cuda", dtype=dtype)
        for dim, dtype in zip(dims, types)
    ]
    expected = [plane.clone() for plane in planes]
    real_cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    real_slots = torch.tensor(slots, device="cuda", dtype=torch.int32)
    for row, reference in zip(rows, expected):
        swa_write_reference(
            row,
            positions,
            real_cu,
            real_slots,
            reference,
            window,
            11,
            batch_id_per_q_token=torch.zeros_like(positions),
        )
    layer = SimpleNamespace(
        attn=SimpleNamespace(
            swa_plane=planes[0],
            swa_plane_rope=planes[1] if fp8 else None,
            swa_window=window,
            layer_name="draft",
        ),
        write_per_batch=11,
    )
    DSparkLayer.write_context_kv_rows(layer, rows, positions)
    torch.cuda.synchronize()
    for actual, reference in zip(planes, expected):
        # Check the whole plane, including slot 0 shared by all padded rows.
        torch.testing.assert_close(actual.float(), reference.float(), rtol=0, atol=0)
