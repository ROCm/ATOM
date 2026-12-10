# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Single-token TP4 FP8 query projection and BF16 sliding-window update on gfx942."""

import torch
import triton
import triton.language as tl
from aiter.jit.utils.torch_guard import torch_compile_guard

from atom.model_ops.deepseek_v41.rope_window import _quantized_row, _store_ring


@triton.jit
def _decode_query_window(
    q,
    weight,
    q_scale,
    weight_scale,
    cos,
    sin,
    positions,
    kv,
    pool,
    batches,
    cu,
    slots,
    output,
    ring_start,
    SLOT_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # M=1, N=8192 (16 heads), K=1280. One independent program writes the
    # 512-element window row, giving the following attention a single producer.
    tile = tl.program_id(0)
    position = tl.load(positions)
    if tile == 8192 // BLOCK_N:
        quantized, code, scale = _quantized_row(kv, position, cos, sin, 512, 64)
        _store_ring(
            quantized,
            code,
            scale,
            0,
            position,
            pool,
            None,
            batches,
            cu,
            slots,
            ring_start,
            512,
            128,
            SLOT_ROWS,
            128,
            128,
            False,
        )
    else:
        # AITER shuffle_weight(layout=(16,16)) stores [N/16,K/16,16n,16k].
        # Load each 16-channel slab in physical order before presenting it to MFMA.
        n16 = tile * (BLOCK_N // 16) + tl.arange(0, BLOCK_N // 16)
        slab = n16[:, None] * (16 * 1280) + tl.arange(0, 16 * BLOCK_K)[None, :]
        k = tl.arange(0, BLOCK_K)
        acc = tl.full((16, BLOCK_N), 0, tl.float32)
        for block in tl.static_range(1280 // BLOCK_K):
            x = tl.load(q + block * BLOCK_K + k)
            w = tl.load(weight + slab + block * (BLOCK_K * 16))
            w = tl.reshape(w, (BLOCK_N // 16, BLOCK_K // 16, 16, 16))
            w = tl.reshape(tl.permute(w, (0, 2, 1, 3)), (BLOCK_N, BLOCK_K))
            a = tl.broadcast_to(x[None, :], (16, BLOCK_K))
            acc = tl.dot(a, tl.trans(w), acc)

        n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        value = tl.sum(tl.where(tl.arange(0, 16)[:, None] == 0, acc, 0.0), 0)
        value = (value * tl.load(q_scale) * tl.load(weight_scale + n)).to(tl.bfloat16)
        # The existing projection rounds to BF16 before rotating the last 64
        # channels in each head. A 64-column tile contains the complete tail.
        tl.static_assert(BLOCK_N == 64)
        if tile % 8 == 7:
            pair = tl.arange(0, 32)
            c = tl.load(cos + position * 32 + pair).to(tl.float32)
            s = tl.load(sin + position * 32 + pair).to(tl.float32)
            even, odd = tl.split(tl.reshape(value.to(tl.float32), (32, 2)))
            value = tl.reshape(
                tl.join(even * c - odd * s, even * s + odd * c), (64,)
            ).to(tl.bfloat16)
        tl.store(output + n, value)


def _query_output(q, *args, **kwargs):
    return torch.empty((*q.shape[:-1], 16, 512), dtype=torch.bfloat16, device=q.device)


@torch_compile_guard(mutates_args=["pool"], gen_fake=_query_output)
def decode_query_window(
    q: torch.Tensor,
    weight: torch.Tensor,
    q_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    kv: torch.Tensor,
    pool: torch.Tensor,
    batches: torch.Tensor,
    cu: torch.Tensor,
    slots: torch.Tensor,
    ring_start: int,
    slot_rows: int,
) -> torch.Tensor:
    out = _query_output(q)
    _decode_query_window[(129,)](
        q,
        weight,
        q_scale,
        weight_scale,
        cos,
        sin,
        positions,
        kv,
        pool,
        batches,
        cu,
        slots,
        out,
        ring_start,
        slot_rows,
        BLOCK_N=64,
        BLOCK_K=64,
        num_warps=2,
        matrix_instr_nonkdim=16,
        waves_per_eu=4,
    )
    return out
