# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8 Mono's GDN state slots on the device: ``load_state`` / ``store_state``,
the loads and stores every state read, snapshot and ReplaySSM flush of the GDN core
goes through, against torch on an fp32 and a BF16 pool. A BF16 slot is read as
packed pairs (element 2i in the low half) widened to f32, and stored rounded to
BF16 (round to nearest even)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import pytest
import torch
from flydsl.expr.typing import Int64

from atom.models.qwen38.mono.kernels.blocks import gdn

_STREAM = fx.Stream(None)
THREADS = 256
# Exact in f32 on a BF16 value. With the BF16 significand m (implicit bit included,
# 128..255) odd, m * 1.5 is a BF16 tie only for m < 171; from 171 up the exponent
# moves and m * 3 / 4 falls a quarter off a half, so it rounds, but not on a tie.
SCALE = 1.5


def _round_trip(n, bf16):
    """Lane i loads elements [i n, i n + n) of ``src``, stores them as f32 to ``wide``
    and their ``SCALE`` multiples to ``dst`` (the pool's dtype)."""

    @flyc.kernel(
        name=f"q38_gdn_state_rt_n{n}_bf{int(bf16)}", known_block_size=[THREADS, 1, 1]
    )
    def rt(src: Int64, dst: Int64, wide: Int64):
        idx = fx.Int32(fx.thread_idx.x) * n
        vals = gdn.load_state(src, idx, n, bf16=bf16)
        gdn.store_state(wide, idx, vals, 0)
        gdn.store_state(dst, idx, [v * fx.Float32(SCALE) for v in vals], 0, bf16=bf16)

    @flyc.jit
    def launch(src: Int64, dst: Int64, wide: Int64, stream: fx.Stream = _STREAM):
        rt(src, dst, wide).launch(grid=(1,), block=(THREADS,), stream=stream)

    return launch


@pytest.mark.parametrize("n", [4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_state_loads_and_stores_match_torch(n, dtype):
    torch.manual_seed(0)
    src = (torch.randn(THREADS * n, device="cuda") * 4).to(dtype)
    # scaled, the values with an odd significand below 171 land on BF16 ties and
    # the other odd ones just off them: the BF16 store must round to nearest even
    # (truncation and ties-away both differ from torch on these)
    dst = torch.full_like(src, float("nan"))
    wide = torch.full((THREADS * n,), float("nan"), device="cuda")
    _round_trip(n, dtype == torch.bfloat16)(
        src.data_ptr(), dst.data_ptr(), wide.data_ptr()
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(wide, src.float(), rtol=0, atol=0)
    torch.testing.assert_close(dst, (src.float() * SCALE).to(dtype), rtol=0, atol=0)
