# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The caller-owned output of the MXFP4 sparse decode, against the real AITER
build. The MXFP4 index scorer's buffers, which need no GPU, are
tests/compile_only/test_minimax_m3_mxfp4_decode_batch.py; which rows the sparse
decode runs is tests/test_minimax_m3_mxfp4_decode_batch.py."""

import pytest
import torch


@pytest.mark.parametrize("planned", [True, False])
def test_the_caller_can_own_the_output(monkeypatch, planned):
    """`out=` is written in place and returned, planned or plan-free, in the caller's
    buffer (the pad rows past it untouched); another dtype is refused."""
    # Imported here: the module's AITER Triton imports probe the GPU's arch.
    from atom.model_ops.minimax_m3 import sparse_attn_mxfp4 as m

    def pa_decode(out, q, *a, **kw):
        out.copy_(torch.arange(out.shape[0], dtype=out.dtype).view(-1, 1, 1))

    monkeypatch.setattr(m, "pa_decode", pa_decode)
    monkeypatch.setattr(m, "get_recommended_splits", lambda *_a: 1)
    monkeypatch.setattr(m, "_FLYDSL_PLAN_MAX_BATCH", 4)  # 3 segments of 5 rows
    monkeypatch.setattr(m, "_flydsl_prepare_explicit_plan", lambda **kw: None)
    monkeypatch.setattr(m, "_flydsl_plan_scratch", lambda *a: (None, None, None))
    rows, hkv, heads = 5, 2, 4
    k = torch.zeros(3, hkv, 8704, dtype=torch.uint8)
    q = torch.zeros(rows, heads, 128, dtype=torch.float8_e4m3fn)
    bt = torch.zeros(rows * hkv, 2, dtype=torch.int32)
    ctx = torch.ones(rows * hkv, dtype=torch.int32)
    buf = torch.full((rows + 2, heads, 128), -1.0, dtype=torch.bfloat16)  # 2 pad rows
    args = (q, k, k, bt, ctx, hkv, 1.0, torch.bfloat16)
    got = m.sparse_pa_mxfp4(*args, planned=planned, out=buf[:rows])
    assert got.data_ptr() == buf.data_ptr() and got.shape == q.shape
    per_pair = got.view(rows * hkv, heads // hkv, 128)[:, 0, 0]
    # each segment's call numbers its own rows from 0, the plan-free one all of them
    want = [i % 4 for i in range(rows * hkv)] if planned else list(range(rows * hkv))
    assert per_pair.tolist() == [float(w) for w in want]
    assert (buf[rows:] == -1).all()
    with pytest.raises(ValueError, match="out must be"):
        m.sparse_pa_mxfp4(*args, out=torch.empty(q.shape, dtype=torch.float32))
