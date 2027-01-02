# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""`paged_attention_asm` hands a one-query decode on a bf16 KV cache of 4 GiB
or more to run_pa_decode: `pa_fwd_asm`'s bf16 one-query kernel reads KV past
4 GiB of a cache as zeros.

Caches are meta tensors (sizes without memory) and the kernels are recorders,
so no device is needed. The GPU twin, tests/gpu/test_pa_asm_4gib.py, checks
the outputs."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

GIB4_BF16 = 2**31  # bf16 elements in 4 GiB


@pytest.fixture(scope="module")
def mha():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.attention_mha")


def _decode(monkeypatch, mha, k_elems, v_elems, max_seqlen_q=1, dtype="bf16"):
    calls = []
    monkeypatch.setattr(mha, "run_pa_fwd_asm", lambda **kw: calls.append("asm"))
    impl = object.__new__(mha.PagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.sinks = None
    impl.kv_cache_dtype = dtype
    impl.paged_attention_triton = lambda *a: calls.append("triton")
    meta = {"dtype": torch.bfloat16, "device": "meta"}
    metadata = SimpleNamespace(
        max_seqlen_q=max_seqlen_q,
        block_tables=None,
        context_lens=None,
        cu_seqlens_q=None,
    )
    ctx = SimpleNamespace(attn_metadata=metadata)
    impl.paged_attention_asm(
        None,
        None,
        None,
        torch.empty(k_elems, **meta),
        torch.empty(v_elems, **meta),
        None,
        None,
        ctx,
    )
    return calls


@pytest.mark.parametrize(
    "k_elems, v_elems, runner",
    [
        (GIB4_BF16 - 1, GIB4_BF16 - 1, "asm"),
        (GIB4_BF16, GIB4_BF16, "triton"),
        (GIB4_BF16 - 1, GIB4_BF16, "triton"),
        (GIB4_BF16 + 1, 16, "triton"),
    ],
)
def test_a_cache_of_4_gib_or_more_leaves_pa_fwd_asm(
    monkeypatch, mha, k_elems, v_elems, runner
):
    assert _decode(monkeypatch, mha, k_elems, v_elems) == [runner]


def test_multi_query_decode_past_4_gib_stays_on_pa_fwd_asm(monkeypatch, mha):
    """pa_fwd_asm's multi-query kernels address past 4 GiB correctly (the GPU
    twin checks it), and they read ragged query rows, which run_pa_decode
    does not."""
    assert _decode(monkeypatch, mha, GIB4_BF16, GIB4_BF16, 2) == ["asm"]


@pytest.mark.parametrize("arch, runner", [("gfx950", "asm"), ("gfx942", "triton")])
def test_an_fp8_cache_past_4_gib_leaves_pa_fwd_asm_off_gfx950(
    monkeypatch, mha, arch, runner
):
    """The fp8 one-query kernel reads past 4 GiB correctly on gfx950 (MI355X,
    to 9 GiB); elsewhere it is not measured, so it takes the fallback."""
    monkeypatch.setattr(mha, "get_gfx_runtime", lambda: arch)
    elems = 2 * GIB4_BF16
    assert _decode(monkeypatch, mha, elems, elems, dtype="fp8") == [runner]
