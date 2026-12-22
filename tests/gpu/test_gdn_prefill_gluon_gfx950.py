# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx950 Gluon GDN chunk prefill (`gdn_prefill_gluon_gfx950`) against the
Triton chunk kernel (`chunk_gated_delta_rule`): outputs, final states and the
interior chunk-boundary snapshots, over the walk plans (unsplit, uniform time
groups, per-sequence time groups)."""

import pytest
import torch

pytestmark = pytest.mark.arch("gfx950")

# Qwen3.8-Flash-Next at TP1: 16 key heads, 48 value heads, K = V = 128.
HQ, HV, D = 16, 48, 128
BF16 = torch.bfloat16


def _inputs(lengths, seed=0, with_state=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    t = sum(lengths)
    q = torch.randn(1, t, HQ, D, generator=g, device="cuda").to(BF16)
    k = torch.randn(1, t, HQ, D, generator=g, device="cuda").to(BF16)
    v = torch.randn(1, t, HV, D, generator=g, device="cuda").to(BF16)
    gate = -torch.nn.functional.softplus(
        torch.randn(1, t, HV, generator=g, device="cuda") - 2
    )
    beta = torch.sigmoid(torch.randn(1, t, HV, generator=g, device="cuda")).to(BF16)
    cu = torch.tensor([0, *lengths], device="cuda").cumsum(0).to(torch.int32)
    state = torch.randn(len(lengths), HV, D, D, generator=g, device="cuda") * 0.1
    if not with_state:
        state.zero_()
    return q, k, v, gate, beta, state, cu


def _chunks(lengths):
    return [-(-n // 64) for n in lengths]


def _triton(q, k, v, gate, beta, state, cu, snapshots=None):
    from atom.model_ops.fla_ops import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=gate,
        beta=beta,
        initial_state=state.clone(),
        output_final_state=True,
        cu_seqlens=cu,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        keep_intermediate_states=snapshots is not None,
        state_snapshots=snapshots,
    )


def _close(got, want, what):
    err = (got.float() - want.float()).abs()
    scale = want.float().abs().mean().clamp_min(1e-6)
    assert err.mean() / scale < 1e-2, f"{what}: mean rel err {err.mean() / scale}"
    assert err.max() / want.float().abs().max() < 5e-2, f"{what}: max err {err.max()}"


# Unsplit; few long sequences (uniform time groups); a mixed-length batch
# (per-sequence groups when the host chunk counts are given); short tails.
LENGTHS = [
    [64],
    [1, 100, 3000],
    [16384],
    [3000, 8192, 700],
    [4096, 4096],
    [37] * 40,
]


@pytest.mark.parametrize("plan", [True, False])
@pytest.mark.parametrize("lengths", LENGTHS, ids=str)
def test_matches_triton_chunk_kernel(lengths, plan):
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
        supports,
    )

    q, k, v, gate, beta, state, cu = _inputs(lengths, seed=len(lengths))
    assert supports(q, k, v)
    want_o, want_state = _triton(q, k, v, gate, beta, state, cu)
    o = torch.full_like(v, float("nan"))
    got_o, got_state = chunk_gated_delta_rule_gfx950(
        q,
        k,
        v,
        gate,
        beta,
        state,
        cu,
        seq_chunks=_chunks(lengths) if plan else None,
        o=o,
    )
    assert got_o.data_ptr() == o.data_ptr()
    assert got_state.shape == want_state.shape and got_state.dtype == torch.float32
    _close(got_o, want_o, "output")
    _close(got_state, want_state, "final state")


def test_zero_initial_state_and_fresh_output():
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
    )

    q, k, v, gate, beta, state, cu = _inputs([500, 1300], seed=7, with_state=False)
    want_o, want_state = _triton(q, k, v, gate, beta, state, cu)
    got_o, got_state = chunk_gated_delta_rule_gfx950(q, k, v, gate, beta, state, cu)
    _close(got_o, want_o, "output")
    _close(got_state, want_state, "final state")


@pytest.mark.parametrize("lengths", [[3000, 8192, 700], [16384], [200, 4100]], ids=str)
def test_interior_snapshots_match_triton(lengths):
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import (
        chunk_gated_delta_rule_gfx950,
    )
    from atom.model_ops.fla_ops.index import prepare_chunk_offsets

    q, k, v, gate, beta, state, cu = _inputs(lengths, seed=11)
    offsets = prepare_chunk_offsets(cu, 64)
    bound = sum(_chunks(lengths)) + len(lengths) + 1
    snap_idx = torch.full((bound,), -1, dtype=torch.int32, device="cuda")
    # A few interior chunk boundaries of every sequence.
    picks = []
    for seq, n in enumerate(_chunks(lengths)):
        for j in sorted({1, n // 2, n - 1}):
            if 0 < j < n:
                picks.append(int(offsets[seq]) + j)
    snap_idx[torch.tensor(picks, device="cuda")] = torch.arange(
        len(picks), dtype=torch.int32, device="cuda"
    )
    want_snap = torch.zeros(len(picks), HV, D, D, device="cuda")
    _triton(q, k, v, gate, beta, state, cu, snapshots=(snap_idx, want_snap))
    got_vk = torch.full((len(picks), HV, D, D), float("nan"), device="cuda")
    chunk_gated_delta_rule_gfx950(
        q,
        k,
        v,
        gate,
        beta,
        state,
        cu,
        seq_chunks=_chunks(lengths),
        snapshots=(snap_idx, offsets, got_vk),
    )
    _close(got_vk.transpose(-1, -2), want_snap, "snapshots")


def test_supports_rejects_other_shapes():
    from atom.model_ops.fla_ops.gdn_prefill_gluon_gfx950 import supports

    q, k, v, *_ = _inputs([128])
    assert supports(q, k, v)
    assert not supports(q.float(), k.float(), v.float())
    assert not supports(q[..., :64], k[..., :64], v)
    assert not supports(q, k, v[:, :, :40])  # 40 value heads over 16 key heads
    assert not supports(q[0], k[0], v[0])


def test_dispatch_gate(monkeypatch):
    import types

    from atom.model_ops import attention_gdn

    q, k, v, *_ = _inputs([128])

    def ok(ckpt=None, counts=(2,), keep=False):
        md = types.SimpleNamespace(
            prefill_chunk_counts=None if counts is None else list(counts),
            keep_intermediate_states=keep,
        )
        return attention_gdn._gluon_prefill_ok(q, k, v, ckpt, md)

    attention_gdn._gluon_prefill_target.cache_clear()
    monkeypatch.setenv("ATOM_QWEN4_EXP_GDN_PREFILL_GLUON", "1")
    try:
        assert ok()
        assert not ok(counts=None)  # not planned by Qwen4Exp's builder
        assert not ok(keep=True)  # every chunk-boundary state is published
        assert ok(ckpt={"interior_host": [False]})  # end targets only
        assert not ok(ckpt={"interior_host": [True]})  # reads the narrowed h
        assert ok(ckpt={"interior_host": [True], "snap_idx": None})
        assert not attention_gdn._gluon_prefill_ok(
            q.float(),
            k.float(),
            v.float(),
            None,
            types.SimpleNamespace(
                prefill_chunk_counts=[2], keep_intermediate_states=False
            ),
        )
        monkeypatch.setenv("ATOM_QWEN4_EXP_GDN_PREFILL_GLUON", "0")
        attention_gdn._gluon_prefill_target.cache_clear()
        assert not ok()
    finally:
        attention_gdn._gluon_prefill_target.cache_clear()
