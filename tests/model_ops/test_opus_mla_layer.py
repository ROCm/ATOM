# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which kernel ``MLAAttention._forward_decode`` reaches with an opus flat-row
plan (``ATOM_OPUS_MLA``) on the step's metadata, and what it passes it.

Runs against the AITER stand-ins with both kernels replaced, so the CPU job runs
it; the real kernel's side is tests/gpu/model_ops/test_opus_mla_gpu.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from opus_mla_helpers import HEADS, RANK, ROPE, _layer

with atom_under_stubs() as load:
    attention_mla = load("atom.model_ops.attention_mla")
    opus_mla = load("atom.model_ops.opus_mla")
    forward_context = load("atom.utils.forward_context")

FP8 = torch.float8_e4m3fn
Q_LEN, BS = 4, 3


def _metadata(plan):
    i32 = torch.int32
    metadata = forward_context.AttentionMetaData(
        max_seqlen_q=Q_LEN,
        cu_seqlens_q=torch.arange(0, (BS + 1) * Q_LEN, Q_LEN, dtype=i32),
        kv_indptr=torch.arange(0, (BS + 1) * 8, 8, dtype=i32),
        kv_indices=torch.arange(BS * 8, dtype=i32),
        kv_last_page_lens=torch.ones(BS, dtype=i32),
    )
    metadata.g_kv_indptr = torch.arange(0, (BS + 1) * 64, 64, dtype=i32)
    metadata.opus_plan = plan
    return metadata


def _kernel_refuses(num_heads, max_q_len, *, kv_dtype, q_dtype=None, kv_dim=None, **kw):
    """aiter's ``unsupported_reason`` at these tests' shapes: an FP8 query and
    KV cache of 576-wide rows."""
    if kv_dtype != FP8 or q_dtype not in (None, FP8):
        return "not FP8"
    if kv_dim not in (None, RANK + ROPE):
        return "not 576 wide"
    return None


@pytest.fixture
def calls(monkeypatch):
    """The kernel each ``_forward_decode`` reached, with its arguments."""
    seen = []
    monkeypatch.setattr(opus_mla, "unsupported_reason", _kernel_refuses)
    monkeypatch.setattr(
        attention_mla, "get_dp_group", lambda: SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(
        attention_mla, "should_use_persistent_mode", lambda **kwargs: True
    )

    def fake_mla_decode_fwd(*args, **kwargs):
        seen.append(("mla_decode_fwd", args, kwargs))
        return None, "default lse" if kwargs["return_lse"] else None

    def fake_opus_decode(*args, **kwargs):
        seen.append(("opus", args, kwargs))
        return torch.full((BS * Q_LEN, HEADS), 7.0)

    monkeypatch.setattr(attention_mla, "mla_decode_fwd", fake_mla_decode_fwd)
    monkeypatch.setattr(attention_mla, "opus_mla_decode", fake_opus_decode)
    return seen


def _decode(layer, metadata, rows=BS * Q_LEN, dtype=FP8, **kwargs):
    q = torch.empty(rows, HEADS, RANK + ROPE, dtype=dtype)
    kv = torch.empty(64, RANK + ROPE, dtype=dtype)
    return layer._forward_decode(q, kv, metadata, **kwargs)


def _mla(**kwargs):
    return _layer(attention_mla.MLAAttention, **kwargs)


def test_layer_runs_the_steps_plan(calls):
    plan = opus_mla.OpusMlaPlan(None, HEADS, Q_LEN)
    layer, metadata = _mla(), _metadata(plan)
    _decode(layer, metadata)
    ((name, args, kwargs),) = calls
    assert name == "opus" and args[0] is plan
    q, kv, o, qo_indptr, kv_indptr, kv_indices = args[1:]
    assert q.shape == (BS * Q_LEN, HEADS, RANK + ROPE)
    assert kv.shape == (64, 1, 1, RANK + ROPE)
    assert o.shape == (BS * Q_LEN, HEADS, RANK) and o.dtype == torch.bfloat16
    assert qo_indptr is metadata.cu_seqlens_q
    assert kv_indptr is metadata.kv_indptr and kv_indices is metadata.kv_indices
    assert kwargs == {
        "sm_scale": layer.scale,
        "q_scale": layer._q_scale,
        "kv_scale": layer._k_scale,
        "g_kv_indptr": None,
        "cp_world_size": 1,
        "cp_rank": 0,
    }


def test_layer_passes_round_robin_cp_and_returns_the_lse(calls):
    layer = _mla(dcp_world_size=8)
    metadata = _metadata(opus_mla.OpusMlaPlan(None, HEADS, Q_LEN))
    o, lse = _decode(layer, metadata, return_lse=True)
    ((name, _, kwargs),) = calls
    assert name == "opus" and o.shape == (BS * Q_LEN, HEADS, RANK)
    assert lse.shape == (BS * Q_LEN, HEADS) and bool((lse == 7.0).all())
    assert kwargs["g_kv_indptr"] is metadata.g_kv_indptr
    assert (kwargs["cp_world_size"], kwargs["cp_rank"]) == (8, 7)


def test_layer_without_a_plan_keeps_mla_decode_fwd(calls):
    _decode(_mla(), _metadata(None))
    assert [name for name, _, _ in calls] == ["mla_decode_fwd"]


def test_drafter_step_0_runs_the_plan_and_later_steps_keep_mla_decode_fwd(calls):
    """The MTP drafter runs on the target's metadata. Its step 0 is the
    target's decode over the scheduled rows; later steps rewrite the metadata
    to one token a request, and DSpark's draft block clears ``causal``."""
    layer = _mla()
    metadata = _metadata(opus_mla.OpusMlaPlan(None, HEADS, Q_LEN))
    _decode(layer, metadata, rows=(BS - 1) * Q_LEN)
    metadata.max_seqlen_q = 1
    _decode(layer, metadata, rows=BS)
    metadata.max_seqlen_q = Q_LEN
    metadata.causal = False
    _decode(layer, metadata)
    assert [name for name, _, _ in calls] == [
        "opus",
        "mla_decode_fwd",
        "mla_decode_fwd",
    ]


def test_a_layer_of_another_width_or_dtype_keeps_mla_decode_fwd(calls):
    _decode(_mla(), _metadata(opus_mla.OpusMlaPlan(None, 96, Q_LEN)))
    plan = opus_mla.OpusMlaPlan(None, HEADS, Q_LEN)
    _decode(_mla(), _metadata(plan), dtype=torch.bfloat16)
    assert [name for name, _, _ in calls] == ["mla_decode_fwd"] * 2
