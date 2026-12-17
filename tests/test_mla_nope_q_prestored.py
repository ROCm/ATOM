# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The absorb-into-q_out rope + KV write: where MLAAttention takes aiter's NoPE
op with ``q_nope_prestored`` (q_out's rope half and the KV cache only) and
where it keeps aiter's rope+cache op.

Builds real MLAAttention layers against the stand-in AITER, so Pre Checkin
(no AITER) runs this file. aiter's ``q_nope_prestored_supported`` is replaced
by fakes of the three builds a layer can meet."""

import pytest
import torch
from mla_decode_layers import attention_mla
from torch import nn

L, R, HEADS, TOKENS = 512, 64, 12, 5
NoPE = attention_mla.NoPositionalRotaryEmbedding
Rope = NoPE.__mro__[1]


@pytest.fixture(autouse=True)
def _q_tail_on(monkeypatch):
    monkeypatch.setenv("ATOM_MLA_Q_TAIL_CACHE", "1")


@pytest.fixture(autouse=True)
def _no_arch_probe(monkeypatch):
    # `native` points current_device at the CPU; on a GPU host MLAAttention's
    # gfx1250 probe would ask that "device" for its arch.
    monkeypatch.setattr(attention_mla, "kernel_arch", lambda: False)


def _with_nope_mode(rope=True):
    return not rope  # an aiter with the NoPE mode, on an arch that runs it


def _without_nope_mode(rope=True):
    return False  # an aiter with the NoPE mode, on an arch that does not


def _before_nope_mode():
    return True  # an aiter from before the NoPE mode: no `rope` argument


def _layer(cfg, rotary_cls):
    modules = attention_mla.MLAModules(
        q_lora_rank=None,
        kv_lora_rank=L,
        qk_nope_head_dim=128,
        qk_rope_head_dim=R,
        qk_head_dim=128 + R,
        v_head_dim=128,
        rotary_emb=rotary_cls(R, R, 16, 10000.0, is_neox_style=False),
        q_proj=nn.Linear(1, 1),
        kv_b_proj=nn.Linear(1, 1),
        o_proj=nn.Identity(),
        indexer=None,
        is_sparse=False,
        topk_tokens=None,
    )
    return attention_mla.MLAAttention(
        HEADS, L + R, 1.0, 1, cfg.kv_cache_dtype, 0, modules
    )


@pytest.mark.parametrize(
    "rotary_cls, query, expected",
    [
        (NoPE, _with_nope_mode, True),
        (NoPE, _without_nope_mode, False),
        (NoPE, _before_nope_mode, False),
        (Rope, _with_nope_mode, False),
    ],
    ids=["nope-supported", "nope-unsupported", "nope-old-aiter", "rope"],
)
def test_layer_decides_the_nope_op_once(
    native, monkeypatch, rotary_cls, query, expected
):
    monkeypatch.setattr(attention_mla, "q_nope_prestored_supported", query)
    assert _layer(native, rotary_cls)._nope_q_prestored is expected


def test_the_switch_off_keeps_the_rope_op(native, monkeypatch):
    monkeypatch.setenv("ATOM_MLA_Q_TAIL_CACHE", "0")
    monkeypatch.setattr(attention_mla, "q_nope_prestored_supported", _with_nope_mode)
    assert _layer(native, NoPE)._nope_q_prestored is False


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


@pytest.mark.parametrize(
    "query, absorb, op",
    [
        (_with_nope_mode, True, "nope"),
        (_without_nope_mode, True, "rope"),
        # Without the absorb nothing else writes q_out's nope half.
        (_with_nope_mode, False, "rope"),
    ],
    ids=["absorb-nope-op", "absorb-no-nope-mode", "no-absorb"],
)
def test_plain_cache_write_takes_the_decided_op(native, monkeypatch, query, absorb, op):
    monkeypatch.setattr(attention_mla, "q_nope_prestored_supported", query)
    layer = _layer(native, NoPE)
    # Off a GPU the device copy is the host scale itself; tell them apart.
    layer._k_scale_device = torch.ones(1)
    nope_op, rope_op = _Recorder(), _Recorder()
    monkeypatch.setattr(attention_mla, "fused_qk_cat_and_cache_mla", nope_op)
    monkeypatch.setattr(attention_mla, "fused_qk_rope_concat_and_cache_mla", rope_op)

    q_nope = torch.randn(TOKENS, HEADS, L, dtype=torch.bfloat16)
    q_rope = torch.randn(TOKENS, HEADS, R, dtype=torch.bfloat16)
    k_nope = torch.randn(TOKENS, L, dtype=torch.bfloat16)
    k_rope = torch.randn(TOKENS, 1, R, dtype=torch.bfloat16)
    kv_cache = torch.zeros(4, 8, L + R, dtype=torch.uint8)
    q_out = torch.zeros(TOKENS, HEADS, L + R, dtype=torch.uint8)
    slots = torch.tensor([0, -1, 9, -1, 31])
    positions = torch.arange(TOKENS)
    layer._rope_and_cache_plain(
        q_nope, q_rope, k_nope, k_rope, kv_cache, q_out, slots, positions, absorb
    )

    taken, other = (nope_op, rope_op) if op == "nope" else (rope_op, nope_op)
    assert len(taken.calls) == 1 and other.calls == []
    args, kwargs = taken.calls[0]
    if op == "nope":
        stand_in, q_pe, k_c, k_pe, cache, slot_mapping, k_scale = args
        assert kwargs == {"q_out": q_out, "q_nope_prestored": True}
        assert slot_mapping is slots
        assert k_c.shape == (TOKENS, 1, L) and k_pe.shape == (TOKENS, 1, R)
        # One row a token, the layout aiter's Triton op indexes by slot.
        assert cache.shape == (32, 1, L + R)
        assert cache.data_ptr() == kv_cache.data_ptr()
        # The op reads the scale through a pointer: the device copy.
        assert k_scale is layer._k_scale_device
    else:
        stand_in, q_pe = args[:2]
        assert args[5] is q_out and args[6] is slots
        assert kwargs["compute_all_q_rope"] is (layer.dcp_world_size > 1)
    assert q_pe is q_rope
    if absorb:
        # The nope half is the absorb's: a stride-0 stand-in, never q_nope.
        assert stand_in.shape == (TOKENS, HEADS, L) and stand_in.stride()[:2] == (
            0,
            0,
        )
    else:
        assert stand_in is q_nope
