# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Who writes a QSA layer's K / V cache: the real `forward`, `_gqa_prologue`
and `_core_rows` on a stand-in layer. A fused FP8 decode step's prologue
already wrote K / V, so `_core_rows` must not store them again (with the
normalized key gone it would store `None`); a prefill or a BF16-cache decode
step takes the separate kernels and stores the rotated key and the value
once."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

HEADS, KV_HEADS, DIM = 4, 1, 32
TOKENS = 3
Q_SIZE, KV_SIZE = HEADS * DIM, KV_HEADS * DIM


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            qsa_attention=load("atom.model_ops.qwen4_exp.qsa_attention"),
            attn=load("atom.model_ops.attentions.qwen4_exp_attn"),
        )


def _qk_norm(q, k):
    return q, k


def _qsa(modules):
    return modules.attn.Qwen4ExpQSAMetadata(
        block_tables=torch.zeros(1, 2, dtype=torch.int32),
        slot_mapping=torch.arange(TOKENS + 1),  # one padded row
        compressed_slot_mapping=torch.full((TOKENS + 1,), -1),
        token_to_req=torch.zeros(TOKENS + 1, dtype=torch.int32),
        logical_positions=torch.arange(TOKENS + 1),
        seq_lens=torch.tensor([TOKENS + 1], dtype=torch.int32),
        max_seq_len=TOKENS + 1,
    )


STEPS = {
    # step: (is_prefill, is_gqa_prologue_fused, stores in `_core_rows`)
    "fp8-decode-fused": (False, True, False),
    "fp8-prefill": (True, True, True),
    "bf16-decode": (False, False, True),
}


@pytest.mark.parametrize("step", list(STEPS))
def test_core_rows_stores_kv_unless_the_prologue_did(modules, monkeypatch, step):
    qa = modules.qsa_attention
    is_prefill, fused, stores = STEPS[step]
    qsa = _qsa(modules)
    forward_context = SimpleNamespace(
        attn_metadata=SimpleNamespace(qsa_metadata=qsa),
        context=SimpleNamespace(is_prefill=is_prefill, is_draft=False),
    )
    hidden = torch.zeros(TOKENS, 64, dtype=torch.bfloat16)
    positions = torch.arange(TOKENS)
    qkv = torch.randn(TOKENS, 2 * Q_SIZE + 2 * KV_SIZE).to(torch.bfloat16)
    rotated, prologue_query, stored, prologues = {}, [], [], []

    def mrope(rope, positions, q, k):
        rotated["query"], rotated["key"] = q + 1, k + 2
        return rotated["query"], rotated["key"]

    def prologue(q, k, v, *args):
        prologues.append(args)
        prologue_query.append(torch.ones(TOKENS, HEADS, DIM, dtype=torch.bfloat16))
        return prologue_query[-1]

    def attend(query, selected, *args):
        expected = prologue_query[0] if prologue_query else rotated["query"]
        assert query is expected
        return torch.zeros(TOKENS, HEADS, DIM, dtype=torch.bfloat16)

    plan = SimpleNamespace(ready=False)
    for name, value in {
        "get_forward_context": lambda: forward_context,
        "qsa_apply_mrope": mrope,
        "qsa_gqa_prologue_fp8": prologue,
        "_FlyDSLPrefill": SimpleNamespace(of=lambda layer, query, qsa: plan),
        "is_per_token_fp8_linear": lambda proj: False,
        "sigmoid_mul": lambda x, gate: x,
    }.items():
        monkeypatch.setattr(qa, name, value)

    norm = SimpleNamespace(weight=torch.ones(DIM), variance_epsilon=1e-6)
    layer = SimpleNamespace(
        q_size=Q_SIZE,
        kv_size=KV_SIZE,
        num_heads=HEADS,
        num_kv_heads=KV_HEADS,
        head_dim=DIM,
        may_take_region=False,
        is_gqa_prologue_fused=fused,
        qkv_proj=lambda h: qkv,
        qk_norm=_qk_norm,
        q_norm=norm,
        k_norm=norm,
        rotary_emb=None,
        k_cache=None,
        k_scale_cache=None,
        v_cache=None,
        v_scale_cache=None,
        o_proj=lambda x: x,
        _store_kv=lambda key, value, slots: stored.append((key, value, slots)),
        _select_tokens=lambda *args, **kwargs: None,
        _flydsl_attention=lambda *args: None,
        _attend=attend,
    )
    for name in ("_gqa_prologue", "_core_rows"):
        setattr(layer, name, getattr(qa.Qwen4ExpAttention, name).__get__(layer))

    out = qa.Qwen4ExpAttention.forward(layer, positions, hidden)

    assert out.shape == (TOKENS, Q_SIZE)
    assert len(prologues) == int(not stores)
    if not stores:
        assert stored == []
        return
    ((key, value, slots),) = stored
    assert key is rotated["key"]
    v = qkv.split([Q_SIZE, Q_SIZE, KV_SIZE, KV_SIZE], -1)[3]
    assert torch.equal(value, v.view(TOKENS, KV_HEADS, DIM))
    assert torch.equal(slots, torch.arange(TOKENS))
