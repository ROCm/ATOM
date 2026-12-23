# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native GDN layer: a pure speculative-decode step under ReplaySSM takes its
gates from the conv launch (ATOM_GDN_FUSED_GATE, on by default, read into
`GatedDeltaNet.gdn_fused_gate` when the layer is built).

The layer runs the real conv and gating kernels at Qwen3.8-Flash-Next's TP1
shape (16 k-heads, 48 v-heads, head dim 128, conv width 4, MTP 3 windows of 4
tokens); only the recurrences are stand-ins that record their inputs. With
the fused gate the ReplaySSM recurrence gets bit-identical q / k / v / g /
beta, the conv state is bit-identical, and `fused_gdn_gating` is not
launched. A step that also carries non-speculative decode rows, a step
without ReplaySSM, or the switch off keeps the separate launch.
"""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import attention_gdn as gdn

HK, HV, D = 16, 48, 128
WIDTH = 4
WINDOW = 4
NUM_SPEC_SEQS = 9
NUM_SLOTS = 48
CONV_DIM = 2 * HK * D + HV * D
DEV = "cuda"


def _gdn_layer():
    torch.manual_seed(0)
    layer = gdn.GatedDeltaNet.__new__(gdn.GatedDeltaNet)
    torch.nn.Module.__init__(layer)
    for name, value in {
        "layer_num": 0,
        "tp_size": 1,
        "num_k_heads": HK,
        "num_v_heads": HV,
        "head_k_dim": D,
        "head_v_dim": D,
        "key_dim": HK * D,
        "value_dim": HV * D,
        "A_log": torch.randn(HV, device=DEV, dtype=torch.float32),
        "dt_bias": torch.randn(HV, device=DEV, dtype=torch.bfloat16),
        "allow_aiter_flydsl": False,
        "activation": "silu",
        "conv1d": SimpleNamespace(
            weight=torch.randn(CONV_DIM, 1, WIDTH, device=DEV, dtype=torch.bfloat16),
            bias=None,
        ),
        "gdn_flydsl_policy": None,
        "gdn_fused_gate": True,
    }.items():
        setattr(layer, name, value)
    return layer


def _step(monkeypatch, layer, fused, num_decodes=0, replayssm=True):
    """One GDN forward of NUM_SPEC_SEQS verify windows, then `num_decodes`
    non-speculative decode rows."""
    layer.gdn_fused_gate = fused
    torch.manual_seed(1)
    num_spec_tokens = NUM_SPEC_SEQS * WINDOW
    num_tokens = num_spec_tokens + num_decodes
    # Slices of wider rows, as the input projections hand them over.
    mixed_qkv = torch.randn(num_tokens, CONV_DIM + 64, device=DEV).bfloat16()[
        :, :CONV_DIM
    ]
    ba = torch.randn(num_tokens, 2 * HV + 16, device=DEV).bfloat16()
    b, a = ba[:, :HV], ba[:, HV : 2 * HV]
    state_len = WIDTH - 1 + WINDOW - 1
    conv_state = torch.randn(
        NUM_SLOTS, CONV_DIM, state_len, device=DEV, dtype=torch.bfloat16
    )
    # ReplaySSM keeps one slot a sequence; without it the table has one
    # column per window token.
    spec_columns = 1 if replayssm else WINDOW
    num_spec_slots = NUM_SPEC_SEQS * spec_columns
    spec_slots = torch.arange(2, num_spec_slots + 2, device=DEV, dtype=torch.int32)
    decode_slots = torch.arange(
        num_spec_slots + 2,
        num_spec_slots + 2 + num_decodes,
        device=DEV,
        dtype=torch.int32,
    )
    token_ids = torch.arange(num_tokens, device=DEV)
    metadata = SimpleNamespace(
        replayssm=replayssm,
        has_initial_state=None,
        spec_query_start_loc=torch.arange(
            0, (NUM_SPEC_SEQS + 1) * WINDOW, WINDOW, device=DEV, dtype=torch.int32
        ),
        non_spec_query_start_loc=torch.arange(
            num_decodes + 1, device=DEV, dtype=torch.int32
        ),
        spec_sequence_masks=torch.ones(NUM_SPEC_SEQS, device=DEV, dtype=torch.bool),
        spec_token_indx=token_ids[:num_spec_tokens],
        non_spec_token_indx=token_ids[num_spec_tokens:],
        spec_state_indices_tensor=spec_slots.view(NUM_SPEC_SEQS, spec_columns),
        spec_state_indices_in_tensor=None,
        non_spec_state_indices_tensor=decode_slots,
        non_spec_state_indices_in_tensor=decode_slots,
        num_actual_tokens=num_tokens,
        num_accepted_tokens=torch.randint(
            1, WINDOW + 1, (NUM_SPEC_SEQS,), device=DEV, dtype=torch.int32
        ),
        num_prefills=0,
        num_decodes=num_decodes,
        num_spec_decodes=NUM_SPEC_SEQS,
        replayssm_max_query_len=WINDOW,
        replayssm_route="serial",
        replayssm_fork_slots=None,
        write_pos=torch.zeros(NUM_SLOTS, device=DEV, dtype=torch.int32),
        slot_idx=spec_slots[::spec_columns],
    )
    cache = SimpleNamespace(
        k_cache=conv_state,
        v_cache=None,
        replay_buf_k=None,
        replay_buf_u=None,
        replay_buf_g=None,
        replay_flush_arrivals=None,
        replay_flush_wait=None,
    )
    context = SimpleNamespace(
        attn_metadata=SimpleNamespace(gdn_metadata=metadata),
        kv_cache_data={"layer_0": cache},
    )
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)

    recorded = {}

    def replayssm(*, q, k, v, g, beta, o=None, **kwargs):
        # The first call is the verify windows' (the decode rows' comes after).
        if not recorded:
            recorded.update(q=q.clone(), k=k.clone(), v=v.clone(), g=g, beta=beta)
        if o is None:
            return torch.zeros_like(v)
        o.zero_()
        return o.unsqueeze(0)

    def recurrent(*, v, **kwargs):
        return torch.zeros_like(v), None

    gating_calls = []
    separate_gating = gdn.fused_gdn_gating

    def gating(*args, **kwargs):
        gating_calls.append(args)
        return separate_gating(*args, **kwargs)

    monkeypatch.setattr(gdn, "replayssm_gated_delta_rule", replayssm)
    monkeypatch.setattr(gdn, "fused_recurrent_gated_delta_rule", recurrent)
    monkeypatch.setattr(gdn, "fused_gdn_gating", gating)
    core_attn_out = torch.empty(num_tokens + 3, HV, D, device=DEV, dtype=torch.bfloat16)
    layer(mixed_qkv, b, a, core_attn_out, "layer_0")
    torch.cuda.synchronize()
    return recorded, conv_state, len(gating_calls)


def test_fused_gate_is_bit_identical_to_the_separate_launch(monkeypatch):
    layer = _gdn_layer()
    separate, separate_state, separate_launches = _step(monkeypatch, layer, False)
    fused, fused_state, fused_launches = _step(monkeypatch, layer, True)

    assert separate_launches == 1 and fused_launches == 0
    assert torch.equal(fused_state, separate_state)
    for name in ("q", "k", "v", "g", "beta"):
        want, got = separate[name], fused[name]
        assert got.dtype == want.dtype and got.shape == want.shape, name
        assert torch.equal(got, want), name


def _hook_without_gates(layer):
    """Replace the conv update with a hook that refuses gates, as RTP-LLM's
    Qwen4Exp MTP target hook does on its block-mapped verify step."""
    plain = layer._spec_conv1d_update

    def hook(*args, gating=None):
        assert gating is None, "an unfused step passed gates to the conv update"
        return plain(*args)

    layer._spec_conv1d_update = hook


@pytest.mark.parametrize("fused, num_decodes", [(False, 0), (False, 3), (True, 3)])
def test_an_unfused_step_keeps_the_separate_launch(monkeypatch, fused, num_decodes):
    layer = _gdn_layer()
    _hook_without_gates(layer)
    _, _, launches = _step(monkeypatch, layer, fused, num_decodes=num_decodes)
    assert launches == 1


def test_a_pure_spec_step_without_replayssm_keeps_the_separate_launch(monkeypatch):
    # The switch on, every GDN row speculative, but no ReplaySSM (RTP-LLM's
    # verify step): the conv update gets no gates.
    layer = _gdn_layer()
    _hook_without_gates(layer)
    recorded, _, launches = _step(monkeypatch, layer, True, replayssm=False)
    assert launches == 1
    assert not recorded  # the ReplaySSM recurrence never ran
