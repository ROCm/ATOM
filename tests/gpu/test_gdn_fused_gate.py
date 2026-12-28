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
launched. A step that also carries non-speculative decode rows or prefill
rows, a step without ReplaySSM, or the switch off keeps the separate launch.
"""

from types import SimpleNamespace

import pytest
import torch

from atom.model_ops import attention_gdn as gdn

HK, HV, D = 16, 48, 128
WIDTH = 4
WINDOW = 4
NUM_SPEC_SEQS = 9
PREFILL_LEN = 7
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


def _step(monkeypatch, layer, fused, num_decodes=0, replayssm=True, num_prefills=0):
    """One GDN forward of NUM_SPEC_SEQS verify windows, then `num_decodes`
    non-speculative decode rows; or, with `num_prefills`, that many prefill
    sequences of PREFILL_LEN tokens ahead of the verify windows (the spec rows
    then do not lead the batch)."""
    assert not (num_prefills and num_decodes)
    layer.gdn_fused_gate = fused
    torch.manual_seed(1)
    num_spec_tokens = NUM_SPEC_SEQS * WINDOW
    num_prefill_tokens = num_prefills * PREFILL_LEN
    num_non_spec = num_prefill_tokens + num_decodes
    num_tokens = num_spec_tokens + num_non_spec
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
        num_spec_slots + 2 + num_decodes + num_prefills,
        device=DEV,
        dtype=torch.int32,
    )
    token_ids = torch.arange(num_tokens, device=DEV)
    if num_prefills:
        # Prefill rows first, then the verify windows.
        spec_token_indx = token_ids[num_prefill_tokens:]
        non_spec_token_indx = token_ids[:num_prefill_tokens]
        non_spec_query_start_loc = torch.arange(
            0,
            num_prefill_tokens + 1,
            PREFILL_LEN,
            device=DEV,
            dtype=torch.int32,
        )
    else:
        spec_token_indx = token_ids[:num_spec_tokens]
        non_spec_token_indx = token_ids[num_spec_tokens:]
        non_spec_query_start_loc = torch.arange(
            num_decodes + 1, device=DEV, dtype=torch.int32
        )
    metadata = SimpleNamespace(
        replayssm=replayssm,
        has_initial_state=None,
        spec_query_start_loc=torch.arange(
            0, (NUM_SPEC_SEQS + 1) * WINDOW, WINDOW, device=DEV, dtype=torch.int32
        ),
        non_spec_query_start_loc=non_spec_query_start_loc,
        spec_sequence_masks=torch.ones(NUM_SPEC_SEQS, device=DEV, dtype=torch.bool),
        spec_token_indx=spec_token_indx,
        non_spec_token_indx=non_spec_token_indx,
        spec_state_indices_tensor=spec_slots.view(NUM_SPEC_SEQS, spec_columns),
        spec_state_indices_in_tensor=None,
        non_spec_state_indices_tensor=decode_slots,
        non_spec_state_indices_in_tensor=decode_slots,
        num_actual_tokens=num_tokens,
        num_accepted_tokens=torch.randint(
            1, WINDOW + 1, (NUM_SPEC_SEQS,), device=DEV, dtype=torch.int32
        ),
        num_prefills=num_prefills,
        num_decodes=num_decodes,
        # Prefill-only fields (read when num_prefills > 0).
        ssm_checkpoints=None,
        keep_intermediate_states=False,
        flydsl_prefill_metadata=None,
        non_spec_state_indices_i64=decode_slots.long(),
        non_spec_state_indices_in_i64=decode_slots.long(),
        no_initial_state=torch.zeros(num_prefills, device=DEV, dtype=torch.bool),
        num_spec_decodes=NUM_SPEC_SEQS,
        replayssm_max_query_len=WINDOW,
        replayssm_route="serial",
        replayssm_fork_slots=None,
        write_pos=torch.zeros(NUM_SLOTS, device=DEV, dtype=torch.int32),
        slot_idx=spec_slots[::spec_columns],
    )
    ssm_state = (
        torch.zeros(NUM_SLOTS, HV, D, D, device=DEV, dtype=torch.float32)
        if num_prefills
        else None
    )
    cache = SimpleNamespace(
        k_cache=conv_state,
        v_cache=ssm_state,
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
        if "q" not in recorded:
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
    if num_prefills:
        # The prefill rows' conv and chunk recurrence are stand-ins too; this
        # step is about which gates the verify windows get.
        def prefill_conv(x, *args, **kwargs):
            return x.transpose(0, 1).split([HK * D, HK * D, HV * D], dim=-1)

        def chunk(*, v, initial_state, **kwargs):
            return torch.zeros_like(v), initial_state

        monkeypatch.setattr(gdn, "causal_conv1d_fn", prefill_conv)
        monkeypatch.setattr(gdn, "chunk_gated_delta_rule", chunk)
        recorded["a"], recorded["b"], recorded["spec_rows"] = a, b, spec_token_indx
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


def test_a_step_mixing_prefill_and_verify_keeps_the_separate_launch(monkeypatch):
    # ReplaySSM and the switch on, prefill rows ahead of the verify windows:
    # the conv input of the verify windows is index_selected out of the batch
    # while a / b are the whole batch's, so the conv launch must not compute
    # the gates (`num_prefills == 0` in `fused_gate`). One separate launch,
    # and the ReplaySSM recurrence gets exactly the verify rows' gates.
    separate_gating = gdn.fused_gdn_gating
    layer = _gdn_layer()
    _hook_without_gates(layer)
    recorded, _, launches = _step(monkeypatch, layer, True, num_prefills=3)
    assert launches == 1
    rows = recorded["spec_rows"]
    want_g, want_beta = separate_gating(
        layer.A_log, recorded["a"], recorded["b"], layer.dt_bias
    )
    assert torch.equal(recorded["g"], want_g.index_select(1, rows))
    assert torch.equal(recorded["beta"], want_beta.index_select(1, rows))


def test_a_pure_spec_step_without_replayssm_keeps_the_separate_launch(monkeypatch):
    # The switch on, every GDN row speculative, but no ReplaySSM (RTP-LLM's
    # verify step): the conv update gets no gates.
    layer = _gdn_layer()
    _hook_without_gates(layer)
    recorded, _, launches = _step(monkeypatch, layer, True, replayssm=False)
    assert launches == 1
    assert "q" not in recorded  # the ReplaySSM recurrence never ran
