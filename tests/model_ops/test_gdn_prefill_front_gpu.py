# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GDN prefill with the aiter FlyDSL front matches the Triton conv path.

Runs the real GatedDeltaNet.forward prefill (only the request context is a
fixture) with the front off and on, for the FlyDSL and the local chunk
recurrence, with each request's state updated in place or forked from a
checkpoint slot into a fresh one, and compares the output, conv and SSM state
and the intermediate state snapshots.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

if not torch.cuda.is_available() or not torch.version.hip:
    pytest.skip("requires a ROCm GPU", allow_module_level=True)

from atom.model_ops import attention_gdn as native
from atom.model_ops.fla_ops import chunk
from atom.model_ops.fla_ops import gdn_flydsl as flydsl
from atom.model_ops.fla_ops import gdn_prefill_front as front
from atom.model_ops.mamba_ops.causal_conv1d import compute_causal_conv1d_metadata

if front._ops() is None:
    pytest.skip(
        "aiter has no flydsl_gdn_prefill_front with cache_indices_in",
        allow_module_level=True,
    )
if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx942":
    pytest.skip("the FlyDSL prefill front targets gfx942", allow_module_level=True)

LENGTHS = (7, 129)
ROWS, SLOTS, D = sum(LENGTHS), 5, 128


def _inputs(ssm_dtype, conv_dtype, fork=False, tp_size=2):
    torch.manual_seed(8804)
    hk, hv = 16 // tp_size, 48 // tp_size
    conv_dim = (2 * hk + hv) * D
    impl = native.GatedDeltaNet.__new__(native.GatedDeltaNet)
    torch.nn.Module.__init__(impl)
    impl.layer_num, impl.tp_size = 0, tp_size
    impl.num_k_heads, impl.num_v_heads = 16, 48
    impl.head_k_dim = impl.head_v_dim = D
    impl.activation = "silu"
    weight = (torch.randn(conv_dim, 1, 4, device="cuda") * 0.2).to(torch.bfloat16)
    impl.conv1d = NS(weight=weight, bias=None)
    impl.A_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.2
    impl.dt_bias = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.2
    # qkv is a view of the wider qkvz projection output, as in the model.
    backing = (torch.randn(ROWS, conv_dim + hv * D, device="cuda") * 0.2).to(
        torch.bfloat16
    )
    gates = (torch.randn(ROWS, 2 * hv, device="cuda") * 0.2).to(torch.bfloat16)
    starts = torch.tensor([0, LENGTHS[0], ROWS], device="cuda", dtype=torch.int32)
    return NS(
        impl=impl,
        hk=hk,
        hv=hv,
        conv_dim=conv_dim,
        conv=(torch.randn(SLOTS, conv_dim, 3, device="cuda") * 0.2).to(conv_dtype),
        ssm=(torch.randn(SLOTS, hv, D, D, device="cuda") * 0.05).to(ssm_dtype),
        # A fork reads each request's checkpoint slot and writes a fresh one.
        reads=torch.tensor([2, 1], device="cuda", dtype=torch.int32),
        writes=torch.tensor(
            [3, 4] if fork else [2, 1], device="cuda", dtype=torch.int32
        ),
        starts=starts,
        initial=torch.tensor([True, False], device="cuda", dtype=torch.bool),
        mixed=backing[:, :conv_dim],
        a=gates[:, :hv],
        b=gates[:, hv:],
        conv_metadata=compute_causal_conv1d_metadata(starts, ROWS),
    )


def _forward(data, *, enable_front, use_flydsl):
    conv, ssm = data.conv.clone(), data.ssm.clone()
    data.impl.gdn_flydsl_policy = NS(prefill=use_flydsl, decode=False)
    schedule = (
        flydsl.build_prefill_metadata(LENGTHS, data.starts) if use_flydsl else None
    )
    if use_flydsl and schedule is None:
        pytest.skip("FlyDSL GDN prefill is unavailable in this aiter")
    # With the switch off the plugin passes no schedule.
    front_metadata = None
    if enable_front:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(front, "_ENABLED", True)
            front_metadata = front.front_schedule(data.starts, LENGTHS)
    metadata = NS(
        has_initial_state=data.initial,
        spec_query_start_loc=None,
        non_spec_query_start_loc=data.starts,
        spec_sequence_masks=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=data.writes,
        non_spec_state_indices_in_tensor=data.reads,
        num_actual_tokens=ROWS,
        num_accepted_tokens=None,
        num_prefills=2,
        num_decodes=0,
        ssm_checkpoints=None,
        flydsl_prefill_metadata=schedule,
        prefill_front_metadata=front_metadata,
        keep_intermediate_states=True,
        non_spec_state_indices_in_i64=data.reads.long(),
        non_spec_state_indices_i64=data.writes.long(),
        no_initial_state=~data.initial,
        nums_dict=data.conv_metadata[0],
        batch_ptr=data.conv_metadata[1],
        token_chunk_offset_ptr=data.conv_metadata[2],
    )
    ctx = NS(
        attn_metadata=NS(gdn_metadata=metadata),
        kv_cache_data={"layer_0": NS(k_cache=conv, v_cache=ssm)},
    )
    counts = {"front": 0, "flydsl": 0, "local": 0}
    real_front, real_flydsl, real_chunk = (
        front.try_prefill_front,
        flydsl.prefill,
        native.chunk_gated_delta_rule,
    )

    def count_front(*args, **kwargs):
        value = real_front(*args, **kwargs)
        counts["front"] += value is not None
        return value

    norm_flags = []

    def count_flydsl(*args, **kwargs):
        counts["flydsl"] += 1
        norm_flags.append(kwargs.get("use_qk_l2norm_in_kernel"))
        return real_flydsl(*args, **kwargs)

    def count_chunk(*args, **kwargs):
        counts["local"] += 1
        norm_flags.append(kwargs["use_qk_l2norm_in_kernel"])
        return real_chunk(*args, **kwargs)

    out = torch.full(
        (ROWS, data.hv, D), float("nan"), device="cuda", dtype=torch.bfloat16
    )
    chunk.pop_last_intermediate_states()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(native, "get_forward_context", lambda: ctx)
        patch.setattr(front, "try_prefill_front", count_front)
        patch.setattr(flydsl, "prefill", count_flydsl)
        patch.setattr(native, "chunk_gated_delta_rule", count_chunk)
        data.impl.forward(data.mixed, data.b, data.a, out, "layer_0")
    torch.cuda.synchronize()
    snapshots = chunk.pop_last_intermediate_states()
    assert snapshots is not None, "intermediate state snapshots were not published"
    if use_flydsl and not counts["flydsl"]:
        pytest.skip("FlyDSL GDN prefill does not support these heads in this aiter")
    assert counts == {
        "front": int(enable_front),
        "flydsl": int(use_flydsl),
        "local": int(not use_flydsl),
    }, counts
    # q/k are normalized once, by the front or by the recurrence. With the front
    # off, the FlyDSL call carries no new argument, exactly as on main.
    if use_flydsl:
        assert norm_flags == [False if enable_front else None], norm_flags
    else:
        assert norm_flags == [not enable_front], norm_flags
    used = set(data.reads.tolist()) | set(data.writes.tolist())
    untouched = torch.tensor([s for s in range(SLOTS) if s not in used], device="cuda")
    torch.testing.assert_close(conv[untouched], data.conv[untouched], rtol=0, atol=0)
    torch.testing.assert_close(ssm[untouched], data.ssm[untouched], rtol=0, atol=0)
    if not torch.equal(data.reads, data.writes):
        # A forked checkpoint stays readable by other requests.
        reads = data.reads.long()
        torch.testing.assert_close(conv[reads], data.conv[reads], rtol=0, atol=0)
    return {"out": out, "conv": conv, "ssm": ssm, "snapshots": snapshots.clone()}


@pytest.mark.parametrize("tp_size", [1, 2], ids=["tp1", "tp2"])
@pytest.mark.parametrize("fork", [False, True], ids=["in-place", "fork"])
@pytest.mark.parametrize("use_flydsl", [False, True], ids=["chunk", "flydsl"])
@pytest.mark.parametrize("ssm_dtype", [torch.bfloat16, torch.float32], ids=str)
def test_front_matches_triton_conv_prefill(ssm_dtype, use_flydsl, fork, tp_size):
    data = _inputs(ssm_dtype, torch.bfloat16, fork, tp_size)
    old = _forward(data, enable_front=False, use_flydsl=use_flydsl)
    new = _forward(data, enable_front=True, use_flydsl=use_flydsl)
    for key in ("out", "conv", "ssm", "snapshots"):
        exact = key == "conv"
        torch.testing.assert_close(
            new[key], old[key], rtol=0 if exact else 2e-2, atol=0 if exact else 2e-2
        )


def test_fp32_conv_state_keeps_the_triton_conv(monkeypatch):
    data = _inputs(torch.float32, torch.float32)
    before = data.conv.clone()
    monkeypatch.setattr(front, "_ENABLED", True)
    value = front.try_prefill_front(
        data.mixed,
        data.impl.conv1d.weight.view(data.conv_dim, 4),
        data.conv,
        data.writes,
        data.reads,
        data.initial,
        data.starts,
        data.hk,
        data.hv,
        head_k_dim=D,
        head_v_dim=D,
        bias=None,
        activation="silu",
        schedule=front.front_schedule(data.starts, LENGTHS),
    )
    assert value is None
    torch.testing.assert_close(data.conv, before, rtol=0, atol=0)
