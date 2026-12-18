# SPDX-License-Identifier: MIT
"""Unplaced V4.1 decoder experts keep the ordinary EP weight allocation."""

import contextlib
import importlib
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize(
    "enable_eplb, backend",
    [
        (False, "none"),
        (True, "none"),
        # Its fused shared expert is a LOCAL_REPLICA, which MegaMoE's MoRI
        # dispatch gives wrong output for (ROCm/aiter#8734): refused.
        (False, "mori"),
        # RCCL takes those rows, with ATOM_MORI_V2 set or not.
        (False, "rccl"),
    ],
)
def test_unplaced_layer_allocates_no_redundant_weights(
    atom_modules, monkeypatch, rank, enable_eplb, backend
):
    moe = atom_modules.moe
    fused = backend != "none"
    refused = backend == "mori"
    if fused:
        monkeypatch.setattr(moe, "_has_module", lambda name: True)
        monkeypatch.setattr(moe.envs, "ATOM_DISABLE_MORI_EP", False)
        monkeypatch.setattr(moe.envs, "ATOM_MORI_V2", True)
        mori_v2 = importlib.import_module(
            "atom.model_ops.fused_moe.mori_v2_prepare_finalize"
        )
        monkeypatch.setattr(mori_v2, "_MEGA_STAGE1_FUSED", False)
        # The fused path is wired up for MXFP4 only; the unquantized method
        # stands in for it, as the weights' format is not under test.
        monkeypatch.setattr(moe, "Mxfp4MoEMethod", moe.UnquantizedFusedMoEMethod)
    parallel = moe.FusedMoEParallelConfig(
        tp_size=1,
        dp_size=8,
        ep_size=8,
        tp_rank=0,
        dp_rank=rank,
        ep_rank=rank,
        use_ep=True,
        local_ep_size=8,
        requested_all2all_backend=backend,
    )
    monkeypatch.setattr(moe.FusedMoEParallelConfig, "make", lambda *args: parallel)
    group = SimpleNamespace(world_size=8, rank_in_group=rank)
    monkeypatch.setattr(moe, "get_dp_group", lambda: group)
    monkeypatch.setattr(moe, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        moe,
        "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
        lambda *a, **k: fused,
    )
    config = SimpleNamespace(
        eplb_enable=True,
        eplb_config=SimpleNamespace(num_redundant_experts=32),
        torch_dtype=torch.float32,
        fake_eplb=False,
        enable_dp_attention=True,
        max_num_batched_tokens=16,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    expected = (
        pytest.raises(NotImplementedError, match="aiter#8734")
        if refused
        else contextlib.nullcontext()
    )
    with expected:
        layer = moe.FusedMoE(
            num_experts=384,
            top_k=8,
            hidden_size=8,
            intermediate_size=8,
            tp_size=1,
            dp_size=8,
            layer_id=20,
            prefix="layers.20.ffn.experts",
            config=SimpleNamespace(n_shared_experts=1),
            enable_eplb=enable_eplb,
        )
    if refused:
        return
    # A fused LOCAL_REPLICA takes one more slot on every rank.
    slots = (52 if enable_eplb else 48) + fused
    assert layer.num_redundant_experts == (32 if enable_eplb else 0)
    assert layer.global_num_experts == slots * 8
    assert layer.w13_weight.shape == (slots, 16, 8)
    assert layer.w2_weight.shape == (slots, 8, 8)
    base_experts = int((layer.expert_map[:384] >= 0).sum())
    expected_base = (52 if rank < 7 else 20) if enable_eplb else 48
    assert base_experts == expected_base


@pytest.mark.parametrize(
    "eplb_enable, enable_eplb, include_draft, may_place",
    [
        (False, True, False, False),
        (False, True, True, False),
        (True, True, False, True),
        # An unplaced decoder layer.
        (True, False, False, False),
        # A drafter's layer built without redundant slots, which
        # include_draft_layers places as a permutation.
        (True, False, True, True),
    ],
)
def test_eplb_may_place(
    atom_modules, monkeypatch, eplb_enable, enable_eplb, include_draft, may_place
):
    """`eplb_may_place`: the layers EPLB can place, so the routes that only
    run on placed layers (V4.1's `PlacedTopk`) are installed on them alone."""
    moe = atom_modules.moe
    parallel = moe.FusedMoEParallelConfig(
        tp_size=1,
        dp_size=8,
        ep_size=8,
        tp_rank=0,
        dp_rank=0,
        ep_rank=0,
        use_ep=True,
        local_ep_size=8,
        requested_all2all_backend="none",
    )
    monkeypatch.setattr(moe.FusedMoEParallelConfig, "make", lambda *args: parallel)
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    monkeypatch.setattr(moe, "get_dp_group", lambda: group)
    monkeypatch.setattr(moe, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        moe,
        "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
        lambda *a, **k: False,
    )
    config = SimpleNamespace(
        eplb_enable=eplb_enable,
        eplb_config=SimpleNamespace(
            num_redundant_experts=0, include_draft_layers=include_draft
        ),
        torch_dtype=torch.float32,
        fake_eplb=False,
        enable_dp_attention=True,
        max_num_batched_tokens=16,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    layer = moe.FusedMoE(
        num_experts=128,
        top_k=6,
        hidden_size=8,
        intermediate_size=8,
        tp_size=1,
        dp_size=8,
        layer_id=43,
        prefix="mtp.0.ffn.experts",
        enable_eplb=enable_eplb,
    )
    assert layer.eplb_may_place is may_place
