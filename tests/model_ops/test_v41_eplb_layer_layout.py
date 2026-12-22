# SPDX-License-Identifier: MIT
"""DP8 + EP8 `FusedMoE` construction: unplaced V4.1 decoder experts keep the
ordinary EP weight allocation, and the all2all fusion route refuses a gated
shared expert."""

import contextlib
import importlib
from types import SimpleNamespace

import pytest
import torch


def _build_layer(
    moe, monkeypatch, rank, enable_eplb, backend, fused=None, **layer_kwargs
):
    """A real `FusedMoE` on DP8 + EP8, its shared expert fused unless the
    all2all backend is ``none`` (or as ``fused`` says)."""
    if fused is None:
        fused = backend != "none"
    if backend != "none":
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
    return moe.FusedMoE(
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
        **layer_kwargs,
    )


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
    expected = (
        pytest.raises(NotImplementedError, match="aiter#8734")
        if refused
        else contextlib.nullcontext()
    )
    with expected:
        layer = _build_layer(moe, monkeypatch, rank, enable_eplb, backend)
    if refused:
        return
    # Routing folds routed_scaling_factor exactly where the shared expert is
    # fused, here a LOCAL_REPLICA the dispatch appends after routing.
    assert layer.routing_folds_routed_scale is fused
    # A fused LOCAL_REPLICA takes one more slot on every rank.
    slots = (52 if enable_eplb else 48) + fused
    assert layer.num_redundant_experts == (32 if enable_eplb else 0)
    assert layer.global_num_experts == slots * 8
    assert layer.w13_weight.shape == (slots, 16, 8)
    assert layer.w2_weight.shape == (slots, 8, 8)
    base_experts = int((layer.expert_map[:384] >= 0).sum())
    expected_base = (52 if rank < 7 else 20) if enable_eplb else 48
    assert base_experts == expected_base


# LOCAL_REPLICA (no EPLB) and EPLB_ROUTED (EPLB): both append the shared column
# after routing, which on the MXFP4 route scores no shared gate.
@pytest.mark.parametrize(
    "enable_eplb", [False, True], ids=["local_replica", "eplb_routed"]
)
def test_all2all_fusion_refuses_a_gated_shared_expert(
    atom_modules, monkeypatch, enable_eplb
):
    moe = atom_modules.moe
    with pytest.raises(NotImplementedError, match="gated shared expert"):
        _build_layer(
            moe,
            monkeypatch,
            0,
            enable_eplb,
            "rccl",
            shared_expert_scoring_func="sigmoid",
        )


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "legacy_aiter"])
def test_gated_shared_expert_off_the_all2all_route_is_kept(
    atom_modules, monkeypatch, fused
):
    # Unfused, the model applies the gate; LEGACY_AITER scores the shared
    # column in routing. Neither is refused.
    moe = atom_modules.moe
    monkeypatch.setattr(moe, "init_aiter_topK_meta_data", lambda **kw: None)
    layer = _build_layer(
        moe,
        monkeypatch,
        0,
        False,
        "none",
        fused=fused,
        shared_expert_scoring_func="sigmoid",
    )
    expected = (
        moe.SharedExpertMode.LEGACY_AITER if fused else moe.SharedExpertMode.NONE
    )
    assert layer.expert_layout.mode is expected
    assert layer.shared_expert_scoring_func == "sigmoid"
