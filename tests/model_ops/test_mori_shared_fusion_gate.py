# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether DP + EP over MoRI fuses the shared expert into the routed MoE.
CPU only: `topK` is imported against the AITER stand-ins where AITER
cannot run."""

from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter
from conftest import atom_config_double


@pytest.fixture(scope="module")
def impl():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            topk=load("atom.model_ops.topK"),
            mori_v2=load("atom.model_ops.fused_moe.mori_v2_prepare_finalize"),
            mori=load("atom.model_ops.fused_moe.mori_prepare_finalize"),
            layout=load("atom.model_ops.fused_moe.expert_layout"),
        )


def _fused(
    monkeypatch,
    impl,
    *,
    eplb,
    switch,
    transport,
    backend="auto",
    ep=True,
    dp_attention=True,
):
    topk = impl.topk
    monkeypatch.setattr(topk.envs, "ATOM_FUSE_SHARED_EXPERT", switch)
    monkeypatch.setattr(topk.envs, "ATOM_DISABLE_MORI_EP", False)
    monkeypatch.setattr(topk.envs, "ATOM_MORI_V2", transport != "v1")
    # The dispatch MegaMoE is on, stated; its answer is the code under test.
    monkeypatch.setattr(impl.mori_v2, "_MEGA_STAGE1_FUSED", transport == "v2 compact")
    # Stated, not inherited: the gate asks whether MoRI is importable.
    monkeypatch.setattr(topk, "_has_module", lambda name: True)
    config = atom_config_double(
        quant_config=SimpleNamespace(exclude_layers=[], quant_dtype=None),
        parallel_config=SimpleNamespace(data_parallel_size=8),
        eplb_enable=eplb,
        moe_all2all_backend=backend,
        enable_dp_attention=dp_attention,
        enable_expert_parallel=ep,
    )
    for module in (topk, impl.mori):
        monkeypatch.setattr(module, "get_current_atom_config", lambda: config)
    return topk.is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config(None)


@pytest.mark.parametrize(
    "eplb, switch, transport, expected",
    [
        # EPLB fuses the shared expert as a routed expert.
        (True, False, "v1", True),
        (True, False, "v2 mori", True),
        # Without EPLB it is a LOCAL_REPLICA: MoRI v1 and MegaMoE's compact
        # dispatch follow the switch...
        (False, False, "v1", False),
        (False, True, "v1", True),
        (False, False, "v2 compact", False),
        (False, True, "v2 compact", True),
        # ...and MegaMoE's MoRI dispatch never fuses it.
        (False, True, "v2 mori", False),
    ],
)
# Plain DP + EP exchanges tokens over MoRI too: the same answers.
@pytest.mark.parametrize("dp_attention", [True, False])
def test_mori_shared_expert_fusion(
    monkeypatch, impl, eplb, switch, transport, expected, dp_attention
):
    fused = _fused(
        monkeypatch,
        impl,
        eplb=eplb,
        switch=switch,
        transport=transport,
        dp_attention=dp_attention,
    )
    assert fused is expected


@pytest.mark.parametrize("backend, ep", [("rccl", True), ("auto", False)])
def test_gate_is_only_for_mori_ep(monkeypatch, impl, backend, ep):
    """RCCL, or DP without EP, keeps fusing on MoRI v2 with the switch off."""
    fused = _fused(
        monkeypatch,
        impl,
        eplb=False,
        switch=False,
        transport="v2 mori",
        backend=backend,
        ep=ep,
    )
    assert fused is True


@pytest.mark.parametrize(
    "layer_eplb, transport, refused",
    [
        # EPLB is on, but this layer is built without it: a LOCAL_REPLICA, which
        # MegaMoE's MoRI dispatch gets wrong (ROCm/aiter#8734).
        (False, "v2 mori", True),
        (False, "v2 compact", False),
        (False, "v1", False),
        # A layer EPLB places routes its shared expert like a routed one.
        (True, "v2 mori", False),
    ],
)
def test_a_layer_eplb_does_not_place_is_refused_on_megamoe_mori(
    monkeypatch, impl, layer_eplb, transport, refused
):
    """The gate reads the global EPLB flag; FusedMoE checks the layout each
    layer actually gets."""
    monkeypatch.setattr(impl.topk.envs, "ATOM_MORI_V2", transport != "v1")
    monkeypatch.setattr(impl.mori_v2, "_MEGA_STAGE1_FUSED", transport == "v2 compact")
    monkeypatch.setattr(impl.mori, "get_current_atom_config", atom_config_double)
    layout = impl.layout.MoEExpertLayout.make(
        num_routed=128,
        num_fused_shared_experts=1,
        num_configured_redundant=0,
        ep_size=8,
        use_all2all=True,
        eplb_enabled=layer_eplb,
    )
    if refused:
        with pytest.raises(NotImplementedError, match="aiter#8734"):
            impl.mori.refuse_unsupported_local_replica(layout)
    else:
        impl.mori.refuse_unsupported_local_replica(layout)
