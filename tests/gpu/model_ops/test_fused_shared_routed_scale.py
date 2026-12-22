# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3.1's routed scale under each fused shared-expert layout, through
the real router: `Mxfp4MoEMethod.select_experts` (aiter `topk_gating`, sigmoid
with a correction bias, renormalized) -> `place_experts` -> the model's
`combine`. With unit expert outputs (expert e writes basis vector e), the block
output row is each expert's coefficient: a routed expert must enter at rsf times
its renormalized gate, exactly once, the shared expert at 1.0 -- what the
unfused layer gives."""

from types import SimpleNamespace

import pytest
import torch

import atom.model_ops.topK as topK_module
from atom.model_ops.fused_moe.expert_layout import MoEExpertLayout, SharedExpertMode
from atom.model_ops.moe import FusedMoE, Mxfp4MoEMethod, routing_folds_routed_scale
from atom.models.minimax_m3.model import MiniMaxM3MoE

NUM_ROUTED, TOP_K, RSF, TOKENS = 128, 4, 2.0, 64
EP_SIZE, EP_RANK = 4, 1
SHARED = NUM_ROUTED  # the shared expert's column in the coefficient rows


class _Layer(SimpleNamespace):
    # Hashed by identity like the nn.Module it stands in for (EPLB keys its
    # placement table by layer).
    __hash__ = object.__hash__
    grouped_topk_fn = staticmethod(FusedMoE.grouped_topk_fn)
    shared_dispatch_base = FusedMoE.shared_dispatch_base
    shared_expert_weight = FusedMoE.shared_expert_weight
    to_dispatch_space = FusedMoE.to_dispatch_space


def _layer(mode: SharedExpertMode, bias: torch.Tensor) -> _Layer:
    fused = mode is not SharedExpertMode.NONE
    all2all = mode in (SharedExpertMode.LOCAL_REPLICA, SharedExpertMode.EPLB_ROUTED)
    layout = MoEExpertLayout.make(
        num_routed=NUM_ROUTED,
        num_fused_shared_experts=int(fused),
        num_configured_redundant=0,
        ep_size=EP_SIZE if all2all else 1,
        use_all2all=all2all,
        eplb_enabled=mode is SharedExpertMode.EPLB_ROUTED,
    )
    assert layout.mode is mode
    layer = _Layer(
        expert_layout=layout,
        num_fused_shared_experts=int(fused),
        ep_size=EP_SIZE if all2all else 1,
        ep_rank=EP_RANK if all2all else 0,
        local_num_experts=layout.physical_per_rank,
        # Not an EPLB-placed layer: no live metadata in one process, so
        # EPLB_ROUTED appends the shared column without the logical->physical
        # remap, which moves ids only, never weights.
        layer_id=None,
        routed_scaling_factor=RSF,
        top_k=TOP_K,
        renormalize=True,
        use_grouped_topk=False,
        topk_group=None,
        num_expert_group=None,
        custom_routing_function=None,
        scoring_func="sigmoid",
        e_score_correction_bias=bias,
        shared_expert_scoring_func=None,
    )
    # As FusedMoE.__init__ decides it.
    layer.routing_folds_routed_scale = routing_folds_routed_scale(layer)
    return layer


def _logical(layer: _Layer, ids: torch.Tensor) -> torch.Tensor:
    """Placed ids -> logical columns, the shared expert at SHARED."""
    layout = layer.expert_layout
    if layout.mode is SharedExpertMode.LOCAL_REPLICA:
        routed = ids[:, :TOP_K]
        routed = routed - routed // layout.physical_per_rank
        assert torch.all(ids[:, TOP_K] == layer.shared_dispatch_base)
        shared = torch.full_like(ids[:, TOP_K:], SHARED)
        return torch.cat((routed, shared), dim=1)
    return ids


def _coefficients(mode: SharedExpertMode, logits, bias) -> torch.Tensor:
    """The block output under unit expert outputs: [TOKENS, NUM_ROUTED + 1]."""
    layer = _layer(mode, bias)
    method = object.__new__(Mxfp4MoEMethod)
    method.use_flydsl_herd = False
    x = torch.empty(TOKENS, 8, device="cuda")
    weights, ids = Mxfp4MoEMethod.select_experts(method, layer, x, logits)
    weights, ids = Mxfp4MoEMethod.place_experts(method, layer, weights, ids)
    width = TOP_K + layer.num_fused_shared_experts
    assert weights.shape == ids.shape == (TOKENS, width)

    routed_output = torch.zeros(TOKENS, NUM_ROUTED + 1, device="cuda")
    routed_output.scatter_add_(1, _logical(layer, ids).long(), weights.float())
    block = SimpleNamespace(
        # As MiniMaxM3MoE.__init__ sets them from its FusedMoE layer.
        fuse_shared_experts=layer.num_fused_shared_experts > 0,
        routing_folds_routed_scale=layer.routing_folds_routed_scale,
        routed_scaling_factor=RSF,
    )
    shared_output = None
    if not block.fuse_shared_experts:
        shared_output = torch.zeros_like(routed_output)
        shared_output[:, SHARED] = 1.0
    return MiniMaxM3MoE.combine(block, routed_output, shared_output)


@pytest.fixture
def router():
    torch.manual_seed(0)
    logits = torch.randn(TOKENS, NUM_ROUTED, device="cuda").to(torch.bfloat16)
    bias = 0.1 * torch.randn(NUM_ROUTED, device="cuda", dtype=torch.float32)
    return logits, bias


@pytest.fixture
def legacy_buffer(monkeypatch):
    """LEGACY_AITER's prefilled shared column (id NUM_ROUTED, weight 1.0), the
    module global restored after."""
    monkeypatch.setattr(topK_module, "aiter_topK_meta_data", None)
    topK_module.init_aiter_topK_meta_data.__wrapped__(
        NUM_ROUTED, 1, TOP_K, 0, 1, shared_experts_score=1.0, max_num_tokens=TOKENS
    )


@pytest.mark.parametrize(
    "mode",
    [
        SharedExpertMode.LEGACY_AITER,
        SharedExpertMode.LOCAL_REPLICA,
        SharedExpertMode.EPLB_ROUTED,
    ],
    ids=lambda mode: mode.name,
)
def test_fused_shared_expert_keeps_the_routed_scale(router, legacy_buffer, mode):
    logits, bias = router
    expected = _coefficients(SharedExpertMode.NONE, logits, bias)
    got = _coefficients(mode, logits, bias)

    routed_sum = got[:, :SHARED].sum(dim=1)
    print(
        f"{mode.name}: routed coefficient row sum "
        f"min {routed_sum.min().item():.6f} max {routed_sum.max().item():.6f}; "
        f"shared {got[:, SHARED].unique().tolist()}; "
        f"unfused routed sum {expected[:, :SHARED].sum(dim=1).mean().item():.6f}"
    )
    # Renormalized gates sum to 1: rsf once over the routed experts.
    torch.testing.assert_close(
        routed_sum, torch.full_like(routed_sum, RSF), rtol=1e-5, atol=1e-5
    )
    assert torch.all(got[:, SHARED] == 1.0)
    # Expert by expert, what the unfused layer gives.
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
