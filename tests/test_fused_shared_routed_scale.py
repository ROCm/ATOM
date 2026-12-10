# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pytest
import torch
from import_guard import skip_if_dependency_missing

try:
    # aiter/triton absent under bare non-GPU pytest
    import atom.model_ops.moe as moe_mod
except ImportError as exc:
    skip_if_dependency_missing(exc, "requires full atom import env")


def _layer(scoring_func, num_fused_shared_experts):
    return SimpleNamespace(
        use_grouped_topk=False,
        top_k=4,
        renormalize=True,
        topk_group=None,
        num_expert_group=None,
        custom_routing_function=None,
        scoring_func=scoring_func,
        e_score_correction_bias=None,
        shared_expert_scoring_func=None,
        routed_scaling_factor=2.0,
        num_fused_shared_experts=num_fused_shared_experts,
    )


@pytest.mark.parametrize(
    "scoring_func, fused, scale",
    [
        # MiniMax-M3 scales outside MoE only when the shared expert is not fused.
        ("sigmoid", 0, 1.0),
        ("sigmoid", 1, 2.0),
        # DeepSeek-V4 always folds it into routing.
        ("sqrtsoftplus", 0, 2.0),
        ("sqrtsoftplus", 1, 2.0),
    ],
)
def test_dispatch_fused_shared_expert_folds_the_routed_scale(
    monkeypatch, scoring_func, fused, scale
):
    """An all2all layout appends the shared column after routing: routing gets
    no shared column but still folds the routed scale (ROCm/aiter#8734)."""
    seen = []
    monkeypatch.setattr(moe_mod, "pass_scheduled_tokens_gpu", lambda rows: None)
    monkeypatch.setattr(
        moe_mod, "topk_gating", lambda *args, **kwargs: seen.append(args[5])
    )
    logits = torch.zeros(3, 128)
    moe_mod._select_logical(_layer(scoring_func, fused), logits, logits, 128, 0)
    assert seen == [scale]
