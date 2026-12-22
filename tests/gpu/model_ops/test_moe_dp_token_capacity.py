# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DP-attention MoE token capacity against the topK metadata it sizes; the
capacity arithmetic alone is in tests/model_ops/test_moe_dp_token_capacity.py."""

from types import SimpleNamespace

from atom.model_ops.fused_moe.config import moe_kernel_token_capacity


def test_dpa_capacity_fits_gathered_topk_metadata():
    import atom.model_ops.topK as topK_mod

    cfg = SimpleNamespace(max_num_batched_tokens=16384, enable_dp_attention=True)
    cap = moe_kernel_token_capacity(cfg, dp_size=4, use_all2all=False)
    topK_mod.init_aiter_topK_meta_data.cache_clear()
    topK_mod.init_aiter_topK_meta_data(
        n_routed_experts=160,
        n_shared_experts=1,
        top_k=8,
        tp_rank=0,
        tp_size=1,
        max_num_tokens=cap,
        is_EP=False,
    )
    weights, ids = topK_mod.aiter_topK_meta_data
    assert weights.shape[0] >= 65536
    assert ids.shape[0] >= 65536
