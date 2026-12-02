# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ergo's config (without transformers' ErgoConfig), its checkpoint names and its router."""

from aiter_stub import atom_under_stubs

from atom.model_loader.weight_names import CheckpointNameRewriter
from atom.models.ergo_config import (
    ergo_layer_is_dense,
    ergo_layer_is_global,
    normalize_ergo_config,
)

CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "num_hidden_layers": 64,
    "global_attention_every_n_layers": 4,
    "local_attention_window": 512,
    "num_dense_blocks": 1,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "rope_theta": 1000000.0,
    "torch_dtype": "bfloat16",
    "max_position_embeddings": 1048576,
    "quantization_config": {"quant_method": "mxfp4"},
}


def test_derived_fields():
    import torch

    cfg = normalize_ergo_config(CONFIG)
    assert cfg.model_type == "ergo"
    assert cfg.sliding_window == 512
    assert cfg.head_dim == 128
    assert cfg.n_routed_experts == 256
    assert cfg.dtype == torch.bfloat16
    # transformers' ErgoConfig.__post_init__
    assert cfg.layer_types[:4] == ["sliding_attention"] * 3 + ["full_attention"]
    assert cfg.layer_types.count("full_attention") == 16
    assert cfg.mlp_layer_types[:2] == ["dense", "sparse"]
    for i in range(64):
        assert ergo_layer_is_global(cfg, i) == (cfg.layer_types[i] == "full_attention")
        assert ergo_layer_is_dense(cfg, i) == (cfg.mlp_layer_types[i] == "dense")


def test_checkpoint_names():
    # The model module imports AITER: against the stand-ins, so the CPU job runs it.
    with atom_under_stubs() as load:
        mapper = load("atom.models.ergo").ErgoForCausalLM.weights_mapper
    rewriter = CheckpointNameRewriter(weights_mapper=mapper, num_hidden_layers=4)
    expect = {
        "tok_embeddings.weight": "model.tok_embeddings.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
        "layers.0.attention.wqkv.weight": "model.layers.0.attention.wqkv.weight",
        "layers.0.attention_norm.weight": "model.layers.0.attention_norm.weight",
        "layers.0.feed_forward.up.weight": "model.layers.0.feed_forward.up.weight",
        "layers.1.feed_forward.shared_up_proj": (
            "model.layers.1.feed_forward.shared_up_proj.weight"
        ),
        "layers.1.feed_forward.shared_down_proj": (
            "model.layers.1.feed_forward.shared_down_proj.weight"
        ),
        "layers.1.feed_forward.up_proj": "model.layers.1.feed_forward.up_proj",
        "layers.1.feed_forward.up_proj_scale": (
            "model.layers.1.feed_forward.up_proj_scale"
        ),
        "layers.1.feed_forward.expert_output_norm.scale": (
            "model.layers.1.feed_forward.expert_output_norm.scale"
        ),
        "layers.3.post_ffn_residual.scale": "model.layers.3.post_ffn_residual.scale",
        # past the (overridden) last layer: not read
        "layers.4.attention.wo.weight": None,
    }
    for ckpt, param in expect.items():
        assert rewriter.rewrite(ckpt) == param, ckpt


def test_router_matches_the_reference():
    import torch

    with atom_under_stubs() as load:
        ergo_route = load("atom.models.ergo").ergo_route
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(33, 256, generator=gen)
    bias = torch.randn(256, generator=gen) * 0.1
    w, ids = ergo_route(logits, bias, 8, 8**0.5)
    # transformers' ErgoTopkRouter.forward
    scores = logits.sigmoid()
    ref_ids = (scores + bias).topk(8, sorted=False).indices
    ref_w = scores.gather(1, ref_ids)
    ref_w = ref_w / (ref_w.sum(-1, keepdim=True) + 1e-20) * 8**0.5
    ref_w = ref_w.to(torch.bfloat16).float()
    order, ref_order = ids.long().sort(-1).indices, ref_ids.sort(-1).indices
    assert torch.equal(ids.long().gather(1, order), ref_ids.gather(1, ref_order))
    torch.testing.assert_close(w.gather(1, order), ref_w.gather(1, ref_order))
