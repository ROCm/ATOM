# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The Qwen3.8-Flash-Next mono step as both halves of its tests see it (the
forward context of a verify step and the QSA metadata of a drafter step):
tests/test_qwen38_mono.py and tests/gpu/test_qwen38_mono.py; and a Qwen3.8 ``config.json``
text config (``_config_json``) for the geometry tests."""

from types import SimpleNamespace

import torch


def _fwd(batch=2, spec=4, prefill=False, replayssm=False, decodes=0, idx_rows=None):
    gdn = SimpleNamespace(
        replayssm=replayssm,
        num_prefills=0,
        num_decodes=decodes,
        num_spec_decodes=batch,
        spec_state_indices_tensor=torch.zeros(
            idx_rows or batch, spec, dtype=torch.int32
        ),
    )
    md = SimpleNamespace(gdn_metadata=gdn, image_mask=None)
    return SimpleNamespace(
        context=SimpleNamespace(is_prefill=prefill),
        ubatch_slices=None,
        attn_metadata=md,
    )


def _qsa(requests):
    return SimpleNamespace(block_tables=torch.zeros(requests, 4096, dtype=torch.int32))


def _config_json(ssm):
    """A Qwen3.8-Flash-Next ``config.json`` text config with GDN state ``ssm``."""
    from atom.models.qwen38.mono.kernels import geometry as geo

    g = geo.G
    cfg = {key: getattr(g, name) for key, name in geo._FIXED.items()}
    cfg.update(geo._REQUIRED)
    cfg.update(
        num_hidden_layers=g.layers,
        num_experts=g.experts,
        layer_types=list(g.layer_types),
        ple_layer_ids=[i + 1 for i in g.ple_layers],
        rope_parameters={
            "partial_rotary_factor": g.rotary_dim / g.head_dim,
            "rope_theta": g.rope_theta,
        },
        mamba_ssm_dtype=ssm,
    )
    return cfg
