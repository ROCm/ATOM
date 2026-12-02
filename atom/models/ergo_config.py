# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Ergo's config without transformers' ``ErgoConfig`` (this image's
transformers predates it): the checkpoint's ``config.json`` as a plain
``PretrainedConfig``, with the values transformers' config derives
(``transformers/models/ergo/configuration_ergo.py``, Apache-2.0).

Imports nothing heavy: ``atom.config`` calls it while loading the config."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

ERGO_MODEL_TYPE = "ergo"


def ergo_layer_is_global(config, layer_idx: int) -> bool:
    """Every ``global_attention_every_n_layers``-th layer (1-based) attends to
    the whole context with no position embedding; the others are windowed and
    rotary."""
    return (layer_idx + 1) % config.global_attention_every_n_layers == 0


def ergo_layer_is_dense(config, layer_idx: int) -> bool:
    """The first ``num_dense_blocks`` layers have a dense MLP, no experts."""
    return layer_idx < config.num_dense_blocks


def normalize_ergo_config(config_dict: dict[str, Any]) -> PretrainedConfig:
    """``config.json`` of an Ergo checkpoint -> the config ATOM builds from."""
    cfg = dict(config_dict)
    cfg.pop("auto_map", None)
    num_layers = cfg.get("num_hidden_layers", 64)
    every_n = cfg.setdefault("global_attention_every_n_layers", 4)
    cfg.setdefault("num_dense_blocks", 1)
    cfg.setdefault("global_attention_scale", None)
    cfg.setdefault("moe_routed_scaling_factor", 8**0.5)
    cfg.setdefault("rms_norm_eps", 1e-12)
    cfg.setdefault("rope_theta", 1_000_000.0)
    # transformers' attribute_map: local_attention_window -> sliding_window
    if "sliding_window" not in cfg:
        cfg["sliding_window"] = cfg.get("local_attention_window", 512)
    cfg.setdefault("local_attention_window", cfg["sliding_window"])
    if not cfg.get("head_dim"):
        cfg["head_dim"] = cfg["hidden_size"] // cfg["num_attention_heads"]
    if cfg.get("layer_types") is None:
        cfg["layer_types"] = [
            "sliding_attention" if (i + 1) % every_n else "full_attention"
            for i in range(num_layers)
        ]
    if cfg.get("mlp_layer_types") is None:
        cfg["mlp_layer_types"] = [
            "dense" if i < cfg["num_dense_blocks"] else "sparse"
            for i in range(num_layers)
        ]
    # The rotary layers' parameters; the global layers have none.
    cfg.setdefault(
        "rope_parameters", {"rope_type": "default", "rope_theta": cfg["rope_theta"]}
    )
    # ATOM's MoE fields (_normalize_moe_config_fields reads num_experts too).
    cfg.setdefault("n_routed_experts", cfg.get("num_experts"))
    cfg.setdefault("num_experts_per_tok", 8)
    hf_config = PretrainedConfig.from_dict(cfg)
    # from_dict keeps the checkpoint's dtype under its new name only.
    if getattr(hf_config, "dtype", None) is None:
        import torch

        hf_config.dtype = getattr(torch, cfg.get("torch_dtype") or "bfloat16")
    return hf_config
