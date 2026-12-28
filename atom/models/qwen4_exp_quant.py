# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen4Exp's quantization policy view (``Qwen4ExpQuantizationConfig``), importable without aiter: the model
builds its modules under it, and Qwen Mono's eligibility check (``qwen38.mono.config``) resolves Native's policy
through the same code (it imports neither aiter nor the model)."""

import fnmatch
import re


class Qwen4ExpQuantizationConfig:
    """Read-only policy view for HF and ATOM names, without rewriting regexes.

    Exclusions take precedence over ordered layer rules, as in QuantizationConfig.
    GDN policies also recognize the packed name, but the four checkpoint shards
    remain separate queries until their compatibility has been checked.
    """

    def __init__(self, config):
        self._config = config

    def __getattr__(self, name):
        return getattr(self._config, name)

    def get_layer_quant_config(
        self, layer_name, use_online_quant=False, *, check_children=False
    ):
        names = [layer_name]
        if layer_name.rsplit(".", 1)[-1] in (
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
        ):
            names.append(layer_name.rsplit(".", 1)[0] + ".in_proj_qkvzba")
        for name in tuple(names):
            if name.startswith("model."):
                names.append("model.language_model." + name[len("model.") :])
            elif name.startswith("visual."):
                names.append("model." + name)
        field = "online_" if use_online_quant else ""
        excludes = getattr(self._config, field + "exclude_layers")
        if self.quant_method == "compressed-tensors" and not use_online_quant:
            # Exact module targets do not exclude their children in this format.
            excluded = any(
                (
                    re.search(pattern[3:], name)
                    if pattern.startswith("re:")
                    else name == pattern
                    or (check_children and pattern.startswith(name + "."))
                )
                for name in names
                for pattern in excludes
            )
        else:
            excluded = any(
                self._config._is_excluded(name, excludes, check_children=check_children)
                for name in names
            )
        if excluded:
            # (the wrapped configuration's own spec class)
            return type(self._config.global_spec)(quant_dtype=self.torch_dtype)
        for pattern, spec in getattr(self._config, field + "layer_pattern_specs"):
            if any(
                (
                    name in pattern
                    if "*" not in pattern
                    else fnmatch.fnmatch(name, pattern)
                )
                for name in names
            ):
                return spec
        return getattr(self._config, field + "global_spec")
