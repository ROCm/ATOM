# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Lazy registry for speculative target-model interfaces."""

from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetInterfaceHook:
    method: str
    matcher: str
    installer: str


_TARGET_INTERFACE_HOOKS: list[TargetInterfaceHook] = []


def register_target_interface(*, method: str, matcher: str, installer: str) -> None:
    """Register an installer by import string without importing its model code."""
    hook = TargetInterfaceHook(method, matcher, installer)
    if hook not in _TARGET_INTERFACE_HOOKS:
        _TARGET_INTERFACE_HOOKS.append(hook)


def _resolve_callable(path: str):
    module_name, function_name = path.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def install_target_interface(
    wrapper,
    vllm_config,
    *,
    selected_model_arch: str,
    main_model_arch: str,
) -> bool:
    """Install the one matching target hook, if this wrapper is a target."""
    if selected_model_arch != main_model_arch:
        return False
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return False
    matches = [
        hook
        for hook in _TARGET_INTERFACE_HOOKS
        if hook.method == speculative_config.method
        and _resolve_callable(hook.matcher)(speculative_config)
    ]
    if len(matches) > 1:
        raise RuntimeError(
            f"multiple speculative target-interface hooks match {matches}"
        )
    if not matches:
        return False
    installer = _resolve_callable(matches[0].installer)
    installer(wrapper, vllm_config)
    return True
