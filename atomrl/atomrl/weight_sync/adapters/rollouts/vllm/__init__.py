# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM rollout adapter: layout key, probe, shard maps and the worker mixin.

``adapter`` has ``VllmAdapter``, ``VllmRuntimeSide`` and ``layout_key``; ``probe`` the CPU
vLLM and its rank capture; ``shard_maps`` the torchrun entry point; ``worker`` the mixin a
vLLM worker extension inherits. Names are loaded on first use so importing the worker
mixin does not import the probe.
"""

_EXPORTS = {
    "VllmAdapter": "adapter",
    "VllmRuntimeSide": "adapter",
    "layout_key": "adapter",
    "check_engine_args": "probe",
    "VllmWeightSyncMixin": "worker",
}

__all__ = [
    "VllmAdapter",
    "VllmRuntimeSide",
    "VllmWeightSyncMixin",
    "check_engine_args",
    "layout_key",
]


def __getattr__(name: str):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{mod}"), name)
