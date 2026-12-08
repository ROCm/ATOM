# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""vLLM rollout adapter.

``adapter``: ``VllmAdapter``, ``layout_key`` and the supported engine arguments.
``runtime``: ``VllmRuntimeSide`` and ``VllmWeightSyncMixin``, used in the live engine.
``model``: one rank on CPU (``CpuVllm``). ``probe`` and ``probe_worker``: every rank
under torchrun. Names load on first use, so importing the mixin does not import vLLM's
probe code.
"""

_EXPORTS = {
    "VllmAdapter": "adapter",
    "VllmRuntimeSide": "runtime",
    "layout_key": "adapter",
    "check_engine_args": "adapter",
    "VllmWeightSyncMixin": "runtime",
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
