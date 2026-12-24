# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Keep Triton modules alive across SGLang graph and compile-only execution."""

from __future__ import annotations

import gc
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any
from unittest.mock import patch

_CAPTURED_GRAPH_TRITON_KERNELS: list[Any] = []
_PATCH_APPLIED = False
FreezeGC = Callable[[bool], AbstractContextManager[None]]


@contextmanager
def retain_triton_kernels() -> Iterator[None]:
    """Retain Triton kernels whose destructors run inside this execution scope."""

    try:
        from triton.compiler.compiler import CompiledKernel
    except ImportError:
        yield
        return

    def retain_kernel(kernel: Any) -> None:
        _CAPTURED_GRAPH_TRITON_KERNELS.append(kernel)

    with patch.object(CompiledKernel, "__del__", retain_kernel):
        yield


def _wrap_freeze_gc(original_freeze_gc: FreezeGC) -> FreezeGC:
    """Add Triton retention without changing SGLang's GC policy."""

    @contextmanager
    def freeze_gc(enable_cudagraph_gc: bool) -> Iterator[None]:
        with original_freeze_gc(enable_cudagraph_gc), retain_triton_kernels():
            yield

    return freeze_gc


@contextmanager
def _pause_gc_while_recording(
    original_scope: Callable[[], AbstractContextManager[None]],
) -> Iterator[None]:
    """Hook around SGLang's scope for recording one CUDA graph: no GC inside it.

    torch.compile leaves kernels it no longer uses in reference cycles. Since
    torch 2.13 such a kernel unloads its module when it is collected, and an
    unload invalidates the recording (pytorch/pytorch#199117). ``freeze_gc``
    exempts only the objects that exist before the first recording; SGLang 1.0
    pauses the collector there as well (sgl-project/sglang#49263).
    """

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        with original_scope():
            yield
    finally:
        if was_enabled:
            gc.enable()


def apply_triton_kernel_retention_patch() -> None:
    """Install the capture guards without modifying the SGLang source tree.

    Decode and prefill runners import ``freeze_gc`` by value. Patch their local
    aliases when already loaded; runners imported later receive the patched
    symbol from ``base_cuda_graph_runner``.
    """

    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    from sglang.srt.model_executor.runner import base_cuda_graph_runner
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    freeze_gc = _wrap_freeze_gc(base_cuda_graph_runner.freeze_gc)
    base_cuda_graph_runner.freeze_gc = freeze_gc
    for module_name in (
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner",
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
    ):
        module = sys.modules.get(module_name)
        if module is not None:
            module.freeze_gc = freeze_gc

    # SGLang applies the hook once its plugins are loaded, also in the modules
    # that imported the scope by name.
    HookRegistry.register(
        "sglang.srt.model_executor.runner_utils.pool.graph_pool_capture_scope",
        _pause_gc_while_recording,
        HookType.AROUND,
    )

    _PATCH_APPLIED = True
