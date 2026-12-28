# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import gc
import sys
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from atom.plugin.sglang.patches import triton_kernel_retention_patch as retention


def _package(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []
    return module


def test_apply_patch_updates_base_and_loaded_runner_aliases():
    @contextmanager
    def original_freeze_gc(enable_cudagraph_gc):
        yield

    base_module = SimpleNamespace(freeze_gc=original_freeze_gc)
    decode_module = SimpleNamespace(freeze_gc=original_freeze_gc)
    prefill_module = SimpleNamespace(freeze_gc=original_freeze_gc)
    runner_package = _package("sglang.srt.model_executor.runner")
    runner_package.base_cuda_graph_runner = base_module
    hook_registry = SimpleNamespace(
        HookRegistry=Mock(), HookType=SimpleNamespace(AROUND="around")
    )

    fake_modules = {
        "sglang": _package("sglang"),
        "sglang.srt": _package("sglang.srt"),
        "sglang.srt.model_executor": _package("sglang.srt.model_executor"),
        "sglang.srt.model_executor.runner": runner_package,
        "sglang.srt.model_executor.runner.decode_cuda_graph_runner": decode_module,
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner": prefill_module,
        "sglang.srt.plugins": _package("sglang.srt.plugins"),
        "sglang.srt.plugins.hook_registry": hook_registry,
    }

    retention._PATCH_APPLIED = False
    with patch.dict(sys.modules, fake_modules):
        retention.apply_triton_kernel_retention_patch()

    assert base_module.freeze_gc is decode_module.freeze_gc
    assert base_module.freeze_gc is prefill_module.freeze_gc
    assert base_module.freeze_gc is not original_freeze_gc
    hook_registry.HookRegistry.register.assert_called_once_with(
        "sglang.srt.model_executor.runner_utils.pool.graph_pool_capture_scope",
        retention._pause_gc_while_recording,
        "around",
    )


def test_no_finalizer_runs_while_a_graph_is_recorded():
    finalized = []

    class Kernel:
        def __del__(self):
            finalized.append(True)

    with retention._pause_gc_while_recording(nullcontext):
        kernel = Kernel()
        kernel.cycle = kernel  # only the garbage collector frees it
        del kernel
        junk = [[] for _ in range(100_000)]  # far past the collector's threshold
        assert finalized == []
    del junk
    gc.collect()
    assert finalized == [True]


@pytest.mark.parametrize("enabled", [True, False])
def test_failed_recording_restores_the_collector(enabled):
    events = []  # what ran, and whether the collector was on

    @contextmanager
    def original_scope():
        events.append(("enter", gc.isenabled()))
        try:
            yield
        finally:
            events.append(("exit", gc.isenabled()))

    was_enabled = gc.isenabled()
    (gc.enable if enabled else gc.disable)()
    try:
        with (
            pytest.raises(RuntimeError, match="recording failed"),
            retention._pause_gc_while_recording(original_scope),
        ):
            events.append(("body", gc.isenabled()))
            raise RuntimeError("recording failed")
        assert gc.isenabled() is enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()
    assert events == [("enter", False), ("body", False), ("exit", False)]


def test_capture_guard_retains_kernel_and_restores_destructor():
    destructor_calls = []

    class CompiledKernel:
        def __del__(self):
            destructor_calls.append(self)

    compiler_module = ModuleType("triton.compiler.compiler")
    compiler_module.CompiledKernel = CompiledKernel
    fake_modules = {
        "triton": _package("triton"),
        "triton.compiler": _package("triton.compiler"),
        "triton.compiler.compiler": compiler_module,
    }
    original_destructor = CompiledKernel.__del__
    kernel = CompiledKernel()
    retention._CAPTURED_GRAPH_TRITON_KERNELS.clear()

    with patch.dict(sys.modules, fake_modules), retention.retain_triton_kernels():
        CompiledKernel.__del__(kernel)

    assert retention._CAPTURED_GRAPH_TRITON_KERNELS == [kernel]
    assert destructor_calls == []
    assert CompiledKernel.__del__ is original_destructor


def test_freeze_gc_wrapper_preserves_original_policy():
    events = []

    @contextmanager
    def original_freeze_gc(enable_cudagraph_gc):
        events.append(("original_enter", enable_cudagraph_gc))
        yield
        events.append(("original_exit", enable_cudagraph_gc))

    @contextmanager
    def retain_triton_kernels():
        events.append(("retention_enter", None))
        yield
        events.append(("retention_exit", None))

    wrapped_freeze_gc = retention._wrap_freeze_gc(original_freeze_gc)
    with (
        patch.object(retention, "retain_triton_kernels", retain_triton_kernels),
        wrapped_freeze_gc(enable_cudagraph_gc=False),
    ):
        events.append(("body", None))

    assert events == [
        ("original_enter", False),
        ("retention_enter", None),
        ("body", None),
        ("retention_exit", None),
        ("original_exit", False),
    ]
