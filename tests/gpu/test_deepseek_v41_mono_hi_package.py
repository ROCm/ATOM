# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono hi runtime (``atom/models/deepseek_v41/mono/hi``) on the GPU: a launch's compiled-function reuse.
The hook and its entry modules' imports, the served schedules and a dual-copy program's scratch, which need no GPU,
are in tests/compile_only/test_deepseek_v41_mono_hi_package.py; the source checks (no engine import, no old project
name) are in tests/test_deepseek_v41_mono_hi_package.py.
"""

import pytest


@pytest.mark.arch("gfx950")  # an MI355X program
def test_a_launch_does_not_trace_the_program_again(monkeypatch):
    """After the first launch, ``MonoKernel.launch`` calls the compiled function: later launches trace nothing and
    still pass their own ``layer``. The program's one task stores its launch's tag
    (``step * LAYER_SLOTS + layer + 1``)."""
    import torch
    from flydsl.compiler.kernel_function import KernelFunction

    from atom.models.deepseek_v41.mono.hi.device.gfx950 import buffer_ops as bo
    from atom.models.deepseek_v41.mono.hi.device.gfx950.ops import rsrc
    from atom.models.deepseek_v41.mono.hi.plan.program import (
        Program,
        Scenario,
        Stage,
    )
    from atom.models.deepseek_v41.mono.hi.runtime.kernel import MonoKernel

    def store_tag(k, t):
        bo.buffer_store(k.tag, rsrc(k.args["out"]), 0)

    stage = Stage("tag", 1, store_tag, args=("out",), base=0)
    kernel = MonoKernel(Program("launch_tag", Scenario(1, 1), [stage]))
    bufs, out = kernel.buffers(), torch.zeros(1, dtype=torch.int32, device="cuda")
    table = kernel.table({"out": out})
    kernel.launch(table, bufs)
    torch.cuda.synchronize()
    assert out.item() == 1
    emitted = []
    emit = KernelFunction._emit_kernel
    monkeypatch.setattr(
        KernelFunction,
        "_emit_kernel",
        lambda *a, **k: emitted.append(1) or emit(*a, **k),
    )
    for layer in (1, 2):
        kernel.launch(table, bufs, layer=layer)
        torch.cuda.synchronize()
        assert out.item() == layer + 1
    assert not emitted
