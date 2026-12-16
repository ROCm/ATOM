# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GLM-5.2 mono: the fused indexer's context-parallel switch reaches the kernel.

The load-bearing half of "with the switch off, nothing changes" (see
tests/models/glm52/test_indexer_cp_switch.py, which pins the refusals and the
compile-time layout): a dropped parameter on the way from the runner to
``Glm5TP4MonoKernel`` leaves the switch inert.
"""


def test_runner_passes_the_switch_through_to_the_kernel():
    """``_GlmFusedLayerOp`` must take ``indexer_cp`` and forward it.

    Checked on the signatures rather than by building: a build needs four
    GPUs. What this catches is the parameter being dropped on the way from the
    runner to ``Glm5TP4MonoKernel`` -- which would leave the switch inert and
    the refusals describing a build that never happens.
    """
    import inspect

    # the kernel module compiles through FlyDSL at import, and the runner
    # imports the AITER runtime unconditionally
    from atom.models.glm52.mono.kernels.op import Glm5MonoKernel
    from atom.models.glm52.mono.kernels.tp4_op import Glm5TP4MonoKernel
    from atom.models.glm52.mono.runner import _GlmFusedLayerOp

    assert "indexer_cp" in inspect.signature(_GlmFusedLayerOp.__init__).parameters
    # Off by default on both kernel entry points, so a caller that does not
    # pass it gets the pre-switch build.
    for cls in (Glm5MonoKernel, Glm5TP4MonoKernel):
        assert inspect.signature(cls.__init__).parameters["indexer_cp"].default is False
    # The TP4 shim keeps it keyword-only. That matters because ATOM passes the
    # first eleven arguments of Glm5MonoKernel positionally through the shim's
    # super() call, and `indexer_cp` is the eleventh -- a caller that handed
    # the shim a positional in that slot would be setting `timeline`.
    tp4 = inspect.signature(Glm5TP4MonoKernel.__init__).parameters["indexer_cp"]
    assert tp4.kind is inspect.Parameter.KEYWORD_ONLY
