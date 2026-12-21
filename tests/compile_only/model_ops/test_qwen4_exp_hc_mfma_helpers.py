# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The qwen4_exp MFMA hyper-connection mix (`hc_mfma`) builds from the shared
FlyDSL helpers, and its compile-once handles compile each key once: no GPU."""

import importlib.util


def test_the_kernels_use_the_shared_flydsl_helpers():
    """No copy of `atom.mono.device.ops`: the kernels import its helpers."""
    from atom.model_ops.qwen4_exp.ops import hc_mfma
    from atom.mono.device import ops

    for name in ("CM_DEV", "hw_exp2", "hw_rcp", "hw_rsq", "kernel_symbol"):
        assert getattr(hc_mfma, name) is getattr(ops, name)
    for name in ("launcher", "mfma_bf16", "rsrc", "xred"):
        assert getattr(hc_mfma, name) is getattr(ops, name)
    assert importlib.util.find_spec("atom.model_ops.qwen4_exp.ops.hc_mfma_ops") is None


def test_compiled_launches_compile_each_key_once(monkeypatch):
    """The compile-once handles `hc_mfma` and `sp_sdma` share."""
    import flydsl.compiler as flyc

    from atom.model_ops.qwen4_exp.flydsl_handles import CompiledLaunches

    log = []

    def compile_(launch, *args):
        log.append(("compile", launch, args))
        return lambda *a: log.append(("handle", launch, a))

    monkeypatch.setattr(flyc, "compile", compile_)
    launches = CompiledLaunches()
    launches(("a", 0), "a", 1, 2)
    launches(("a", 0), "a", 3, 4)
    launches(("a", 1), "a", 5, 6)
    assert log == [
        ("compile", "a", (1, 2)),
        ("handle", "a", (3, 4)),
        ("compile", "a", (5, 6)),
    ]
