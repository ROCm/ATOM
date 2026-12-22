# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Compile-once FlyDSL launches of the qwen4_exp kernels (`hc_mfma`, `sp_sdma`)."""


class CompiledLaunches:
    """Calls FlyDSL ``flyc.jit`` launchers through ``flyc.compile`` handles.

    A plain call of a launcher re-traces its Python kernel body into IR every
    time, even when the binary is cached (~20-25 ms a launcher on MI355X); a
    handle takes only the new arguments (pointers, sizes, the stream) and
    launches. One handle per ``key``: the launcher with whatever else its
    compiled code depends on (the device), as long as the arguments only
    change values. FlyDSL is imported on the first launch, so a module that
    holds one imports nothing until it launches.
    """

    def __init__(self) -> None:
        self._handles: dict = {}

    def __call__(self, key, launch, *args) -> None:
        handle = self._handles.get(key)
        if handle is None:
            import flydsl.compiler as flyc

            # flyc.compile also runs the launcher once; that run is this call.
            self._handles[key] = flyc.compile(launch, *args)
        else:
            handle(*args)
