# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 single-launch decode step against the stack: the
gfx950 mono dispatch (which needs aiter) routing to it, and its step kernel
traced compile-only through FlyDSL. Which deployments and steps it takes, and
its kernel's per-step arithmetic, are checked on the CPU in
tests/test_deepseek_v41_gfx1250.py; the served deployment (`atom_config`) and
the gate stand-down both modules' `cpu` fixtures apply are in
tests/deepseek_v41_gfx1250_deployment.py.
"""

import threading

import pytest
from deepseek_v41_gfx1250_deployment import atom_config, stand_down_device_gate

from atom.models.deepseek_v41.mono import dispatch as mono_dispatch
from atom.models.deepseek_v41.mono import gfx1250
from atom.models.deepseek_v41.mono.gfx1250 import dispatch


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    stand_down_device_gate(monkeypatch)


def test_mono_dispatch_routes_to_the_single_launch_when_enabled(monkeypatch):
    monkeypatch.setattr(gfx1250, "enabled", lambda: True)
    seen = {}

    def install(model, cfg, drafter):
        seen["args"] = (model, cfg, drafter)
        return "single"

    monkeypatch.setattr(dispatch, "install_single_step", install)
    cfg = atom_config()
    assert mono_dispatch.install_mono_decode("m", cfg, "d", metadata_builder=None) == (
        "single"
    )
    assert seen["args"] == ("m", cfg, "d")


def test_the_step_kernel_traces_on_several_threads_at_once(monkeypatch):
    """Four ranks' target kernels traced at once on four threads, compile-only for gfx1250 (``ARCH`` and FlyDSL's own
    ``FLYDSL_GPU_ARCH``, which it reads in place of the device: the host's GPU is not a gfx1250): every trace counts
    its poll timeouts through its own kernel's counter, and no IR value of one trace reaches another (a module-level
    counter pointer failed this: 'operand from a different MLIRContext', or an LLVM abort).
    """
    monkeypatch.setenv("ARCH", "gfx1250")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
    from atom.models.deepseek_v41.mono.gfx1250.kernels import step
    from atom.mono.runtime.compile import compile_only

    seen, errors = {}, {}
    counter = hx._counter

    def traced_counter():  # each thread's view of the counter while its trace emits the timeout checks
        ptr = counter()
        seen.setdefault(threading.get_ident(), set()).add(ptr is not None)
        return ptr

    monkeypatch.setattr(hx, "_counter", traced_counter)

    def build(rank):
        try:
            launcher = step.build(6, rank, part="target", trd=5)[0]
            launcher(0, 0, 0, 0, 0, 0, 1.0, 0, 0)
        except Exception as error:  # noqa: BLE001 - reported below, per rank
            errors[rank] = error

    threads = [threading.Thread(target=build, args=(rank,)) for rank in range(4)]
    # one scope for every thread: scoped_env is for one thread at a time
    with compile_only():
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not errors, errors
    assert len(seen) == 4 and all(v == {True} for v in seen.values()), seen
    assert (
        hx._counter() is None
    )  # cleared at the end of this thread's traces (none ran here)
