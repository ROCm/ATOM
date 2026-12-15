# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The gfx1250 DeepSeek-V4.1 step kernel's FlyDSL modules on the CPU (no GPU; skipped without FlyDSL): the pointer
tables' ABI the kernel reads in wide runs at its entry, and the step kernel traced compile-only on several threads
at once."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("flydsl")

from atom.models.deepseek_v41.mono.gfx1250 import config
from atom.models.deepseek_v41.mono.gfx1250.kernels import device as hx
from atom.models.deepseek_v41.mono.gfx1250.kernels import draft_ctx as CX
from atom.models.deepseek_v41.mono.gfx1250.kernels import step
from atom.models.deepseek_v41.mono.gfx1250.kernels import tail as ST
from atom.mono.runtime.compile import compile_only


def _offset(table, names):
    """The byte offset of ``names`` in ``table`` (8 B an entry), which they must fill contiguously."""
    first = table.index(names[0])
    assert table[first : first + len(names)] == list(names)
    return 8 * first


def test_the_entry_read_pointer_runs_lead_their_tables():
    """The pointer groups the step kernel reads at its entry in wide runs are contiguous runs of their table's ABI,
    at fixed byte offsets; every name of a table once."""
    assert _offset(ST.TPTRS, ST.SAMPLE_PTRS) == 0 and len(ST.SAMPLE_PTRS) == 14
    assert _offset(ST.TPTRS, ST.DRAFT_HEAD_PTRS) == 112
    assert _offset(CX.CTPTRS, CX.CTX_TABLE_RUN) == 0 and len(CX.CTX_TABLE_RUN) == 24
    assert set(CX.CTX_STAGE_PTRS) <= set(CX.CTX_TABLE_RUN)
    for table in (ST.TPTRS, CX.CTPTRS):
        assert len(set(table)) == len(table)


def test_the_step_kernel_traces_on_several_threads_at_once(monkeypatch):
    """Four ranks' target kernels traced at once on four threads, compile-only for gfx1250 (``ARCH`` and FlyDSL's own
    ``FLYDSL_GPU_ARCH``, which it reads in place of the device: the host's GPU is not a gfx1250): every trace counts
    its poll timeouts through its own kernel's counter, and no IR value of one trace reaches another (a module-level
    counter pointer failed this: 'operand from a different MLIRContext', or an LLVM abort).
    """
    monkeypatch.setenv("ARCH", "gfx1250")
    monkeypatch.setenv("FLYDSL_GPU_ARCH", "gfx1250")
    seen = {}
    counter = hx._counter

    def traced_counter():  # each thread's view of the counter while its trace emits the timeout checks
        ptr = counter()
        seen.setdefault(threading.get_ident(), set()).add(ptr is not None)
        return ptr

    monkeypatch.setattr(hx, "_counter", traced_counter)

    def build(rank):
        launcher = step.build(
            6, rank, ("target", 6) in config.SCALE_COPY_BUILDS, part="target", trd=5
        )[0]
        launcher(0, 0, 0, 0, 0, 0, 1.0, 0, 0)

    # one scope for every thread: scoped_env is for one thread at a time
    with compile_only(), ThreadPoolExecutor(max_workers=4) as pool:
        builds = {rank: pool.submit(build, rank) for rank in range(4)}
        errors = {rank: f.exception() for rank, f in builds.items() if f.exception()}
    assert not errors, errors
    assert len(seen) == 4 and all(v == {True} for v in seen.values()), seen
    assert (
        hx._counter() is None
    )  # cleared at the end of this thread's traces (none ran here)
