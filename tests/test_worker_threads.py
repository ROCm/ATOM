# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``cap_worker_threads``: a model-runner worker runs ATen on 4 intra-op
threads unless the launcher set a thread count, and never on more threads than
torch already gives it."""

import pytest
from aiter_stub import stubbed_aiter

import atom.utils
from atom.utils import numa_utils

with stubbed_aiter():
    from atom.model_engine import async_proc


@pytest.fixture
def threads(monkeypatch):
    """torch's intra-op thread count, starting at a 118-core node's default."""
    state = {"n": 118}
    monkeypatch.setattr(numa_utils.torch, "get_num_threads", lambda: state["n"])
    monkeypatch.setattr(
        numa_utils.torch, "set_num_threads", lambda n: state.update(n=n)
    )
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    return state


def test_a_worker_caps_at_four(threads):
    numa_utils.cap_worker_threads()
    assert threads["n"] == numa_utils.WORKER_INTRA_OP_THREADS == 4


@pytest.mark.parametrize("value", ["16", "+16", " 16 ", "16,2"])
@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_a_launcher_thread_count_chooses(threads, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    numa_utils.cap_worker_threads()
    assert threads["n"] == 118


@pytest.mark.parametrize(
    "value", ["", "abc", "0", "-2", "\u00b2", "1_6", "\uff11\uff16", "0x10"]
)
def test_an_invalid_thread_count_still_caps(threads, monkeypatch, value):
    """OpenMP ignores these and torch takes its full default, so the cap
    applies."""
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    numa_utils.cap_worker_threads()
    assert threads["n"] == 4


def test_fewer_threads_are_not_raised(threads):
    threads["n"] = 2
    numa_utils.cap_worker_threads()
    assert threads["n"] == 2


def test_worker_start_caps_its_threads(monkeypatch):
    """A model-runner worker calls the cap at start, before it builds anything
    (the rest of `AsyncIOProc.__init__` is cut off here)."""

    class Stop(Exception):
        pass

    seen = []

    def cap():
        seen.append("cap")
        raise Stop

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: True)
    for name in (
        "worker_process_name",
        "set_process_title",
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "local_device_index",
        "numa_bind_to_node",
    ):
        monkeypatch.setattr(async_proc, name, lambda *a, **k: None)
    monkeypatch.setattr(async_proc, "cap_worker_threads", cap)
    with pytest.raises(Stop):
        async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", 0, None, None, object(), rpc_output_addr="ipc://x"
        )
    assert seen == ["cap"]
