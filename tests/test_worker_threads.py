# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``cap_worker_threads``: a GPU worker of a multi-worker deployment runs ATen
on 4 intra-op threads unless the launcher set a thread count, and never on
more threads than torch already gives it."""

import logging
from types import SimpleNamespace

import pytest
from aiter_stub import stubbed_aiter

import atom.utils
from atom.utils import numa_utils

with stubbed_aiter():
    from atom.model_engine import async_proc


def _config(tp=1, pcp=1, pp=1, dp=1, rapidserve=False):
    return SimpleNamespace(
        tp_world_size=tp,
        pcp_group_size=pcp,
        pipeline_parallel_size=pp,
        parallel_config=SimpleNamespace(data_parallel_size=dp),
        enable_rapidserve=rapidserve,
    )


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
    monkeypatch.delenv("ATOM_WORKER_TORCH_THREADS", raising=False)
    return state


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(_config(tp=8), id="TP8"),
        pytest.param(_config(tp=2), id="TP2"),
        pytest.param(_config(dp=8), id="DP8 (DP attention's layout)"),
        pytest.param(_config(pcp=2), id="PCP2"),
        pytest.param(_config(pp=2), id="PP2"),
        pytest.param(
            _config(rapidserve=True), id="RapidServe TP1 (prefill + decode workers)"
        ),
    ],
)
def test_a_multi_worker_deployment_caps_at_four(threads, config):
    numa_utils.cap_worker_threads(config)
    assert threads["n"] == numa_utils.WORKER_INTRA_OP_THREADS == 4


@pytest.mark.parametrize("value", ["16", "+16", " 16 ", "16,2"])
@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_a_launcher_thread_count_chooses(threads, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 118


@pytest.mark.parametrize(
    "value", ["", "abc", "0", "-2", "\u00b2", "1_6", "\uff11\uff16", "0x10"]
)
def test_an_invalid_thread_count_still_caps(threads, monkeypatch, value):
    """OpenMP ignores these and torch takes its full default, so the cap
    applies."""
    monkeypatch.setenv("OMP_NUM_THREADS", value)
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 4


def test_a_lone_worker_keeps_its_threads(threads):
    numa_utils.cap_worker_threads(_config())
    assert threads["n"] == 118


def test_fewer_threads_are_not_raised(threads):
    threads["n"] = 2
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 2


# -- ATOM_WORKER_TORCH_THREADS: the workers' own count --


@pytest.mark.parametrize(
    ("config", "value", "expected"),
    [
        pytest.param(_config(tp=8), "8", 8, id="above the cap"),
        pytest.param(_config(pp=2), "1", 1, id="below the cap (PP2, the P layout)"),
        pytest.param(_config(), "2", 2, id="a lone worker"),
        pytest.param(_config(), " 3 ", 3, id="stripped"),
    ],
)
def test_the_worker_count_sets_torch_threads(
    threads, monkeypatch, config, value, expected
):
    monkeypatch.setenv("ATOM_WORKER_TORCH_THREADS", value)
    numa_utils.cap_worker_threads(config)
    assert threads["n"] == expected


@pytest.mark.parametrize("name", ["OMP_NUM_THREADS", "MKL_NUM_THREADS"])
def test_the_worker_count_wins_over_a_launcher_count(threads, monkeypatch, name):
    """OMP_NUM_THREADS reaches every process of the server; the worker count
    reaches the model runners only, so it is the more specific of the two."""
    monkeypatch.setenv(name, "16")
    monkeypatch.setenv("ATOM_WORKER_TORCH_THREADS", "2")
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 2


@pytest.mark.parametrize("value", ["", "0"])
def test_an_unset_worker_count_leaves_it_to_the_cap(threads, monkeypatch, value):
    monkeypatch.setenv("ATOM_WORKER_TORCH_THREADS", value)
    numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 4
    threads["n"] = 118
    numa_utils.cap_worker_threads(_config())
    assert threads["n"] == 118


@pytest.mark.parametrize("value", ["-2", "abc", "1.5", "00"])
def test_a_bad_worker_count_is_logged_and_the_cap_applies(
    threads, monkeypatch, caplog, value
):
    monkeypatch.setenv("ATOM_WORKER_TORCH_THREADS", value)
    with caplog.at_level(logging.WARNING, logger="atom"):
        numa_utils.cap_worker_threads(_config(tp=8))
    assert threads["n"] == 4
    assert "ATOM_WORKER_TORCH_THREADS" in caplog.text


def test_the_worker_count_reaches_real_torch(monkeypatch):
    """Unpatched torch: the count is what `torch.get_num_threads` reads back."""
    import torch

    before = torch.get_num_threads()
    monkeypatch.setenv("ATOM_WORKER_TORCH_THREADS", "1")
    try:
        numa_utils.cap_worker_threads(_config())
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(before)


def test_worker_start_caps_its_threads(monkeypatch):
    """A model-runner worker hands its config to the cap at start, before it
    builds anything (the rest of `AsyncIOProc.__init__` is cut off here)."""

    class Stop(Exception):
        pass

    seen = []

    def cap(config):
        seen.append(config)
        raise Stop

    monkeypatch.setattr(atom.utils, "enable_orphan_reaping", lambda: True)
    for name in (
        "worker_process_name",
        "set_process_title",
        "tune_gc",
        "maybe_attach_gc_debug_callback",
        "install_gc_pause_metrics",
        "local_device_index",
        "numa_bind_to_node",
    ):
        monkeypatch.setattr(async_proc, name, lambda *a, **k: None)
    monkeypatch.setattr(async_proc, "cap_worker_threads", cap)
    config = _config(tp=8)
    with pytest.raises(Stop):
        async_proc.AsyncIOProc(
            "w", None, 0, "x.Runner", 0, None, None, config, rpc_output_addr="ipc://x"
        )
    assert seen == [config]
