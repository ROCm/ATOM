# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``cap_worker_threads``: a GPU worker of a multi-worker deployment runs ATen
on 4 intra-op threads unless ``OMP_NUM_THREADS`` chooses, and never on more
threads than torch already gives it."""

import pytest

from atom.utils import numa_utils


@pytest.fixture
def threads(monkeypatch):
    """torch's intra-op thread count, starting at a 118-core node's default."""
    state = {"n": 118}
    monkeypatch.setattr(numa_utils.torch, "get_num_threads", lambda: state["n"])
    monkeypatch.setattr(
        numa_utils.torch, "set_num_threads", lambda n: state.update(n=n)
    )
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    return state


def test_a_multi_worker_deployment_caps_at_four(threads):
    numa_utils.cap_worker_threads(8)
    assert threads["n"] == numa_utils.WORKER_INTRA_OP_THREADS == 4


def test_omp_num_threads_chooses(threads, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    numa_utils.cap_worker_threads(8)
    assert threads["n"] == 118


def test_a_lone_worker_keeps_its_threads(threads):
    numa_utils.cap_worker_threads(1)
    assert threads["n"] == 118


def test_fewer_threads_are_not_raised(threads):
    threads["n"] = 2
    numa_utils.cap_worker_threads(8)
    assert threads["n"] == 2
