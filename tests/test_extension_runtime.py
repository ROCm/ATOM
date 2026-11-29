# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The runtime facade a plugin's kernels bind to: contract tests.

These pin what a plugin may rely on, against ATOM's real forward context, so that
a refactor of it fails here, in ATOM's CI, and not in a plugin.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.extensions import runtime


@pytest.fixture(scope="module", autouse=True)
def kernel_imports():
    with atom_without_aiter():
        yield


@pytest.fixture
def fc(monkeypatch):
    """The real forward context module with a settable current context."""
    from atom.utils import forward_context as module

    def set_context(**overrides):
        context = module.Context(
            torch.zeros(1, dtype=torch.long),
            **{
                k: overrides.pop(k)
                for k in list(overrides)
                if k in module.Context.__init__.__code__.co_varnames
            },
        )
        forward = module.ForwardContext(context=context, **overrides)
        monkeypatch.setattr(module, "_forward_context", forward)
        return forward

    monkeypatch.setattr(module, "_forward_context", None)
    module._forward_context_local.ctx = None
    return SimpleNamespace(module=module, set=set_context)


# -- the surface --------------------------------------------------------------------


def test_every_function_the_contract_names_exists():
    for name in runtime.FUNCTIONS:
        assert callable(getattr(runtime, name)), name
    assert runtime.capabilities() == {
        "contract": runtime.CONTRACT_VERSION,
        "functions": list(runtime.FUNCTIONS),
    }
    runtime.require("is_capturing", "dp_rows")
    with pytest.raises(runtime.ExtensionUnavailable, match="no_such"):
        runtime.require("no_such")
    with pytest.raises(runtime.ExtensionUnavailable, match="contract>=99"):
        runtime.require("is_capturing", contract=99)


def test_importing_the_facade_imports_neither_torch_nor_aiter():
    import subprocess

    code = (
        "import sys, atom.extensions.runtime;"
        "print(','.join(m for m in ('torch','aiter') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == ""


# -- the step and the graph being recorded ------------------------------------------


def test_outside_a_forward_nothing_is_captured_and_all_rows_are_real(monkeypatch, fc):
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
    assert runtime.is_capturing() is False
    assert runtime.capture_rows() is None
    assert runtime.valid_rows(8) is None
    assert runtime.dp_rows() is None
    assert runtime.graph_single_stream() is False


def test_the_capture_loop_is_capturing_with_the_bucket_being_recorded(monkeypatch, fc):
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
    fc.set(running_tokens=24, in_hipgraph=True)
    assert runtime.is_capturing() is True
    assert runtime.capture_rows() == 24
    fc.set(running_tokens=24, in_hipgraph=False)  # a replay, or an eager step
    assert runtime.is_capturing() is False
    assert runtime.capture_rows() is None


def test_another_stream_capture_counts_as_capturing(monkeypatch, fc):
    fc.set(running_tokens=8)
    monkeypatch.setattr(runtime, "_stream_capturing", lambda: True)
    assert runtime.is_capturing() is True
    assert runtime.capture_rows() == 8


def test_valid_rows_is_the_pass_count_only_for_the_whole_pass(monkeypatch, fc):
    count = torch.tensor([5], dtype=torch.int32)
    fc.set(running_tokens=8, scheduled_tokens_gpu=count)
    assert runtime.valid_rows(8) is count  # read in place: the replay sees its own
    assert runtime.valid_rows(4) is None  # a subset runs every row
    fc.set(running_tokens=8)
    assert runtime.valid_rows(8) is None  # no count published


def test_dp_rows_are_the_context_s_not_the_local_shape(fc):
    fc.set(
        running_tokens=16,
        running_tokens_across_dp=(16, 8, 24, 16),
        running_tokens_are_unified=False,
    )
    assert runtime.dp_rows() == runtime.DpRows(16, (16, 8, 24, 16), False)
    fc.set(running_tokens=8)
    assert runtime.dp_rows() == runtime.DpRows(8, None, True)


def test_graph_single_stream_follows_atoms_side_stream_switch(monkeypatch, fc):
    from atom.utils import envs

    monkeypatch.setattr(runtime, "_stream_capturing", lambda: False)
    fc.set(in_hipgraph=True)
    monkeypatch.setattr(envs, "ATOM_GRAPH_SIDE_STREAMS", True, raising=False)
    assert runtime.graph_single_stream() is False  # the graph may fork
    monkeypatch.setattr(envs, "ATOM_GRAPH_SIDE_STREAMS", False, raising=False)
    assert runtime.graph_single_stream() is True  # one stream: the queue budget
    fc.set(in_hipgraph=False)
    assert runtime.graph_single_stream() is False  # not recording


# -- groups ------------------------------------------------------------------------


@pytest.fixture
def parallel_state(monkeypatch):
    module = ModuleType("aiter.dist.parallel_state")
    groups = {
        n: SimpleNamespace(name=n, device_communicator=SimpleNamespace(ca_comm=n))
        for n in ("tp", "dp", "pcp", "ep")
    }
    module.get_tp_group = lambda: groups["tp"]
    module.get_dp_group = lambda: groups["dp"]
    module.get_pcp_group = lambda: groups["pcp"]

    def get_ep_group():
        assert groups.get("ep") is not None, "not initialized"
        return groups["ep"]

    module.get_ep_group = get_ep_group
    for name in ("aiter", "aiter.dist"):
        monkeypatch.setitem(
            sys.modules, name, sys.modules.get(name) or ModuleType(name)
        )
    monkeypatch.setitem(sys.modules, "aiter.dist.parallel_state", module)
    return groups


def test_the_group_accessors_return_aiters_coordinators(parallel_state):
    assert runtime.tp_group() is parallel_state["tp"]
    assert runtime.dp_group() is parallel_state["dp"]
    assert runtime.pcp_group() is parallel_state["pcp"]
    assert runtime.ep_group() is parallel_state["ep"]
    parallel_state["ep"] = None
    assert runtime.ep_group() is None  # no expert parallelism


def test_custom_comm_is_the_groups_ca_comm_or_none():
    group = SimpleNamespace(device_communicator=SimpleNamespace(ca_comm="ca"))
    assert runtime.custom_comm(group) == "ca"
    assert runtime.custom_comm(SimpleNamespace(device_communicator=object())) is None
    assert runtime.custom_comm(object()) is None


# -- graphs ------------------------------------------------------------------------


def test_release_and_recapture_drive_the_runners_graph_methods(monkeypatch):
    released = []
    memory = ModuleType("atom.rollout.memory_manager")
    memory.release_cudagraphs = released.append
    monkeypatch.setitem(sys.modules, "atom.rollout.memory_manager", memory)
    runner = SimpleNamespace(
        enforce_eager=False,
        _graphs_released_for_sleep=True,
        _graphs_backup_keys=[1],
        captures=0,
    )
    runner.capture_cudagraph = lambda: setattr(runner, "captures", runner.captures + 1)
    runtime.release_graphs(runner)
    assert released == [runner]
    assert runtime.recapture_graphs(runner) is True
    assert runner.captures == 1 and runner._graphs_released_for_sleep is False
    assert not hasattr(runner, "_graphs_backup_keys")
    runner.enforce_eager = True
    assert runtime.recapture_graphs(runner) is False and runner.captures == 1


def test_a_failed_recapture_raises_and_does_not_fall_back_to_eager():
    runner = SimpleNamespace(enforce_eager=False)

    def fail():
        raise RuntimeError("out of memory")

    runner.capture_cudagraph = fail
    with pytest.raises(RuntimeError, match="out of memory"):
        runtime.recapture_graphs(runner)
    assert runner.enforce_eager is False
