# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a sleep / wake that recaptures the CUDA graphs used to leave behind each
time: torch's BLAS workspaces, the state kept for a fresh capture stream,
RCCL's MSCCL collectives recorded into the graphs, and custom all-reduce's
graph buffers left open over IPC."""

import os
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from atom.process_env import setup_rollout_runner_msccl
from atom.rollout import memory_manager


def _runner_modules():
    try:
        from atom.model_engine import model_runner
        from atom.rollout import model_runner_ext
    except ImportError as e:  # pragma: no cover - environment, not the code
        from import_guard import skip_if_dependency_missing

        skip_if_dependency_missing(e, "the model runner imports AITER")
    return model_runner, model_runner_ext


class _Graphs:
    def __init__(self, keys):
        self._keys = list(keys)

    def keys(self):
        return self._keys

    def release_graphs(self):
        self._keys = []


def _runner(keys):
    return SimpleNamespace(enforce_eager=False, req_graph=_Graphs(keys), label="test")


@pytest.fixture
def cleared(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch._C, "_cuda_clearCublasWorkspaces", lambda: calls.append(1), raising=False
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(memory_manager, "release_registered_graphs", lambda: 0)
    monkeypatch.setattr(memory_manager, "_tp_device_communicator", lambda: None)
    monkeypatch.setattr(memory_manager, "guards_recaptures", lambda config: True)
    return calls


def _hf(model_type):
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


@pytest.mark.parametrize(
    "config, guarded",
    [
        pytest.param(_hf("deepseek_v41"), True, id="deepseek-v4.1"),
        pytest.param(_hf("llama"), False, id="other-model"),
        pytest.param(
            SimpleNamespace(
                hf_config=SimpleNamespace(model_type="llama"), sleep_keeps_kv_cache=True
            ),
            True,
            id="co-located-sleep-switch",
        ),
        pytest.param(None, False, id="no-config"),
    ],
)
def test_only_deepseek_v41_rollouts_guard_their_recaptures(config, guarded):
    assert memory_manager.guards_recaptures(config) is guarded


def test_another_models_release_leaves_workspaces_and_custom_allreduce(
    monkeypatch, cleared
):
    monkeypatch.setattr(memory_manager, "guards_recaptures", lambda config: False)
    old = _CustomAllreduce("cpu group", "cuda:3")
    comm = _communicator(monkeypatch, old)
    memory_manager.release_cudagraphs(_runner([(1, 1)]))
    assert cleared == []
    assert comm.ca_comm is old and not old.closed


def test_releasing_the_graphs_frees_torchs_blas_workspaces(cleared):
    memory_manager.release_cudagraphs(_runner([(1, 1)]))
    assert cleared == [1]


def test_nothing_released_leaves_the_workspaces_alone(cleared):
    memory_manager.release_cudagraphs(_runner([]))
    assert cleared == []


class _CustomAllreduce:
    enable_register_for_capturing = True

    def __init__(self, group, device, disabled=False):
        self.group, self.device, self.disabled = group, device, disabled
        self.closed = False

    def close(self):
        self.closed = True


def _communicator(monkeypatch, ca):
    comm = SimpleNamespace(cpu_group="cpu group", device="cuda:3", ca_comm=ca)
    monkeypatch.setattr(memory_manager, "_tp_device_communicator", lambda: comm)
    return comm


@pytest.mark.parametrize("released", [True, False])
def test_custom_allreduce_gives_back_its_graph_buffers(monkeypatch, cleared, released):
    calls = []
    ca = _CustomAllreduce("cpu group", "cuda:3")
    ca.release_graph_buffers = lambda: calls.append(1)
    comm = _communicator(monkeypatch, ca)
    memory_manager.release_cudagraphs(_runner([(1, 1)] if released else []))
    assert calls == ([1] if released else [])
    assert comm.ca_comm is ca and not ca.closed


def test_an_aiter_without_the_release_rebuilds_custom_allreduce(monkeypatch, cleared):
    old = _CustomAllreduce("cpu group", "cuda:3")
    comm = _communicator(monkeypatch, old)
    reusing = SimpleNamespace(ca_comm=old)
    groups = [SimpleNamespace(device_communicator=c) for c in (comm, reusing)]
    monkeypatch.setattr(memory_manager, "_aiter_groups", lambda: groups)
    memory_manager.release_cudagraphs(_runner([(1, 1)]))
    new = comm.ca_comm
    assert old.closed
    assert isinstance(new, _CustomAllreduce) and new is not old
    assert (new.group, new.device) == ("cpu group", "cuda:3")
    assert reusing.ca_comm is new


@pytest.mark.parametrize("registers", [False, True])
def test_a_rebuilt_custom_allreduce_keeps_its_capture_path(
    monkeypatch, cleared, registers
):
    """`set_custom_all_reduce_recapture` ran once, on the communicator closed here."""
    old = _CustomAllreduce("cpu group", "cuda:3")
    old.enable_register_for_capturing = registers
    comm = _communicator(monkeypatch, old)
    groups = [SimpleNamespace(device_communicator=comm)]
    monkeypatch.setattr(memory_manager, "_aiter_groups", lambda: groups)
    memory_manager.release_cudagraphs(_runner([(1, 1)]))
    assert comm.ca_comm is not old
    assert comm.ca_comm.enable_register_for_capturing is registers


def test_a_disabled_custom_allreduce_is_left_alone(monkeypatch, cleared):
    old = _CustomAllreduce("cpu group", "cuda:3", disabled=True)
    comm = _communicator(monkeypatch, old)
    memory_manager.release_cudagraphs(_runner([(1, 1)]))
    assert comm.ca_comm is old and not old.closed


@pytest.mark.parametrize(
    "eager, resident, preset, turned_off",
    [
        pytest.param(False, False, None, True, id="recaptures"),
        pytest.param(True, False, None, False, id="eager"),
        pytest.param(False, True, None, False, id="resident-sleep"),
        pytest.param(False, False, "1", False, id="already-chosen"),
    ],
)
def test_msccl_is_turned_off_only_where_sleeps_recapture(
    monkeypatch, eager, resident, preset, turned_off
):
    if preset is None:
        monkeypatch.delenv("RCCL_MSCCL_ENABLE", raising=False)
    else:
        monkeypatch.setenv("RCCL_MSCCL_ENABLE", preset)
    config = SimpleNamespace(enforce_eager=eager, sleep_keeps_memory_resident=resident)

    assert setup_rollout_runner_msccl(config) is turned_off
    expected = "0" if turned_off else preset
    assert os.environ.get("RCCL_MSCCL_ENABLE") == expected


def test_a_pinned_runner_captures_on_the_same_stream(monkeypatch):
    model_runner, _ = _runner_modules()

    class _Group:
        def __init__(self):
            self.streams = []

        @contextmanager
        def graph_capture(self, context=None):
            self.streams.append(context.stream if context is not None else "fresh")
            yield context

    group = _Group()

    @contextmanager
    def graph_capture():
        with group.graph_capture() as context:
            yield context

    monkeypatch.setattr(model_runner, "get_tp_group", lambda: group)
    monkeypatch.setattr(model_runner, "graph_capture", graph_capture)
    monkeypatch.setattr(torch.cuda, "Stream", object)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    for pinned in (True, False):
        group.streams.clear()
        runner = SimpleNamespace(_pin_capture_stream=pinned)
        for _ in range(2):
            with model_runner.ModelRunner._graph_capture(runner):
                pass
        if pinned:
            assert group.streams[0] != "fresh"
            assert group.streams[0] is group.streams[1]
        else:
            assert group.streams == ["fresh", "fresh"]
        assert "graph_capture" not in vars(group)


def test_the_communicators_holding_custom_allreduce_are_found_through_the_groups():
    ca = object()
    holding = SimpleNamespace(ca_comm=ca)
    groups = [
        SimpleNamespace(device_communicator=holding),
        SimpleNamespace(device_communicator=SimpleNamespace(ca_comm=object())),
        SimpleNamespace(device_communicator=None),
    ]
    assert memory_manager._communicators_holding(ca, groups) == [holding]
