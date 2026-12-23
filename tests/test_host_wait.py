# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""atom/utils/host_wait.py: event and stream waits and the HIP blocking-sync
switch, on CPU (from the P/D fork's tests, plus `wait_stream` and the
worker's start)."""

import ctypes
import logging

import pytest
import torch

from atom.utils import host_wait

_KNOBS = ("ATOM_HOST_WAIT_POLL_US", "ATOM_GATE_WAIT_POLL_US", "ATOM_HIP_BLOCKING_SYNC")


@pytest.fixture(autouse=True)
def _no_knobs(monkeypatch):
    for name in _KNOBS:
        monkeypatch.delenv(name, raising=False)


class FakeEvent:
    """Completes after `polls` queries; records how it was waited for."""

    def __init__(self, polls: int = 0):
        self.polls = polls
        self.queries = 0
        self.synchronized = 0
        self.recorded_on = []

    def query(self) -> bool:
        self.queries += 1
        return self.queries > self.polls

    def synchronize(self) -> None:
        self.synchronized += 1

    def record(self, stream=None) -> None:
        self.recorded_on.append(stream)


class FakeStream:
    def __init__(self):
        self.synchronized = 0

    def synchronize(self) -> None:
        self.synchronized += 1


def test_default_synchronizes():
    ev = FakeEvent(polls=3)
    host_wait.wait_event(ev)
    assert (ev.synchronized, ev.queries) == (1, 0)


def test_poll_sleeps_between_queries_and_never_synchronizes(monkeypatch):
    sleeps = []
    monkeypatch.setattr(host_wait.time, "sleep", sleeps.append)
    ev = FakeEvent(polls=3)
    host_wait.wait_event(ev, poll_us=500)
    assert ev.synchronized == 0
    assert ev.queries == 4
    assert sleeps == [0.0005] * 3


def test_a_completed_event_is_not_slept_on(monkeypatch):
    sleeps = []
    monkeypatch.setattr(host_wait.time, "sleep", sleeps.append)
    ev = FakeEvent(polls=0)
    host_wait.wait_event(ev, poll_us=500)
    assert (ev.queries, ev.synchronized, sleeps) == (1, 0, [])


def test_poll_interval_from_env(monkeypatch):
    sleeps = []
    monkeypatch.setattr(host_wait.time, "sleep", sleeps.append)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "200")
    ev = FakeEvent(polls=2)
    host_wait.wait_event(ev)
    assert ev.synchronized == 0 and sleeps == [0.0002] * 2


def test_explicit_zero_overrides_env(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "200")
    ev = FakeEvent(polls=2)
    host_wait.wait_event(ev, poll_us=0)
    assert (ev.synchronized, ev.queries) == (1, 0)


@pytest.mark.parametrize("value", ["", "0", "-5"])
def test_an_empty_zero_or_negative_poll_knob_synchronizes(monkeypatch, value):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", value)  # `VAR=` clears it inline
    ev = FakeEvent(polls=3)
    host_wait.wait_event(ev)
    assert (ev.synchronized, ev.queries) == (1, 0)


def test_query_error_propagates():
    class Broken(FakeEvent):
        def query(self):
            raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        host_wait.wait_event(Broken(), poll_us=100)


def test_a_malformed_poll_knob_names_itself_at_the_wait(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500us")
    with pytest.raises(ValueError, match="ATOM_HOST_WAIT_POLL_US"):
        host_wait.wait_event(FakeEvent())


# -- wait_stream: a stream's queued work, as an event recorded on it ----------


def test_wait_stream_default_synchronizes_the_stream(monkeypatch):
    def no_event():
        raise AssertionError("an event was made for a synchronize()")

    monkeypatch.setattr(torch.cuda, "Event", no_event)
    stream = FakeStream()
    host_wait.wait_stream(stream)
    assert stream.synchronized == 1


def test_wait_stream_polls_an_event_recorded_on_the_stream(monkeypatch):
    sleeps, made = [], []

    def event():
        made.append(FakeEvent(polls=2))
        return made[-1]

    monkeypatch.setattr(torch.cuda, "Event", event)
    monkeypatch.setattr(host_wait.time, "sleep", sleeps.append)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    stream = FakeStream()
    host_wait.wait_stream(stream)
    [marker] = made
    assert marker.recorded_on == [stream]  # behind what the stream holds now
    assert (marker.queries, marker.synchronized, stream.synchronized) == (3, 0, 0)
    assert sleeps == [0.0005] * 2


def test_wait_stream_explicit_zero_synchronizes(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    stream = FakeStream()
    host_wait.wait_stream(stream, poll_us=0)
    assert stream.synchronized == 1


# -- the HIP device flag -------------------------------------------------------


class FakeHip:
    """libamdhip64's device calls, with per-device refusals."""

    def __init__(self, count: int, refuse=(), current: int = 0, no_device=False):
        self.count, self.refuse, self.current = count, set(refuse), current
        self.no_device = no_device
        self.flags = {}
        self.calls = []

    @staticmethod
    def _set(ref, value):
        ctypes.cast(ref, ctypes.POINTER(ctypes.c_int))[0] = value

    def hipGetDeviceCount(self, ref):
        if self.no_device:
            return 100  # hipErrorNoDevice
        self._set(ref, self.count)
        return 0

    def hipGetDevice(self, ref):
        self._set(ref, self.current)
        return 0

    def hipSetDevice(self, device):
        self.calls.append(("set", device))
        self.current = device
        return 0

    def hipSetDeviceFlags(self, flags):
        self.calls.append(("flags", self.current, flags))
        if self.current in self.refuse:
            return 1
        self.flags[self.current] = flags
        return 0


def test_blocking_sync_on_every_device_current_kept():
    hip = FakeHip(count=3, current=1)
    assert host_wait.set_hip_blocking_sync(hip)
    assert hip.flags == {
        d: host_wait.HIP_DEVICE_SCHEDULE_BLOCKING_SYNC for d in range(3)
    }
    assert hip.current == 1


def test_blocking_sync_reports_a_refusal():
    hip = FakeHip(count=2, refuse={1})
    assert not host_wait.set_hip_blocking_sync(hip)
    assert hip.flags == {0: host_wait.HIP_DEVICE_SCHEDULE_BLOCKING_SYNC}
    assert hip.current == 0


def test_blocking_sync_without_a_device_sets_nothing():
    hip = FakeHip(count=2, no_device=True)
    assert not host_wait.set_hip_blocking_sync(hip)
    assert hip.flags == {} and hip.calls == []


def test_switch_off_loads_nothing(monkeypatch):
    def no_load():
        raise AssertionError("loaded libamdhip64 with the switch off")

    monkeypatch.setattr(host_wait, "_hip_library", no_load)
    host_wait.maybe_set_hip_blocking_sync()


def test_switch_on_sets_flags(monkeypatch):
    hip = FakeHip(count=2)
    monkeypatch.setenv("ATOM_HIP_BLOCKING_SYNC", "1")
    monkeypatch.setattr(host_wait, "_hip_library", lambda: hip)
    host_wait.maybe_set_hip_blocking_sync()
    assert set(hip.flags) == {0, 1}


# -- a model-runner worker's start ---------------------------------------------


def test_worker_start_with_every_knob_off_touches_nothing(monkeypatch, caplog):
    def no_load():
        raise AssertionError("loaded libamdhip64 with the switch off")

    monkeypatch.setattr(host_wait, "_hip_library", no_load)
    with caplog.at_level(logging.INFO, logger="atom"):
        host_wait.setup_worker_host_waits()
    assert "host waits" not in caplog.text


def test_worker_start_says_which_waits_sleep_and_sets_the_flag(monkeypatch, caplog):
    hip = FakeHip(count=1)
    monkeypatch.setattr(host_wait, "_hip_library", lambda: hip)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    monkeypatch.setenv("ATOM_GATE_WAIT_POLL_US", "250")
    monkeypatch.setenv("ATOM_HIP_BLOCKING_SYNC", "1")
    with caplog.at_level(logging.INFO, logger="atom"):
        host_wait.setup_worker_host_waits()
    assert hip.flags == {0: host_wait.HIP_DEVICE_SCHEDULE_BLOCKING_SYNC}
    assert "poll every 500 us" in caplog.text
    assert "polls every 250 us" in caplog.text


def test_worker_start_polls_without_the_flag(monkeypatch):
    def no_load():
        raise AssertionError("loaded libamdhip64 with the switch off")

    monkeypatch.setattr(host_wait, "_hip_library", no_load)
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "500")
    monkeypatch.setenv("ATOM_GATE_WAIT_POLL_US", "500")
    host_wait.setup_worker_host_waits()


@pytest.mark.parametrize("name", ["ATOM_HOST_WAIT_POLL_US", "ATOM_GATE_WAIT_POLL_US"])
@pytest.mark.parametrize("value", ["500us", "0.5", "abc"])
def test_a_malformed_poll_knob_fails_the_worker_start(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        host_wait.setup_worker_host_waits()
