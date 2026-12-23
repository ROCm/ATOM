# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""atom/utils/host_wait.py: event waits and the HIP blocking-sync switch, on CPU."""

import ctypes

import pytest

from atom.utils import host_wait


class FakeEvent:
    """Completes after `polls` queries; records how it was waited for."""

    def __init__(self, polls: int = 0):
        self.polls = polls
        self.queries = 0
        self.synchronized = 0

    def query(self) -> bool:
        self.queries += 1
        return self.queries > self.polls

    def synchronize(self) -> None:
        self.synchronized += 1


def test_default_synchronizes(monkeypatch):
    monkeypatch.delenv("ATOM_HOST_WAIT_POLL_US", raising=False)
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


def test_query_error_propagates():
    class Broken(FakeEvent):
        def query(self):
            raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        host_wait.wait_event(Broken(), poll_us=100)


class FakeHip:
    """libamdhip64's device calls, with per-device refusals."""

    def __init__(self, count: int, refuse=(), current: int = 0):
        self.count, self.refuse, self.current = count, set(refuse), current
        self.flags = {}
        self.calls = []

    @staticmethod
    def _set(ref, value):
        ctypes.cast(ref, ctypes.POINTER(ctypes.c_int))[0] = value

    def hipGetDeviceCount(self, ref):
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


def test_switch_off_loads_nothing(monkeypatch):
    monkeypatch.delenv("ATOM_HIP_BLOCKING_SYNC", raising=False)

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


def test_an_empty_poll_knob_synchronizes(monkeypatch):
    monkeypatch.setenv("ATOM_HOST_WAIT_POLL_US", "")  # `VAR=` clears it inline
    ev = FakeEvent(polls=3)
    host_wait.wait_event(ev)
    assert (ev.synchronized, ev.queries) == (1, 0)
