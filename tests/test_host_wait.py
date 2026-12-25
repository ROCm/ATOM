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

    def __init__(self, count: int, refuse=(), current: int = 0, fail_restore=False):
        self.count, self.refuse, self.current = count, set(refuse), current
        self.fail_restore = fail_restore
        self.flags = {}
        self.calls = []
        self.last_error = 0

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
        if self.fail_restore and len(self.calls) > 2 * self.count:
            self.last_error = 101
            return 101  # only the final selection, the restore, fails
        self.current = device
        return 0

    def hipSetDeviceFlags(self, flags):
        self.calls.append(("flags", self.current, flags))
        if self.current in self.refuse:
            self.last_error = 708
            return 708
        self.flags[self.current] = flags
        return 0

    def hipGetLastError(self):
        error, self.last_error = self.last_error, 0
        return error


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
    assert hip.last_error == 0  # cleared: torch would raise it at its next launch


def test_a_failed_restore_of_the_current_device_raises():
    hip = FakeHip(count=2, current=0, fail_restore=True)
    with pytest.raises(
        RuntimeError, match=r"hipSetDevice\(0\) failed with HIP error 101"
    ):
        host_wait.set_hip_blocking_sync(hip)
    assert hip.current == 1


def test_no_hip_runtime_keeps_spinning(monkeypatch):
    monkeypatch.setenv("ATOM_HIP_BLOCKING_SYNC", "1")
    monkeypatch.setattr(host_wait, "_hip_library", lambda: None)
    host_wait.maybe_set_hip_blocking_sync()
    assert host_wait.set_hip_blocking_sync(None) is False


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


def test_the_flag_goes_to_the_runtime_torch_runs(monkeypatch):
    from atom.utils import hip_runtime

    runtime = object()
    monkeypatch.setattr(hip_runtime, "hip_runtime", lambda: runtime)
    assert host_wait._hip_library() is runtime
