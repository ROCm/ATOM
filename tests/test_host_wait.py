# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""atom/utils/host_wait.py: the event poll and the HIP blocking-sync switch, on CPU."""

import pytest

from atom.utils import hip_runtime, host_wait


class FakeEvent:
    """Completes after `polls` queries."""

    def __init__(self, polls: int = 0):
        self.polls, self.queries = polls, 0

    def query(self) -> bool:
        self.queries += 1
        return self.queries > self.polls

    def synchronize(self) -> None:
        raise AssertionError("wait_event must not synchronize")


def test_poll_sleeps_between_queries_and_never_synchronizes(monkeypatch):
    sleeps = []
    monkeypatch.setattr(host_wait.time, "sleep", sleeps.append)
    ev = FakeEvent(polls=3)
    assert host_wait.wait_event(ev)
    assert (ev.queries, sleeps) == (4, [host_wait.EVENT_POLL_S] * 3)


@pytest.mark.parametrize("closed_after", [0, 2])
def test_a_stopped_wait_returns_false(monkeypatch, closed_after):
    # 0: closed during the last poll; 2: closed while the event is pending.
    monkeypatch.setattr(host_wait.time, "sleep", lambda s: None)
    checks = []
    stop = lambda: checks.append(1) or len(checks) > closed_after
    ev = FakeEvent(polls=0 if closed_after == 0 else 10)
    assert host_wait.wait_event(ev, stop) is False
    assert ev.queries == (1 if closed_after == 0 else 3)


def test_query_error_propagates():
    class Broken(FakeEvent):
        def query(self):
            raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        host_wait.wait_event(Broken())


class FakeHip:
    """libamdhip64's device calls; `refuse` names the one that fails."""

    def __init__(self, refuse=None):
        self.refuse, self.calls, self.last_error = refuse, [], 0

    def _call(self, name, arg):
        self.calls.append((name, arg))
        if name == self.refuse:
            self.last_error = 101
            return 101
        return 0

    def hipSetDevice(self, device):
        return self._call("hipSetDevice", device)

    def hipSetDeviceFlags(self, flags):
        return self._call("hipSetDeviceFlags", flags)

    def hipGetLastError(self):
        error, self.last_error = self.last_error, 0
        return error


@pytest.mark.parametrize("refuse", [None, "hipSetDevice", "hipSetDeviceFlags"])
def test_blocking_sync_selects_the_device_and_reports_a_refusal(monkeypatch, refuse):
    hip = FakeHip(refuse)
    monkeypatch.setattr(hip_runtime, "hip_runtime", lambda: hip)
    assert host_wait.set_hip_blocking_sync(2) is (refuse is None)
    flag = ("hipSetDeviceFlags", host_wait.HIP_DEVICE_SCHEDULE_BLOCKING_SYNC)
    assert hip.calls == [("hipSetDevice", 2)] + (
        [] if refuse == "hipSetDevice" else [flag]
    )
    assert hip.last_error == 0  # cleared: torch would raise it at its next launch


def test_no_hip_runtime_keeps_spinning(monkeypatch):
    monkeypatch.setenv("ATOM_HIP_BLOCKING_SYNC", "1")
    monkeypatch.setattr(hip_runtime, "hip_runtime", lambda: None)
    assert host_wait.set_hip_blocking_sync(0) is False


def test_switch_off_loads_nothing(monkeypatch):
    monkeypatch.delenv("ATOM_HIP_BLOCKING_SYNC", raising=False)

    def no_load():
        raise AssertionError("loaded libamdhip64 with the switch off")

    monkeypatch.setattr(hip_runtime, "hip_runtime", no_load)
    host_wait.maybe_set_hip_blocking_sync(0)
