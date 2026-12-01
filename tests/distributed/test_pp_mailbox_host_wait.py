# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""PP mailbox host waits (``ATOM_PP_MAILBOX_HOST_WAIT``) without a GPU: the
back-off wait, what the send thread waits for and queues (and that no stream
waits on a peer), error and shutdown handling, the receiver's host flag wait,
and the env.

The counter reads themselves (a kernel or a copy into pinned memory) need a GPU:
``tools/pp_mailbox_selftest.py --host-wait send|both`` checks them on the
hardware.
"""

import contextlib
import importlib
import re
import threading
from collections import deque

import pytest
import torch

from atom.distributed import pp_fabric as pf
from atom.distributed import pp_mailbox as mb
from atom.distributed.pp_mailbox import HopLayout, PPMailbox

H = 7168
CREDIT_PAGE, PEER_RING, PEER_RING_PAGE = 0x1000, 0x10_0000_0000, 0x2000
RING, RING_PAGE, PEER_CREDIT_PAGE = 0x30_0000_0000, 0x4000, 0x5000


class _Stream:
    cuda_stream = 0

    def __init__(self):
        self.waited = []

    def wait_event(self, ev):
        self.waited.append(ev)


class _Event:
    def record(self, stream=None):
        pass


@pytest.fixture
def no_gpu(monkeypatch):
    """Streams / events that run on the CPU; HIP calls recorded in order."""
    calls = []

    class _Hip:
        def __getattr__(self, name):
            return lambda *a: calls.append((name, a)) or 0

    monkeypatch.setattr(mb, "_hip", lambda: _Hip())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _Stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)
    return calls


class _Counter:
    """A host counter whose reads follow ``value(addr, n)`` (n: reads so far)."""

    how = "fake"

    def __init__(self, value):
        self.value, self.reads = value, []
        self.lock = threading.Lock()

    def read(self, addr):
        with self.lock:
            self.reads.append(addr)
            return self.value(addr, len(self.reads))


def _send_box(slots=2, closed=5, aux_taps=3, rows_max=64):
    lay = HopLayout(rows_max, H, 8, closed, aux_taps * H, 2, slots)
    box = object.__new__(PPMailbox)
    box.device, box.dtype, box.hidden, box.total_blocks = (
        torch.device("cpu"),
        torch.bfloat16,
        H,
        8,
    )
    box.check = False
    box.send_seq = box.recv_seq = 0
    box._send_done = deque()
    box.send_stream = _Stream()
    box.out_layout, box.send_kind = lay, "ipc"
    box._credit_page, box._peer_ring, box._peer_ring_page = (
        CREDIT_PAGE,
        PEER_RING,
        PEER_RING_PAGE,
    )
    return box, lay


def _recv_box(slots=2, closed=5, aux_taps=3, rows_max=64):
    lay = HopLayout(rows_max, H, 8, closed, aux_taps * H, 2, slots)
    box = object.__new__(PPMailbox)
    box.device, box.dtype, box.hidden, box.total_blocks = (
        torch.device("cpu"),
        torch.bfloat16,
        H,
        8,
    )
    box.check = False
    box.send_seq = box.recv_seq = 0
    box.recv_stream = _Stream()
    box.in_layout, box.recv_kind, box._fabric_in = lay, "ipc", None
    box._ring, box._ring_page, box._peer_credit_page = RING, RING_PAGE, PEER_CREDIT_PAGE
    return box, lay


def _payload(rows, aux_taps=3):
    return {
        "hidden_states": torch.zeros(rows, H, dtype=torch.bfloat16),
        "block_residual": torch.zeros(rows, 8, H, dtype=torch.bfloat16),
        "pp_aux": torch.zeros(rows, aux_taps * H, dtype=torch.bfloat16),
    }


def _flags(calls):
    """The flag values the sends wrote, in order."""
    flag = PEER_RING_PAGE + 8 * mb._COUNTER_WORD
    return [
        a[2]
        for name, a in calls
        if name == "hipStreamWriteValue64" and a[1].value == flag
    ]


# -- the wait ----------------------------------------------------------------------------------------------------------
def test_wait_returns_at_once_without_sleeping():
    slept = []
    got = mb.wait_counter_ge(
        lambda: 7, 5, max_interval_s=1e-3, what="x", sleep=slept.append
    )
    assert got == 7 and slept == []


def test_wait_backs_off_to_the_cap():
    values = iter([0, 1, 2, 3, 4, 5, 9])
    slept = []
    got = mb.wait_counter_ge(
        lambda: next(values), 9, max_interval_s=50e-6, what="x", sleep=slept.append
    )
    assert got == 9
    assert slept == pytest.approx([10e-6, 20e-6, 40e-6, 50e-6, 50e-6, 50e-6])


def test_wait_says_which_counter_is_stuck(monkeypatch):
    warned = []
    monkeypatch.setattr(
        mb, "logger", type("L", (), {"warning": lambda self, *a: warned.append(a)})()
    )
    t = iter(range(0, 1000, 25))  # the clock advances 25 s per look
    values = iter([0] * 6 + [3])
    mb.wait_counter_ge(
        lambda: next(values), 3, max_interval_s=1e-3, what="the credit of send 4",
        sleep=lambda s: None, clock=lambda: next(t), warn_every_s=60,
    )  # fmt: skip
    assert len(warned) == 2
    assert warned[0][1:4] == ("the credit of send 4", 3, 0)


def test_wait_gives_up_when_stopping():
    with pytest.raises(mb._Stopped):
        mb.wait_counter_ge(
            lambda: 0, 1, max_interval_s=1e-3, what="x", sleep=lambda s: None,
            stopping=lambda: True,
        )  # fmt: skip


# -- send --------------------------------------------------------------------------------------------------------------
def test_gpu_path_waits_on_the_stream(no_gpu):
    """Today's path, for contrast: the third send (slot 0 again) queues a stream
    wait for the receiver's first credit."""
    box, _ = _send_box()
    for _ in range(3):
        box.send(_payload(16), 16)
    waits = [a for name, a in no_gpu if name == "hipStreamWaitValue64"]
    assert len(waits) == 1
    assert (waits[0][1].value, waits[0][2]) == (CREDIT_PAGE + 8 * mb._COUNTER_WORD, 1)
    assert _flags(no_gpu) == [1, 2, 3]


def test_host_send_waits_on_the_host_and_queues_no_stream_wait(no_gpu):
    box, _ = _send_box()
    credit_addr = CREDIT_PAGE + 8 * mb._COUNTER_WORD
    # the receiver has read nothing for two reads, then one microbatch, then all
    counter = _Counter(lambda addr, n: 0 if n <= 2 else (1 if n <= 4 else 10))
    box._host_sender = mb._HostWaitSender(box.device, box.send_stream, counter, 1e-6)
    try:
        for _ in range(5):
            box.send(_payload(16), 16)
        for job in list(box._send_done):
            assert job.enqueued.wait(5)
    finally:
        box.close()
    assert "hipStreamWaitValue64" not in [name for name, _ in no_gpu]
    assert _flags(no_gpu) == [1, 2, 3, 4, 5]  # in order, each after its copies
    # sends 0 and 1 use fresh slots (no read); send 2 needs credit 1, send 3 credit 2
    assert set(counter.reads) == {credit_addr}
    assert len(counter.reads) >= 4
    assert box.send_seq == 5 and len(box._send_done) == mb._MAX_OUTSTANDING_SENDS


def test_host_send_job_targets():
    box, _ = _send_box(slots=3)
    jobs = [
        box._host_send_job(box.send_stream, None, None, None, 4, seq, seq % 3, None)
        for seq in range(5)
    ]
    assert [j.credit_target for j in jobs] == [None, None, None, 1, 2]
    assert {j.credit_addr for j in jobs} == {CREDIT_PAGE + 8 * mb._COUNTER_WORD}


def test_host_send_job_fabric_credit_word():
    box, _ = _send_box()
    box.send_kind = "fabric"
    box._fabric_out = type(
        "Hop", (), {"word": lambda self, i, peer=False: 0x7000 + 8 * i}
    )()
    job = box._host_send_job(box.send_stream, None, None, None, 4, 2, 0, None)
    assert (job.credit_addr, job.credit_target) == (0x7000 + 8 * pf.CREDIT_WORD, 1)


def test_job_drops_the_payload_once_queued(no_gpu):
    box, _ = _send_box()
    sender = mb._HostWaitSender(
        box.device, box.send_stream, _Counter(lambda a, n: 0), 1e-6, start=False
    )
    job = box._host_send_job(
        box.send_stream, *_payload(8).values(), 8, 0, 0, "ready-event"
    )
    sender.process(job)
    assert job.enqueued.is_set() and job.error is None and job.done is not None
    assert job.issue is None and job.sources == ()
    assert box.send_stream.waited == ["ready-event"]  # after the compute that made it


def test_a_failed_send_fails_the_rest_and_the_stage(no_gpu):
    box, _ = _send_box()
    sender = mb._HostWaitSender(
        box.device, box.send_stream, _Counter(lambda a, n: 0), 1e-6, start=False
    )

    def boom():
        raise OSError("hip says no")

    first = mb._SendJob(seq=0, ready=None, issue=boom)
    later = mb._SendJob(seq=1, ready=None, issue=lambda: None)
    sender.process(first)
    sender.process(later)
    assert isinstance(first.error, OSError) and later.error is not None
    assert later.enqueued.is_set() and later.done is None  # dropped, not queued
    with pytest.raises(RuntimeError):
        sender.submit(mb._SendJob(seq=2, ready=None, issue=lambda: None))
    with pytest.raises(RuntimeError, match="send 0"):
        PPMailbox._wait_send(_Stream(), first)


def test_close_releases_a_send_stuck_on_its_credit(no_gpu):
    box, _ = _send_box()
    box._host_sender = mb._HostWaitSender(
        box.device, box.send_stream, _Counter(lambda a, n: 0), 1e-4
    )
    for _ in range(3):  # the third waits for a credit that never comes
        box.send(_payload(4), 4)
    stuck = box._send_done[-1]
    box.close()
    assert stuck.enqueued.is_set() and isinstance(stuck.error, mb._Stopped)
    assert not box._host_sender._thread.is_alive()


# -- recv --------------------------------------------------------------------------------------------------------------
def test_recv_both_reads_the_flag_on_the_host(no_gpu, monkeypatch):
    box, lay = _recv_box()
    counter = _Counter(lambda addr, n: 0 if n < 3 else 1)
    box._recv_counter, box._host_poll_s = counter, 1e-6
    reads = []
    monkeypatch.setattr(
        mb, "copy_in", lambda src, dst, rows, cols, ss, ds: reads.append(src)
    )
    out = box.recv(12)
    assert counter.reads == [RING_PAGE + 8 * mb._COUNTER_WORD] * 3
    assert "hipStreamWaitValue64" not in [name for name, _ in no_gpu]
    assert reads == [RING + off for off in lay.offsets().values()]
    credit = [a for name, a in no_gpu if name == "hipStreamWriteValue64"]
    assert [(a[1].value, a[2]) for a in credit] == [
        (PEER_CREDIT_PAGE + 8 * mb._COUNTER_WORD, 1)
    ]
    assert out["block_residual"].shape == (12, 8, H) and box.recv_seq == 1


def test_recv_default_still_waits_on_the_stream(no_gpu, monkeypatch):
    box, _ = _recv_box()
    monkeypatch.setattr(mb, "copy_in", lambda *a: None)
    box.recv(12)
    waits = [a for name, a in no_gpu if name == "hipStreamWaitValue64"]
    assert [(a[1].value, a[2]) for a in waits] == [
        (RING_PAGE + 8 * mb._COUNTER_WORD, 1)
    ]


# -- setup -------------------------------------------------------------------------------------------------------------
def test_a_mailbox_built_without_init_waits_on_the_gpu():
    box = object.__new__(PPMailbox)
    assert (box.host_wait, box._host_sender, box._recv_counter) == ("off", None, None)
    box.close()  # nothing to stop


@pytest.mark.parametrize("bad", [{"host_wait": "recv"}, {"host_read": "dma"}])
def test_init_rejects_unknown_host_options(bad):
    with pytest.raises(ValueError):
        PPMailbox(
            group=None, device=torch.device("cpu"), dtype=torch.bfloat16, hidden=H,
            total_blocks=8, block_size=12, first_layer=0, end_layer=12,
            aux_cols_in=0, aux_cols_out=0, max_rows=8, **bad,
        )  # fmt: skip


def test_env(monkeypatch):
    envs = importlib.import_module("atom.utils.envs")
    for name in (
        "ATOM_PP_MAILBOX_HOST_WAIT",
        "ATOM_PP_MAILBOX_HOST_READ",
        "ATOM_PP_MAILBOX_HOST_POLL_US",
    ):
        monkeypatch.delenv(name, raising=False)
    assert envs.ATOM_PP_MAILBOX_HOST_WAIT == "off"
    assert envs.ATOM_PP_MAILBOX_HOST_READ == "kernel"
    assert envs.ATOM_PP_MAILBOX_HOST_POLL_US == 200
    monkeypatch.setenv("ATOM_PP_MAILBOX_HOST_WAIT", "Send")
    assert envs.ATOM_PP_MAILBOX_HOST_WAIT == "send"
    for name, bad in (
        ("ATOM_PP_MAILBOX_HOST_WAIT", "recv"),
        ("ATOM_PP_MAILBOX_HOST_READ", "dma"),
        ("ATOM_PP_MAILBOX_HOST_POLL_US", "0"),
    ):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ValueError):
            getattr(envs, name)


def test_read_kernel_is_one_coherent_load_and_no_wait():
    src = pf.KERNEL_SOURCE
    body = src[src.index("void pp_fabric_read(") :]
    body = body[: body.index("\n}\n")]
    assert "__HIP_MEMORY_SCOPE_SYSTEM" in body and "__hip_atomic_load" in body
    assert not re.search(r"\b(while|for)\b", body)  # one read, never a wait


def test_kernels_build_for_gfx1250():
    """hipRTC needs no GPU: the new read kernel must not break the module the
    fabric hops already use."""
    try:
        pf._hiprtc()
    except RuntimeError as e:
        pytest.skip(f"no hipRTC here: {e}")
    code = pf.compile_kernels("gfx1250")
    for name in pf.KERNEL_NAMES:
        assert name.encode() in code
