# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for MoRIIO's dedicated producer write thread."""

from __future__ import annotations

import collections
import queue
import threading
import time
import unittest
from types import SimpleNamespace

import msgpack
from aiter_stub import atom_without_aiter

with atom_without_aiter() as load:
    moriio_common = load("atom.kv_transfer.disaggregation.moriio.moriio_common")
    moriio_connector = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")

MoRIIOConnector = moriio_connector.MoRIIOConnector
MoRIIOConstants = moriio_common.MoRIIOConstants


class _FakeStatus:
    def __init__(self, state: str = "pending"):
        self.state = state

    def Succeeded(self) -> bool:
        return self.state == "ok"

    def Failed(self) -> bool:
        return self.state == "failed"

    def Message(self) -> str:
        return self.state

    def Code(self) -> str:
        return self.state


class ProducerWriteThreadTest(unittest.TestCase):
    def make_producer(self):
        conn = object.__new__(MoRIIOConnector)
        conn.is_producer = True
        conn.use_fabric = True
        conn.transfer_mode = "write"
        conn.tp_rank = 0
        conn.tp_size = 4
        conn.dp_rank = 0
        conn._verify_kv = False
        conn._transfer_stats = False
        conn._has_transfer_slots = False
        conn._write_timeout_s = 600.0
        conn._handshake_timeout_s = 300.0
        conn._handshake_lock = threading.RLock()
        conn._write_requests = queue.Queue()
        conn._pending_writes = []
        conn._write_handshakes = {}
        conn._sending_writes = {}
        conn._write_ids = {}
        conn._finished_writes = collections.deque()
        conn._awaiting_write = {}
        conn._write_reports = {}
        conn._write_reports_lock = threading.Lock()
        conn._held_failures = {}
        conn._failed_before_read = set()
        conn._recving_transfers = {}
        conn._recving_transfers_callback_addr = {}
        conn._remote_agents = {}
        conn._built_sessions = {}
        conn._region_sessions = {}
        conn._built_state_sessions = {}
        conn._retired_sessions = []
        conn.remote_moriio_metadata = {}
        conn.layer_name_to_remote_kv_cache_metadata = {}
        conn.done_sending = set()
        conn._done_sending_lock = threading.Lock()
        conn._write_thread = None
        conn._write_thread_stop = None
        conn._write_device_id = None
        conn._write_target_ready = lambda request: True
        conn._pop_done_transfers = lambda: (set(), set())

        conn.sent = []
        conn.moriio_wrapper = SimpleNamespace(
            lock=threading.Lock(),
            send_message=lambda frames, host, port: conn.sent.append(
                (frames, host, port)
            ),
        )
        return conn

    @staticmethod
    def push_request(transfer_id: int = 9):
        return {
            "transfer_id": transfer_id,
            "decode_req_id": f"d{transfer_id}",
            "decode_host": "10.0.0.2",
            "decode_handshake_port": 7400,
            "decode_dp_rank": 0,
            "decode_tp_size": 4,
            "dst_block_ids": [1, 2],
            "src_block_ids": [3, 4],
            "src_slot_index": 0,
            "dst_slot_index": 0,
        }

    def test_write_thread_runs_off_main_thread_and_get_finished_never_blocks(self):
        conn = self.make_producer()
        self.addCleanup(conn.close)

        entered = threading.Event()
        release = threading.Event()
        worker_threads: list[str] = []
        status = _FakeStatus("pending")

        def slow_write_blocks(request, engine_id):
            worker_threads.append(threading.current_thread().name)
            entered.set()
            release.wait(timeout=5.0)
            return [status]

        conn._write_blocks = slow_write_blocks
        conn._start_write_thread()
        conn._write_requests.put(self.push_request(9))
        self.assertTrue(entered.wait(timeout=2.0))
        self.assertEqual(worker_threads, ["moriio-write-worker"])

        # While the write thread is blocked inside _write_blocks, get_finished
        # on the main worker thread returns immediately with no stall.
        t0 = time.monotonic()
        out = conn.get_finished()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.2)
        self.assertEqual(out.finished_sending, set())

        # Unblock launch, then let the transfer finish; WRITE_DONE + done_sending land.
        release.set()
        status.state = "ok"
        deadline = time.monotonic() + 2.0
        finished = set()
        while time.monotonic() < deadline and not finished:
            finished |= conn.get_finished().finished_sending
            if not finished:
                time.sleep(0.002)
        self.assertEqual(finished, {9})
        self.assertEqual(len(conn.sent), 1)
        frames, host, port = conn.sent[0]
        self.assertEqual(
            (frames[0], host, port), (MoRIIOConstants.WRITE_DONE, "10.0.0.2", 7400)
        )
        self.assertEqual(msgpack.loads(frames[1]), {"decode_req_id": "d9", "ok": True})

    def test_write_thread_survives_unhandled_exception_and_serves_next(self):
        conn = self.make_producer()
        self.addCleanup(conn.close)

        real_service = conn._service_write_requests
        boom = {"raised": False}
        served = threading.Event()

        def flaky_service(first_request=None):
            if first_request is not None and not boom["raised"]:
                boom["raised"] = True
                raise RuntimeError("transient error")
            real_service(first_request)
            if 10 in conn.done_sending:
                served.set()

        conn._service_write_requests = flaky_service
        conn._write_blocks = lambda request, engine_id: [_FakeStatus("ok")]
        conn._start_write_thread()
        with self.assertLogs("atom", "ERROR"):
            conn._write_requests.put(self.push_request(9))
            conn._write_requests.put(self.push_request(10))
            self.assertTrue(served.wait(timeout=2.0))
        self.assertEqual(conn.get_finished().finished_sending, {10})

    def test_close_wakes_and_joins_idle_write_thread_immediately(self):
        conn = self.make_producer()
        conn._start_write_thread()
        thread = conn._write_thread
        self.assertIsNotNone(thread)
        self.assertTrue(thread.is_alive())

        t0 = time.monotonic()
        conn.close()
        elapsed = time.monotonic() - t0
        self.assertFalse(thread.is_alive())
        self.assertIsNone(conn._write_thread)
        # Woken by sentinel rather than waiting out the idle poll timeout.
        self.assertLess(elapsed, 0.5)

    def test_consumer_does_not_start_write_thread(self):
        conn = self.make_producer()
        conn.is_producer = False
        conn.side_channel_port = 7401
        conn.layer_name_to_local_kv_cache_metadata = {}
        conn._handshake_listener = lambda *args: None
        conn._start_handshake_listener(
            moriio_common.MoRIIOAgentMetadata(engine_id="e", agent_metadata=b"a")
        )
        conn._handshake_listener_thread.join(timeout=2.0)
        self.assertIsNone(conn._write_thread)


if __name__ == "__main__":
    unittest.main()
