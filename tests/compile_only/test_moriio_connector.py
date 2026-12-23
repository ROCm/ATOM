# SPDX-License-Identifier: MIT
# Copyright (C) 2026-2027, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026-2027 ATOM Project Contributors

"""Behavioural tests of the MoRIIO KV connector's transfer bookkeeping.

The connector module pulls in aiter, which resolves the gfx arch while
importing: from the given arch where no GPU is visible, so it needs aiter but
no GPU. The same guards, lifted out of
the source or asserted against it, are in ``tests/test_moriio_connector.py``.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from atom.kv_transfer.disaggregation.moriio import moriio_connector, moriio_engine


class ConnectorBehaviourTest(unittest.TestCase):
    """The connector's source guards (``tests/test_moriio_connector.py``),
    executed rather than read."""

    @classmethod
    def setUpClass(cls):
        cls.connector = moriio_connector.MoRIIOConnector
        import torch

        cls.torch = torch

    def make_connector(self, layers: int = 3, blocks: int = 4, block_size: int = 2):
        """A connector with only the attributes the verify path reads."""
        import threading
        import types

        conn = object.__new__(self.connector)
        names = [f"layer.{i}" for i in range(layers)]
        conn.kv_cache_block_size = block_size
        conn.layer_name_to_local_kv_cache_metadata = {name: {} for name in names}
        conn.kv_caches = {
            name: types.SimpleNamespace(
                k_cache=self.torch.zeros(
                    (blocks * block_size, 4), dtype=self.torch.uint8
                )
            )
            for name in names
        }
        conn._verify_rows = {}
        conn._verify_before = {}
        conn._state_tensors = {}
        conn._verify_state_before = {}
        conn._write_state_digests = {}
        conn._write_reports_lock = threading.Lock()
        return conn, names

    def add_state(self, conn, slots: int = 4):
        """One KDA layer of state on `conn`: a bf16 conv and an fp32 SSM tensor."""
        conv = self.torch.zeros((slots, 3, 4), dtype=self.torch.bfloat16)
        ssm = self.torch.zeros((slots, 2, 2, 2), dtype=self.torch.float32)
        conn._state_tensors = {
            "kda.k": (b"k", conv.stride(0) * conv.element_size(), conv),
            "kda.v": (b"v", ssm.stride(0) * ssm.element_size(), ssm),
        }
        return conv, ssm

    def read_blocks(self, local, remote):
        object.__new__(self.connector)._read_blocks(
            local_block_ids=local,
            remote_block_ids=remote,
            dst_engine_id="engine",
            request_id="req",
            remote_host="host",
            remote_handshake_port=1,
        )

    def test_too_few_remote_blocks_is_rejected_before_anything_is_read(self):
        with self.assertRaises(ValueError) as caught:
            self.read_blocks([1, 2, 3], [1, 2])
        # A bare instance has no tp_rank, so reaching this message at all also
        # shows the guard runs before the first attribute access.
        self.assertIn(
            "3 destination blocks but only 2 source blocks", str(caught.exception)
        )

    def test_a_longer_remote_list_is_accepted(self):
        # The producer's block table also covers the token it generated, which
        # the consumer never allocates for, so this is the ordinary case.
        with self.assertRaises(AttributeError):
            self.read_blocks([1, 2], [1, 2, 3])

    def test_rows_index_blocks_directly_when_there_is_no_mla(self):
        conn, _ = self.make_connector()
        rows = conn._verify_rows_for([1, 3], is_mla=False)
        self.assertEqual(rows.tolist(), [1, 3])

    def test_mla_rows_expand_each_block_into_its_tokens(self):
        conn, _ = self.make_connector(block_size=2)
        # dim 0 is tokens under MLA, so block 1 is rows 2 and 3.
        rows = conn._verify_rows_for([1, 3], is_mla=True)
        self.assertEqual(rows.tolist(), [2, 3, 6, 7])

    def test_a_layer_that_never_changed_is_reported(self):
        conn, names = self.make_connector()
        rows = conn._verify_rows_for([0, 1], is_mla=False)
        conn._verify_rows["req"] = rows
        conn._verify_before["req"] = conn._verify_digest(rows)
        # Two layers land, the third is left as the transfer found it.
        for name in names[:2]:
            conn.kv_caches[name].k_cache[rows] = 7

        with self.assertLogs("atom", "ERROR") as logs:
            conn._verify_landed("req")
        self.assertIn("1 of 3 layers unchanged", logs.output[0])
        self.assertIn(names[2], logs.output[0])

    def test_a_fully_landed_read_is_not_reported_as_an_error(self):
        conn, names = self.make_connector()
        rows = conn._verify_rows_for([0, 1], is_mla=False)
        conn._verify_rows["req"] = rows
        conn._verify_before["req"] = conn._verify_digest(rows)
        for name in names:
            conn.kv_caches[name].k_cache[rows] = 7

        with self.assertLogs("atom", "INFO") as logs:
            conn._verify_landed("req")
        self.assertIn("all 3 layers changed", logs.output[0])
        # Both maps are popped, or a long run accumulates a digest per request.
        self.assertEqual(conn._verify_rows, {})
        self.assertEqual(conn._verify_before, {})

    def test_digest_survives_a_dtype_without_arithmetic(self):
        conn, names = self.make_connector()
        # The PD cells use an fp8 KV cache, which cannot be summed natively,
        # so the digest reads the bytes instead.
        for name in names:
            conn.kv_caches[name].k_cache = self.torch.zeros(
                (8, 4), dtype=self.torch.float8_e4m3fnuz
            )
        rows = conn._verify_rows_for([0, 1], is_mla=False)
        before = conn._verify_digest(rows)
        conn.kv_caches[names[0]].k_cache[rows] = 1.0
        after = conn._verify_digest(rows)
        self.assertNotEqual(before[names[0]], after[names[0]])
        self.assertEqual(before[names[1]], after[names[1]])

    def test_a_bad_request_is_recorded_rather_than_raised(self):
        import threading
        import types

        conn = object.__new__(self.connector)
        notified = []
        conn._failed_before_read = set()
        conn._recving_transfers = {}
        conn.request_id_to_transfer_id = {}
        conn.moriio_wrapper = types.SimpleNamespace(
            lock=threading.Lock(),
            send_notify=lambda transfer_id, host, port: notified.append(transfer_id),
        )
        conn.tp_rank = 0
        meta = types.SimpleNamespace(
            num_computed_blocks=0,
            src_block_skip_factor=1,
            remote_engine_id="engine",
            local_block_ids=[1, 2, 3],
            remote_block_ids=[1, 2],
            remote_host="host",
            remote_handshake_port=1,
            remote_dp_rank=0,
            tp_size=8,
            transfer_id=5,
        )
        # No exception: the rank survives and the scheduler hears about it.
        conn._issue_read_for_req("req", meta)
        self.assertEqual(conn._failed_before_read, {"req"})
        # And the producer is told to release the source blocks.
        self.assertEqual(notified, [5])

    def test_digest_tells_apart_payloads_with_the_same_byte_sum(self):
        conn, names = self.make_connector(layers=1)
        cache = conn.kv_caches[names[0]].k_cache
        rows = conn._verify_rows_for([0, 1], is_mla=False)
        cache[0] = self.torch.tensor([1, 2, 3, 4], dtype=self.torch.uint8)
        cache[1] = self.torch.tensor([5, 6, 7, 8], dtype=self.torch.uint8)
        before = conn._verify_digest(rows)[names[0]]
        plain_before = int(cache[rows].sum())

        # The same bytes in a different order: what a reused block looks like
        # when new KV happens to total what the old KV did.
        cache[0] = self.torch.tensor([8, 7, 6, 5], dtype=self.torch.uint8)
        cache[1] = self.torch.tensor([4, 3, 2, 1], dtype=self.torch.uint8)
        self.assertEqual(int(cache[rows].sum()), plain_before)
        self.assertNotEqual(conn._verify_digest(rows)[names[0]], before)

    def test_merge_is_callable_on_the_real_class(self):
        self.assertEqual(
            self.connector.merge_contiguous_blocks(
                None, [0, 100], [0, 100], [100, 100]
            ),
            ([0], [0], [200]),
        )

    def test_state_digest_reads_one_slot_of_each_tensor(self):
        conn, _ = self.make_connector()
        conv, ssm = self.add_state(conn)
        before = conn._state_digest(1)
        conv[1] = 1.5
        after = conn._state_digest(1)
        self.assertNotEqual(before["kda.k"], after["kda.k"])
        self.assertEqual(before["kda.v"], after["kda.v"])
        # Another request's slot is no part of this one's digest.
        ssm[2] = 3.0
        self.assertEqual(conn._state_digest(1), after)

    def test_a_slot_that_matches_the_producer_is_reported_as_info(self):
        conn, _ = self.make_connector()
        conv, ssm = self.add_state(conn)
        conn._verify_state_before["req"] = (1, conn._state_digest(1))
        conv[1] = 0.25
        ssm[1] = -2.0
        # What the producer digested from its own slot before pushing it.
        conn._write_state_digests["req"] = conn._state_digest(1)

        with self.assertLogs("atom", "INFO") as logs:
            conn._verify_state_landed("req")
        self.assertIn("all 2 state tensors match the producer", logs.output[0])
        # Both maps are popped, or a long run accumulates a digest per request.
        self.assertEqual(conn._verify_state_before, {})
        self.assertEqual(conn._write_state_digests, {})

    def test_a_slot_unlike_the_producers_is_reported(self):
        conn, _ = self.make_connector()
        _conv, ssm = self.add_state(conn)
        conn._verify_state_before["req"] = (1, conn._state_digest(1))
        ssm[1] = 2.0
        conn._write_state_digests["req"] = conn._state_digest(1)
        # Something other than the producer's slot landed in the SSM state.
        ssm[1] = 1.0

        with self.assertLogs("atom", "ERROR") as logs:
            conn._verify_state_landed("req")
        self.assertIn("1 of 2 state tensors differ", logs.output[0])
        self.assertIn("kda.v", logs.output[0])

    def test_a_missing_producer_digest_is_reported(self):
        conn, _ = self.make_connector()
        self.add_state(conn)
        conn._verify_state_before["req"] = (1, conn._state_digest(1))
        with self.assertLogs("atom", "ERROR") as logs:
            conn._verify_state_landed("req")
        self.assertIn("the producer sent no state digest", logs.output[0])


class FakeStatus:
    """Stands in for mori's TransferStatus; ``state`` is flipped by the test."""

    def __init__(self, state: str = "progress"):
        self.state = state

    def Failed(self):
        return self.state == "failed"

    def Succeeded(self):
        return self.state == "ok"

    def Message(self):
        return "fake"

    def Code(self):
        return self.state


class WritePathTest(unittest.TestCase):
    """Serial WRITE mode, both ends, with the RDMA and ZMQ edges stubbed."""

    @classmethod
    def setUpClass(cls):
        cls.connector = moriio_connector.MoRIIOConnector
        import msgpack
        import torch

        from atom.kv_transfer.disaggregation.moriio.moriio_common import (
            MoRIIOConstants,
        )

        cls.msgpack = msgpack
        cls.torch = torch
        cls.constants = MoRIIOConstants

    def make(self, *, producer: bool, layers: int = 2, blocks: int = 8):
        """A connector holding only what the write path reads.

        MLA layout with block_size 2 over 4-byte rows, so a block is 8 bytes,
        and 4 blocks per registered chunk so a block id can cross chunks.
        """
        import collections
        import queue
        import threading
        import types

        conn = object.__new__(self.connector)
        names = [f"layer_{i}" for i in range(layers)]
        conn.is_producer = producer
        conn.transfer_mode = "write"
        conn.tp_rank = 1
        conn.tp_size = 8
        conn.dp_rank = 0
        conn.local_ip = "10.0.0.2"
        conn.base_handshake_port = 7400
        conn.kv_cache_block_size = 2
        conn.blocks_per_chunk = 4
        conn.num_k_chunks = 2
        conn._logged_layout = True
        conn._verify_kv = False
        conn._verify_rows = {}
        conn._verify_before = {}
        conn._failed_before_read = set()
        conn.request_id_to_transfer_id = {}
        conn.layer_name_to_local_kv_cache_metadata = {name: [] for name in names}
        conn.kv_caches = {
            name: types.SimpleNamespace(
                k_cache=self.torch.zeros((blocks * 2, 1, 4), dtype=self.torch.uint8),
                v_cache=None,
            )
            for name in names
        }
        conn._write_requests = queue.Queue()
        conn._pending_writes = []
        conn._write_handshakes = {}
        conn._sending_writes = {}
        conn._awaiting_write = {}
        conn._write_reports = {}
        conn._write_reports_lock = threading.Lock()
        conn._write_timeout_s = 600.0
        conn._handshake_timeout_s = 300.0
        conn._handshake_lock = threading.RLock()
        conn._remote_agents = {}
        conn._read_handshakes = {}
        conn._awaiting_handshake = {}
        conn._ready_requests = queue.Queue()
        conn._recving_transfers = {}
        conn._recving_transfers_callback_addr = {}
        conn._held_failures = {}
        conn._built_sessions = {}
        conn._regions = None
        conn._region_sessions = {}
        conn._retired_sessions = []
        conn.remote_moriio_metadata = {}
        conn.layer_name_to_remote_kv_cache_metadata = {}
        conn.done_sending = set()
        conn._done_sending_lock = threading.Lock()
        conn._write_ids = {}
        conn._finished_writes = collections.deque()
        conn._state_tensors = {}
        conn._num_state_slots = 0
        conn._built_state_sessions = {}
        conn._verify_state_before = {}
        conn._write_state_digests = {}
        conn._first_transfer_slot = 0
        conn._has_transfer_slots = False
        conn._staged_sources = {}
        conn._config = types.SimpleNamespace(state_transfer_slots=0)

        conn.sent = []
        conn.writes = []
        conn.notified = []

        def write(szs, local_offsets, remote_offsets, session):
            conn.writes.append((session, local_offsets, remote_offsets, szs))
            return FakeStatus()

        conn.moriio_wrapper = types.SimpleNamespace(
            lock=threading.Lock(),
            send_message=lambda frames, host, port: conn.sent.append(
                (frames, host, port)
            ),
            send_notify=lambda transfer_id, host, port: conn.notified.append(
                (transfer_id, host, port)
            ),
            write_remote_data_status=write,
            register_local_buffer=lambda ptr, size, device: f"{ptr}+{size}".encode(),
            get_agent_metadata=lambda: b"agent",
        )
        return conn

    def recv_meta(self, local, remote, **extra):
        import types

        return types.SimpleNamespace(
            num_computed_blocks=0,
            src_block_skip_factor=1,
            local_block_ids=local,
            remote_block_ids=remote,
            remote_host="10.0.0.1",
            remote_handshake_port=7301,
            remote_dp_rank=0,
            remote_dp_size=1,
            tp_size=8,
            transfer_id=0,
            **extra,
        )

    def make_stateful(self, conn, *, slots: int = 6, conv: int = 24, ssm: int = 128):
        """Give `conn` one KDA layer of state, with its sessions stubbed.

        Two uint8 tensors of `slots` rows: a conv slot of `conv` bytes and an
        SSM slot of `ssm`. The consumer is taken to have as many slots.
        """
        import types

        conn._num_state_slots = slots
        conn._state_tensors = {
            "kda.k": (
                b"k",
                conv,
                self.torch.zeros((slots, conv), dtype=self.torch.uint8),
            ),
            "kda.v": (
                b"v",
                ssm,
                self.torch.zeros((slots, ssm), dtype=self.torch.uint8),
            ),
        }
        conn.remote_moriio_metadata = {
            "engine": types.SimpleNamespace(num_state_slots=slots)
        }
        conn._get_or_build_state_sessions = lambda engine_id: [
            ("S-k", conv),
            ("S-v", ssm),
        ]
        return conn

    @staticmethod
    def block_sessions():
        """Two layers' K sessions over two chunks, as the push tests use."""
        return [({(0, 0): f"L{i}-00", (0, 1): f"L{i}-01"}, {}) for i in range(2)]

    def hybrid_caches(self, slots: int = 6):
        """A KDA layer ahead of two MLA layers, as Kimi-K3 interleaves them."""
        import types

        state = types.SimpleNamespace(
            k_cache=self.torch.zeros((slots, 3, 8), dtype=self.torch.bfloat16),
            v_cache=self.torch.zeros((slots, 2, 4, 4), dtype=self.torch.float32),
            replay_buf_k=None,
            replay_buf_u=None,
            replay_buf_g=None,
            per_request_state=True,
        )
        caches = {"layer_0": state}
        for name in ("layer_1", "layer_2"):
            caches[name] = types.SimpleNamespace(
                k_cache=self.torch.zeros((16, 1, 4), dtype=self.torch.uint8),
                v_cache=None,
                per_request_state=False,
            )
        return caches

    def register(self, conn, kv_caches, transfer_tensors=None):
        """Run `register_kv_caches` with the listener stubbed; return its metadata."""
        conn.kv_cache_shape = None
        conn.blocks_per_chunk = None
        conn.layer_name_to_local_kv_cache_metadata = {}
        conn.engine_id = "10.0.0.2:7400"
        conn.side_channel_port = 7401
        advertised = []
        conn._handshake_listener = lambda metadata, *_rest: advertised.append(metadata)
        conn.register_kv_caches(kv_caches, transfer_tensors)
        conn._handshake_listener_thread.join(timeout=5)
        return advertised[0]

    def push_request(self, **overrides):
        request = {
            "transfer_id": 9,
            "decode_req_id": "d1",
            "decode_host": "10.0.0.2",
            "decode_handshake_port": 7400,
            "decode_dp_rank": 0,
            "decode_tp_size": 8,
            "dst_block_ids": [1],
            "src_block_ids": [1],
        }
        request.update(overrides)
        return request

    def test_mode_defaults_to_read(self):
        mode = self.connector._transfer_mode_from
        self.assertEqual(mode({}, env_mode=""), "read")
        self.assertEqual(mode({"moriio_mode": "WRITE"}, env_mode=""), "write")
        # The env var wins, so a run can flip modes without a new config.
        self.assertEqual(mode({"moriio_mode": "write"}, env_mode="read"), "read")
        with self.assertRaises(ValueError):
            mode({"moriio_mode": "push"}, env_mode="")

    def test_offsets_are_grouped_by_chunk_pair(self):
        conn = self.make(producer=False)
        groups = conn._group_offsets([1, 5, 6], [6, 2, 3], 10)
        self.assertEqual(
            groups,
            {
                (0, 1): ([10], [20], [10]),
                (1, 0): ([10, 20], [20, 30], [10, 10]),
            },
        )

    def test_a_region_session_refuses_our_own_descriptor(self):
        import types

        conn = self.make(producer=True)
        conn._regions = [types.SimpleNamespace(name="page.0.kv")]
        conn.layer_name_to_local_kv_cache_metadata = {"page.0.kv": [b"ours"]}
        conn.layer_name_to_remote_kv_cache_metadata = {
            "engine": {"page.0.kv": [b"ours"]}
        }
        with self.assertRaises(ValueError):
            conn._region_session("engine", 0, 0, 0)

    def test_the_consumer_asks_its_producer_rank_for_a_push(self):
        import time

        conn = self.make(producer=False)
        conn.request_id_to_transfer_id = {"d1": 77}
        conn._request_write("d1", self.recv_meta([4, 5], [10, 11, 12]))

        ((frames, host, port),) = conn.sent
        self.assertEqual(frames[0], self.constants.WRITE_REQ)
        # Rank 1 of a TP8 producer listens one port above its base.
        self.assertEqual((host, port), ("10.0.0.1", 7302))
        request = self.msgpack.loads(frames[1])
        self.assertEqual(request["transfer_id"], 77)
        self.assertEqual(request["decode_req_id"], "d1")
        self.assertEqual(request["dst_block_ids"], [4, 5])
        # The block holding the producer's generated token stays behind.
        self.assertEqual(request["src_block_ids"], [10, 11])
        self.assertEqual(
            (request["decode_host"], request["decode_handshake_port"]),
            ("10.0.0.2", 7400),
        )
        self.assertAlmostEqual(request["deadline"], time.time() + 600, delta=60)
        self.assertEqual(conn._awaiting_write["d1"][0], request["deadline"])

    def test_the_consumer_refuses_a_short_source_without_asking(self):
        conn = self.make(producer=False)
        conn._request_write("d1", self.recv_meta([4, 5, 6], [10, 11]))
        self.assertEqual(conn.sent, [])
        self.assertEqual(conn._failed_before_read, {"d1"})
        # Rank 1 of the producer still holds the source blocks; let it go.
        self.assertEqual(conn.notified, [(0, "10.0.0.1", 7302)])

    def test_an_unreachable_producer_fails_the_request_not_the_rank(self):
        conn = self.make(producer=False)

        def unreachable(*_args):
            raise RuntimeError("peer gone")

        conn.moriio_wrapper.send_message = unreachable
        conn._request_write("d1", self.recv_meta([4, 5], [10, 11]))
        self.assertEqual(conn._failed_before_read, {"d1"})
        self.assertNotIn("d1", conn._awaiting_write)

    def test_the_producer_writes_its_blocks_into_the_consumers(self):
        conn = self.make(producer=True)
        sessions = [({(0, 0): f"L{i}-00", (0, 1): f"L{i}-01"}, {}) for i in range(2)]
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        request = self.push_request(dst_block_ids=[5, 1], src_block_ids=[2, 3, 7])

        statuses = conn._write_blocks(request, "engine")

        # src 2 -> dst 5 crosses into the consumer's second chunk; src 3 -> dst
        # 1 stays in the first. Local offsets are ours, remote theirs, and src
        # block 7 is never touched.
        self.assertEqual(len(statuses), 4)
        self.assertEqual(
            sorted((s, l, r) for s, l, r, _ in conn.writes),
            sorted(
                [
                    ("L0-01", [16], [8]),
                    ("L0-00", [24], [8]),
                    ("L1-01", [16], [8]),
                    ("L1-00", [24], [8]),
                ]
            ),
        )

    def test_the_producer_refuses_a_short_source(self):
        conn = self.make(producer=True)
        conn._get_or_build_sessions = lambda engine_id: ([], None)
        with self.assertRaises(ValueError):
            conn._write_blocks(
                self.push_request(dst_block_ids=[1, 2], src_block_ids=[1]), "engine"
            )

    def test_a_finished_push_is_reported_and_frees_the_source(self):
        conn = self.make(producer=True)
        statuses = [FakeStatus(), FakeStatus()]
        conn._write_target_ready = lambda request: True
        conn._write_blocks = lambda request, engine_id: statuses
        conn._write_requests.put(self.push_request())

        conn._service_write_requests()
        self.assertIn(9, conn._sending_writes)
        self.assertEqual(conn.done_sending, set())
        self.assertEqual(conn.sent, [])

        for status in statuses:
            status.state = "ok"
        conn._service_write_requests()
        self.assertEqual(conn.done_sending, {9})
        self.assertEqual(conn._sending_writes, {})
        ((frames, host, port),) = conn.sent
        self.assertEqual(frames[0], self.constants.WRITE_DONE)
        self.assertEqual(
            self.msgpack.loads(frames[1]), {"decode_req_id": "d1", "ok": True}
        )
        # Back to rank 1 of the consumer, the rank that asked.
        self.assertEqual((host, port), ("10.0.0.2", 7401))

    def test_a_failed_push_still_frees_the_source(self):
        conn = self.make(producer=True)
        conn._remote_agents = {"10.0.0.2:7400_dp0": {"agent"}}
        conn._write_target_ready = lambda request: True
        conn._write_blocks = lambda request, engine_id: [
            FakeStatus("ok"),
            FakeStatus("failed"),
        ]
        conn._write_requests.put(self.push_request())
        conn._service_write_requests()
        self.assertEqual(conn.done_sending, {9})
        ((frames, _host, _port),) = conn.sent
        self.assertEqual(self.msgpack.loads(frames[1])["ok"], False)
        # Re-handshaken by the next push, in case the consumer restarted.
        self.assertEqual(conn._remote_agents, {})

    def test_a_malformed_push_request_is_dropped_not_raised(self):
        conn = self.make(producer=True)
        for bad in (
            {},
            {"transfer_id": "not-an-id"},
            ["not", "a", "dict"],
            self.push_request(decode_host=None),
        ):
            conn._write_requests.put(bad)
        # Raising here would take down the producer rank's worker loop.
        with self.assertLogs("atom", "ERROR") as logs:
            conn._service_write_requests()
        self.assertEqual(len(logs.output), 4)
        self.assertEqual(conn._pending_writes, [])
        self.assertEqual(conn.sent, [])
        self.assertEqual(conn.done_sending, set())

    def test_a_push_waits_for_the_handshake_but_not_forever(self):
        import time

        conn = self.make(producer=True)
        conn._write_target_ready = lambda request: None
        conn._write_requests.put(self.push_request())
        conn._service_write_requests()
        self.assertEqual(len(conn._pending_writes), 1)
        self.assertEqual(conn.sent, [])

        request, _queued = conn._pending_writes[0]
        conn._pending_writes = [(request, time.monotonic() - 1000)]
        conn._service_write_requests()
        self.assertEqual(conn._pending_writes, [])
        self.assertEqual(conn.done_sending, {9})
        ((frames, _host, _port),) = conn.sent
        self.assertEqual(self.msgpack.loads(frames[1])["ok"], False)

    def test_the_handshake_runs_once_and_off_the_worker_thread(self):
        import types
        from concurrent.futures import Future

        conn = self.make(producer=True)
        future = Future()
        submitted = []
        conn._handshake_executor = types.SimpleNamespace(
            submit=lambda fn, *args: submitted.append(args) or future
        )
        request = self.push_request()

        self.assertIsNone(conn._write_target_ready(request))
        self.assertIsNone(conn._write_target_ready(request))
        self.assertEqual(submitted, [("10.0.0.2", 7400, 8, "10.0.0.2:7400_dp0", 0)])

        future.set_result({"agent"})
        self.assertTrue(conn._write_target_ready(request))
        self.assertEqual(conn._remote_agents["10.0.0.2:7400_dp0"], {"agent"})
        self.assertTrue(conn._write_target_ready(request))
        self.assertEqual(len(submitted), 1)

    def test_a_failed_handshake_is_retried_by_the_next_request(self):
        import types
        from concurrent.futures import Future

        conn = self.make(producer=True)
        futures = [Future(), Future()]
        conn._handshake_executor = types.SimpleNamespace(
            submit=lambda fn, *args: futures.pop(0)
        )
        request = self.push_request()
        first = futures[0]
        self.assertIsNone(conn._write_target_ready(request))
        first.set_exception(RuntimeError("consumer not up"))
        self.assertFalse(conn._write_target_ready(request))
        # Not cached as failed: the next call submits a fresh handshake.
        self.assertIsNone(conn._write_target_ready(request))
        self.assertEqual(futures, [])

    def test_the_consumer_turns_reports_into_finished_and_failed(self):
        import time

        conn = self.make(producer=False)
        meta = self.recv_meta([4], [10])
        now = time.time()
        conn._awaiting_write = {
            "a": (now + 600, meta),
            "b": (now + 600, meta),
            "late": (now - 10_000, meta),
            "just_late": (now - 1, meta),
        }
        conn._write_reports = {"a": True, "b": False, "stray": True}
        done, failed = set(), set()
        with mock.patch.dict(os.environ, {"ATOM_PD_FAILED_WRITE_HOLD_S": "60"}):
            conn._collect_write_reports(done, failed)
        self.assertEqual(done, {"a"})
        # just_late is inside the hold, so a push it started may still land.
        self.assertEqual(failed, {"late"})
        self.assertEqual(set(conn._awaiting_write), {"just_late"})
        self.assertIn("b", conn._held_failures)
        self.assertEqual(conn._write_reports, {})
        # late's WRITE_REQ may never have arrived, so the producer is told.
        self.assertEqual(len(conn.notified), 1)

    def test_a_failed_push_is_reported_only_once_no_write_is_in_flight(self):
        conn = self.make(producer=True)
        in_flight = FakeStatus("progress")
        conn._write_target_ready = lambda request: True
        conn._write_blocks = lambda request, engine_id: [
            FakeStatus("failed"),
            in_flight,
        ]
        conn._write_requests.put(self.push_request())
        conn._service_write_requests()
        self.assertEqual(conn.done_sending, set())
        self.assertEqual(conn.sent, [])

        in_flight.state = "ok"
        conn._service_write_requests()
        self.assertEqual(conn.done_sending, {9})
        ((frames, _host, _port),) = conn.sent
        self.assertEqual(self.msgpack.loads(frames[1])["ok"], False)

    def test_a_failed_read_is_reported_only_once_no_read_is_in_flight(self):
        conn = self.make(producer=False)
        in_flight = FakeStatus("progress")
        conn.request_id_to_transfer_id = {"r": 77}
        conn._recving_transfers = {"r": [FakeStatus("failed"), in_flight]}
        conn._recving_transfers_callback_addr = {"r": ("10.0.0.1", "7302", "p_dp0")}
        self.assertEqual(conn._pop_done_transfers(), (set(), set()))
        self.assertEqual(conn.notified, [])

        in_flight.state = "ok"
        self.assertEqual(conn._pop_done_transfers(), (set(), {"r"}))
        self.assertEqual(conn.notified, [(77, "10.0.0.1", "7302")])
        self.assertEqual(conn._recving_transfers, {})

    def test_a_failed_receive_is_held_before_it_is_reported(self):
        import time

        conn = self.make(producer=False)
        with mock.patch.dict(os.environ, {"ATOM_PD_FAILED_WRITE_HOLD_S": "60"}):
            conn._hold_failure("r")
        failed = set()
        conn._report_held_failures(failed)
        self.assertEqual(failed, set())

        conn._held_failures["r"] = time.monotonic() - 1
        conn._report_held_failures(failed)
        self.assertEqual(failed, {"r"})
        self.assertEqual(conn._held_failures, {})

    def test_the_producer_starts_no_push_past_the_consumers_deadline(self):
        import time

        conn = self.make(producer=True)
        pushed = []
        conn._write_target_ready = lambda request: True
        conn._write_blocks = lambda request, engine_id: pushed.append(request) or []
        conn._write_requests.put(self.push_request(deadline=time.time() - 1))
        conn._service_write_requests()
        self.assertEqual(pushed, [])
        self.assertEqual(conn.done_sending, {9})
        ((frames, _host, _port),) = conn.sent
        self.assertEqual(self.msgpack.loads(frames[1])["ok"], False)

    def test_a_failed_handshake_fails_the_read_instead_of_issuing_it(self):
        import time

        conn = self.make(producer=False)
        issued = []
        conn._issue_read_for_req = lambda req_id, meta: issued.append(req_id)
        meta = self.recv_meta([4], [10])
        meta.remote_engine_id = "10.0.0.1:7301"
        conn._awaiting_handshake = {
            "bad": (time.monotonic() + 300, meta),
            "good": (time.monotonic() + 300, meta),
        }
        conn._ready_requests.put(("bad", meta, RuntimeError("producer gone")))
        conn._ready_requests.put(("good", meta, None))
        with self.assertLogs("atom", "ERROR"):
            conn._issue_ready_reads()
        self.assertEqual(issued, ["good"])
        self.assertEqual(conn._failed_before_read, {"bad"})
        self.assertEqual(conn._awaiting_handshake, {})
        self.assertEqual(len(conn.notified), 1)

    def test_a_read_whose_handshake_never_finishes_is_failed(self):
        import time

        conn = self.make(producer=False)
        issued = []
        conn._issue_read_for_req = lambda req_id, meta: issued.append(req_id)
        conn._awaiting_handshake = {
            "r": (time.monotonic() - 1, self.recv_meta([4], [10]))
        }
        with self.assertLogs("atom", "ERROR"):
            conn._issue_ready_reads()
        self.assertEqual(conn._failed_before_read, {"r"})
        self.assertEqual(len(conn.notified), 1)
        # A handshake finishing after that must not start a read for it.
        conn._ready_requests.put(("r", self.recv_meta([4], [10]), None))
        conn._issue_ready_reads()
        self.assertEqual(issued, [])

    def test_reads_for_one_producer_share_its_handshake(self):
        import types
        from concurrent.futures import Future

        conn = self.make(producer=False)
        conn.transfer_mode = "read"
        submitted, futures = [], []

        def submit(fn, *args):
            submitted.append(args)
            futures.append(Future())
            return futures[-1]

        conn._handshake_executor = types.SimpleNamespace(submit=submit)
        conn.start_load_kv(
            types.SimpleNamespace(
                reqs_to_recv={
                    "r1": self.recv_meta([4], [10]),
                    "r2": self.recv_meta([5], [11]),
                },
                request_id_to_transfer_id={"r1": 1, "r2": 2},
            )
        )
        self.assertEqual(submitted, [("10.0.0.1", 7301, 8, "10.0.0.1:7301_dp0", 0)])
        self.assertEqual(set(conn._awaiting_handshake), {"r1", "r2"})

        futures[0].set_result({"agent"})
        issued = []
        conn._issue_read_for_req = lambda req_id, meta: issued.append(req_id)
        conn._issue_ready_reads()
        self.assertEqual(sorted(issued), ["r1", "r2"])
        self.assertIn("10.0.0.1:7301_dp0", conn._remote_agents)

    def test_a_read_that_fails_part_way_waits_for_what_it_posted(self):
        conn = self.make(producer=False)
        posted = FakeStatus("progress")

        def post_one_then_fail(**_kwargs):
            conn._recving_transfers["r"] = [posted]
            conn._recving_transfers_callback_addr["r"] = ("10.0.0.1", "7302", "p_dp0")
            raise RuntimeError("could not post the rest")

        conn._read_blocks = post_one_then_fail
        meta = self.recv_meta([4, 5], [10, 11])
        meta.remote_engine_id = "10.0.0.1:7301"
        with self.assertLogs("atom", "ERROR"):
            conn._issue_read_for_req("r", meta)
        self.assertEqual(conn._failed_before_read, set())

        posted.state = "ok"
        conn.request_id_to_transfer_id = {"r": 77}
        self.assertEqual(conn._pop_done_transfers(), (set(), {"r"}))

    def test_descriptors_identical_to_ours_are_refused(self):
        conn = self.block_peer([b"L0", b"L1"], [b"L0", b"L1"], remote_blocks=8)
        with self.assertRaises(ValueError):
            conn._get_or_build_sessions("engine")
        self.assertEqual(conn._built_sessions, {})

    def test_a_second_write_req_for_one_transfer_is_not_pushed_twice(self):
        conn = self.make(producer=True)
        pushed = []
        in_flight = FakeStatus("progress")
        conn._write_target_ready = lambda request: True
        conn._write_blocks = lambda request, engine_id: (
            pushed.append(request["decode_req_id"]) or [in_flight]
        )
        conn._write_requests.put(self.push_request())
        conn._service_write_requests()
        conn._write_requests.put(self.push_request(decode_req_id="d2"))
        with self.assertLogs("atom", "WARNING"):
            conn._service_write_requests()
        self.assertEqual(pushed, ["d1"])

        in_flight.state = "ok"
        conn._service_write_requests()
        # The source blocks are released now, so a late repeat must not push.
        conn._write_requests.put(self.push_request(decode_req_id="d3"))
        with self.assertLogs("atom", "ERROR"):
            conn._service_write_requests()
        self.assertEqual(pushed, ["d1"])
        reports = [self.msgpack.loads(frames[1]) for frames, _host, _port in conn.sent]
        self.assertEqual(
            reports,
            [
                {"decode_req_id": "d1", "ok": True},
                {"decode_req_id": "d3", "ok": False},
            ],
        )

    def test_a_push_that_fails_part_way_waits_for_what_it_posted(self):
        conn = self.make(producer=True)
        conn._remote_agents = {"10.0.0.2:7400_dp0": {"agent"}}
        sessions = [({(0, 0): "L0"}, {}), ({(0, 0): "L1"}, {})]
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        posted = FakeStatus("progress")

        def write(szs, local_offsets, remote_offsets, session):
            if session == "L1":
                raise RuntimeError("could not post")
            return posted

        conn.moriio_wrapper.write_remote_data_status = write
        conn._write_target_ready = lambda request: True
        conn._write_requests.put(self.push_request())
        with self.assertLogs("atom", "ERROR"):
            conn._service_write_requests()
        # Layer 0's write may still be reading the source blocks.
        self.assertEqual(conn.done_sending, set())
        self.assertEqual(conn.sent, [])

        posted.state = "ok"
        with self.assertLogs("atom", "ERROR"):
            conn._service_write_requests()
        self.assertEqual(conn.done_sending, {9})
        ((frames, _host, _port),) = conn.sent
        self.assertEqual(self.msgpack.loads(frames[1])["ok"], False)
        self.assertEqual(conn._remote_agents, {})

    def test_a_read_refused_before_any_transfer_releases_the_producer(self):
        conn = self.make(producer=False)
        meta = self.recv_meta([4], [10])
        meta.src_block_skip_factor = 2
        meta.remote_engine_id = "10.0.0.1:7301"
        conn.request_id_to_transfer_id = {"r": 77}
        with self.assertLogs("atom", "ERROR"):
            conn._issue_read_for_req("r", meta)
        self.assertEqual(conn._failed_before_read, {"r"})
        self.assertEqual(conn.notified, [(77, "10.0.0.1", 7302)])

    def block_peer(self, local, remote, remote_blocks):
        """A producer with one block layer, facing a consumer's descriptors."""
        import types

        conn = self.make(producer=True)
        conn.layer_name_to_local_kv_cache_metadata = {"layer_0": local}
        conn.layer_name_to_remote_kv_cache_metadata = {"engine": {"layer_0": remote}}
        conn.remote_moriio_metadata = {
            "engine": types.SimpleNamespace(num_blocks=remote_blocks)
        }
        conn._built_sessions = {}
        conn.moriio_wrapper.get_unpack_memory_metadata = lambda packed: packed
        conn.moriio_wrapper.build_session = lambda local, remote: (local, remote)
        return conn

    def test_sessions_span_pools_of_different_sizes(self):
        # Our pool needs two chunks of 4 blocks while the consumer's three
        # blocks fit in one: P and D size their pools independently.
        conn = self.block_peer([b"L0", b"L1"], [b"R0"], remote_blocks=3)

        ((k_sessions, v_sessions),), _meta = conn._get_or_build_sessions("engine")

        self.assertEqual(k_sessions, {(0, 0): (b"L0", b"R0"), (1, 0): (b"L1", b"R0")})
        self.assertEqual(v_sessions, {})
        # Source block 5 sits in our second chunk, destination 1 in their first.
        self.assertEqual(list(conn._group_offsets([5], [1], 8)), [(1, 0)])

    def test_v_sessions_split_each_end_at_its_own_k_count(self):
        conn = self.block_peer(
            [b"K0", b"K1", b"V0", b"V1"], [b"RK0", b"RV0"], remote_blocks=3
        )

        ((k_sessions, v_sessions),), _meta = conn._get_or_build_sessions("engine")

        self.assertEqual(k_sessions, {(0, 0): (b"K0", b"RK0"), (1, 0): (b"K1", b"RK0")})
        self.assertEqual(v_sessions, {(0, 0): (b"V0", b"RV0"), (1, 0): (b"V1", b"RV0")})

    def test_descriptors_that_do_not_cover_the_peers_pool_are_refused(self):
        # Two descriptors for three blocks at four per chunk: the peer chunked
        # its pool differently, so no offset would land where it points.
        conn = self.block_peer([b"L0", b"L1"], [b"R0", b"R1"], remote_blocks=3)
        with self.assertRaises(ValueError):
            conn._get_or_build_sessions("engine")
        self.assertEqual(conn._built_sessions, {})

    def test_state_is_registered_apart_from_the_block_layout(self):
        conn = self.make(producer=True)
        conn.transfer_mode = "write"
        advertised = self.register(conn, self.hybrid_caches())

        self.assertEqual(
            list(conn.layer_name_to_local_kv_cache_metadata), ["layer_1", "layer_2"]
        )
        self.assertEqual(list(conn._state_tensors), ["layer_0.k", "layer_0.v"])
        # The block geometry comes from the MLA layers, never from the state.
        self.assertEqual(tuple(conn.kv_cache_shape), (16, 1, 4))
        self.assertEqual(conn._kv_layout(), (True, 8))
        self.assertEqual(
            advertised.state_slot_bytes, {"layer_0.k": 48, "layer_0.v": 128}
        )
        self.assertEqual(set(advertised.state_descs), {"layer_0.k", "layer_0.v"})
        self.assertEqual(advertised.num_state_slots, 6)

    def test_a_model_without_state_advertises_none_on_the_wire(self):
        import msgspec

        conn = self.make(producer=True)
        conn.transfer_mode = "write"
        caches = self.hybrid_caches()
        del caches["layer_0"]
        advertised = self.register(conn, caches)
        # Omitted rather than empty, so the handshake is byte-for-byte what a
        # peer without state support sends.
        fields = msgspec.msgpack.decode(msgspec.msgpack.encode(advertised))
        self.assertFalse(
            {"state_descs", "state_slot_bytes", "num_state_slots"} & set(fields)
        )

    def test_read_mode_refuses_per_request_state(self):
        conn = self.make(producer=False)
        conn.transfer_mode = "read"
        with self.assertRaises(NotImplementedError):
            self.register(conn, self.hybrid_caches())

    def test_replayssm_buffers_are_refused(self):
        conn = self.make(producer=True)
        state = self.hybrid_caches()["layer_0"]
        state.replay_buf_k = self.torch.zeros(1)
        with self.assertRaises(NotImplementedError):
            conn._register_state("layer_0", state)
        self.assertEqual(conn._state_tensors, {})

    def test_a_state_slot_that_is_not_one_run_is_refused(self):
        conn = self.make(producer=True)
        state = self.hybrid_caches()["layer_0"]
        state.k_cache = self.torch.zeros((8, 6), dtype=self.torch.uint8).t()
        with self.assertRaises(ValueError):
            conn._register_state("layer_0", state)

    def test_state_tensors_must_agree_on_the_slot_count(self):
        conn = self.make(producer=True)
        state = self.hybrid_caches(slots=6)["layer_0"]
        state.v_cache = self.torch.zeros((5, 2, 4, 4))
        with self.assertRaises(ValueError):
            conn._register_state("layer_0", state)

    def fp8_hybrid(
        self,
        *,
        producer: bool,
        blocks: int = 6,
        slots: int = 4,
        transfer_slots: int = 0,
    ):
        """A registered fp8 MHA + recurrent-state pool; its writes copy memory."""
        import ctypes
        import types

        from atom.kv_transfer.disaggregation.types import KVTransferTensors
        from atom.model_ops.attentions.mha_kv_pool import MhaKvPool

        pool = MhaKvPool(
            layers=2,
            block_size=16,
            num_kv_heads=2,
            head_dim=32,
            kv_dtype=self.torch.float8_e4m3fnuz,
        )
        pool.allocate(blocks, "cpu")
        caches = {"layer_0": self.hybrid_caches(slots)["layer_0"]}
        for row, name in enumerate(("layer_1", "layer_2")):
            k, v = pool.kv_views(row)
            caches[name] = types.SimpleNamespace(
                k_cache=k, v_cache=v, per_request_state=False
            )
        pages = pool.transfer_pages("mha", role_prefix="mha", layers=[1, 2])

        conn = self.make(producer=producer)
        conn._config.state_transfer_slots = transfer_slots

        def write(sizes, local_offsets, remote_offsets, session):
            conn.writes.append(session)
            local, remote = (int(desc.split(b"+")[0]) for desc in session)
            for size, src, dst in zip(sizes, local_offsets, remote_offsets):
                ctypes.memmove(remote + dst, local + src, size)
            return FakeStatus()

        conn.moriio_wrapper.write_remote_data_status = write
        conn.moriio_wrapper.get_unpack_memory_metadata = lambda desc: desc
        conn.moriio_wrapper.build_session = lambda local, remote: (local, remote)
        conn.advertised = self.register(conn, caches, KVTransferTensors(pages=pages))
        conn.planes = dict(pool.region_tensors())
        # As bytes: random ones can spell a NaN, which equals nothing.
        state = caches["layer_0"]
        conn.state = [
            t.view(slots, -1).view(self.torch.uint8)
            for t in (state.k_cache, state.v_cache)
        ]
        return conn

    def test_an_fp8_hybrid_push_carries_the_scales_and_the_state(self):
        producer = self.fp8_hybrid(producer=True)
        consumer = self.fp8_hybrid(producer=False, blocks=8, slots=5)
        producer.remote_moriio_metadata = {"engine": consumer.advertised}
        producer.layer_name_to_remote_kv_cache_metadata = {
            "engine": consumer.layer_name_to_local_kv_cache_metadata
        }
        for tensor in (*producer.planes.values(), *producer.state):
            tensor.random_(1, 256)
        src, dst = [1, 2, 5], [7, 0, 3]

        producer._write_blocks(
            self.push_request(
                src_block_ids=src, dst_block_ids=dst, src_slot_index=1, dst_slot_index=4
            ),
            "engine",
        )

        self.assertEqual(
            {name.split(".")[0] for name in producer.planes},
            {"k", "v", "k_scale", "v_scale"},
        )
        untouched = [b for b in range(8) if b not in dst]
        for name, sent in producer.planes.items():
            got = consumer.planes[name]
            self.assertTrue(self.torch.equal(got[dst], sent[src]), name)
            self.assertFalse(got[untouched].any(), name)
        for sent, got in zip(producer.state, consumer.state):
            self.assertTrue(self.torch.equal(got[4], sent[1]))
            self.assertFalse(got[:4].any())

    def test_an_fp8_hybrid_push_waits_for_the_copy_to_its_transfer_slot(self):
        import types
        from unittest import mock

        # Slots 0-1 are live, 2-3 are transfer slots.
        producer = self.fp8_hybrid(producer=True, slots=4, transfer_slots=2)
        consumer = self.fp8_hybrid(producer=False)
        request = self.push_request(src_slot_index=2, dst_slot_index=0)
        engine_id = producer._write_engine_id(request)
        producer.remote_moriio_metadata = {engine_id: consumer.advertised}
        producer.layer_name_to_remote_kv_cache_metadata = {
            engine_id: consumer.layer_name_to_local_kv_cache_metadata
        }
        producer._write_target_ready = lambda request: True
        self.assertEqual(producer._first_transfer_slot, 2)

        producer._write_requests.put(request)
        producer._service_write_requests()
        self.assertEqual(producer.writes, [])

        copied = types.SimpleNamespace(record=lambda: None, query=lambda: False)
        with mock.patch.object(self.torch.cuda, "Event", lambda: copied):
            producer.note_state_stages({request["transfer_id"]: (0, 2)})
        producer._service_write_requests()
        self.assertEqual(producer.writes, [])

        for tensor in producer.state:
            tensor[2].random_(1, 256)
        copied.query = lambda: True
        producer._service_write_requests()
        for sent, got in zip(producer.state, consumer.state):
            self.assertTrue(self.torch.equal(got[0], sent[2]))

    def test_an_fp8_hybrid_push_without_its_state_slot_writes_nothing(self):
        producer = self.fp8_hybrid(producer=True)
        consumer = self.fp8_hybrid(producer=False)
        producer.remote_moriio_metadata = {"engine": consumer.advertised}
        with self.assertRaises(ValueError):
            producer._write_blocks(self.push_request(), "engine")
        self.assertEqual(producer.writes, [])

        consumer._request_write("d1", self.recv_meta([4], [2]))
        self.assertEqual(consumer.sent, [])

    def test_a_stateless_request_names_no_state_slot(self):
        conn = self.make(producer=False)
        conn._request_write("d1", self.recv_meta([4, 5], [10, 11]))
        ((frames, _host, _port),) = conn.sent
        request = self.msgpack.loads(frames[1])
        self.assertEqual(
            (request["src_slot_index"], request["dst_slot_index"]), (-1, -1)
        )

    def test_the_consumer_names_both_state_slots(self):
        conn = self.make_stateful(self.make(producer=False))
        meta = self.recv_meta([4, 5], [10, 11], local_slot_index=3, remote_slot_index=5)
        conn._request_write("d1", meta)
        ((frames, _host, _port),) = conn.sent
        request = self.msgpack.loads(frames[1])
        # The producer's slot is the source, ours the destination.
        self.assertEqual(request["src_slot_index"], 5)
        self.assertEqual(request["dst_slot_index"], 3)
        self.assertIn("d1", conn._awaiting_write)

    def test_a_stateful_request_without_a_slot_is_refused_before_asking(self):
        conn = self.make_stateful(self.make(producer=False))
        meta = self.recv_meta(
            [4, 5], [10, 11], local_slot_index=3, remote_slot_index=-1
        )
        with self.assertLogs("atom", "ERROR") as logs:
            conn._request_write("d1", meta)
        self.assertIn("refusing to move the KV without it", logs.output[0])
        self.assertEqual(conn.sent, [])
        self.assertEqual(conn._failed_before_read, {"d1"})
        self.assertNotIn("d1", conn._awaiting_write)
        # Rank 1 of the producer still holds the source blocks; let it go.
        self.assertEqual(conn.notified, [(0, "10.0.0.1", 7302)])

    def test_the_producer_writes_the_state_slot_with_the_blocks(self):
        conn = self.make_stateful(self.make(producer=True))
        sessions = self.block_sessions()
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        request = self.push_request(
            dst_block_ids=[5, 1],
            src_block_ids=[2, 3],
            src_slot_index=2,
            dst_slot_index=5,
        )

        statuses = conn._write_blocks(request, "engine")

        # The four block writes as before, then one per state tensor at its slot.
        self.assertEqual(len(statuses), 6)
        self.assertIn(("S-k", [48], [120], [24]), conn.writes)
        self.assertIn(("S-v", [256], [640], [128]), conn.writes)

    def test_the_producer_refuses_a_push_that_names_no_slot(self):
        conn = self.make_stateful(self.make(producer=True))
        sessions = self.block_sessions()
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        with self.assertRaises(ValueError):
            conn._write_blocks(self.push_request(), "engine")
        self.assertEqual(conn.writes, [])

    def test_a_slot_past_the_consumers_pool_is_refused(self):
        conn = self.make_stateful(self.make(producer=True), slots=6)
        sessions = self.block_sessions()
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        request = self.push_request(src_slot_index=2, dst_slot_index=6)
        with self.assertRaises(ValueError):
            conn._write_blocks(request, "engine")
        self.assertEqual(conn.writes, [])

    def test_state_cannot_cross_a_tp_mismatch(self):
        conn = self.make_stateful(self.make(producer=True))
        sessions = self.block_sessions()
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        request = self.push_request(
            src_slot_index=2, dst_slot_index=5, decode_tp_size=4
        )
        with self.assertRaises(ValueError) as caught:
            conn._write_blocks(request, "engine")
        self.assertIn("the consumer runs TP 4", str(caught.exception))
        self.assertEqual(conn.writes, [])

    def test_under_verify_the_report_carries_the_source_digest(self):
        conn = self.make_stateful(self.make(producer=True))
        conn._verify_kv = True
        _desc, _slot_bytes, conv = conn._state_tensors["kda.k"]
        conv[2] = 9
        sessions = self.block_sessions()
        conn._get_or_build_sessions = lambda engine_id: (sessions, None)
        request = self.push_request(src_slot_index=2, dst_slot_index=5)

        conn._write_blocks(request, "engine")
        # Digested from our slot before it is pushed, not from the consumer's.
        self.assertEqual(request["state_digest"], conn._state_digest(2))
        conn._finish_write(request, ok=True)
        ((frames, _host, _port),) = conn.sent
        self.assertEqual(
            self.msgpack.loads(frames[1])["state_digest"], request["state_digest"]
        )

    def stateful_peer(self, conn, **remote):
        """`conn` holding one KDA layer of state, facing a consumer's `remote`."""
        import types

        conn._state_tensors = {
            "kda.k": (b"k-ours", 24, None),
            "kda.v": (b"v-ours", 128, None),
        }
        conn.remote_moriio_metadata = {"engine": types.SimpleNamespace(**remote)}
        conn.moriio_wrapper.get_unpack_memory_metadata = lambda packed: packed
        conn.moriio_wrapper.build_session = lambda local, remote: (local, remote)
        return conn

    def test_state_sessions_pair_each_tensor_with_the_peers(self):
        conn = self.stateful_peer(
            self.make(producer=True),
            state_slot_bytes={"kda.k": 24, "kda.v": 128},
            state_descs={"kda.k": b"k-theirs", "kda.v": b"v-theirs"},
        )
        sessions = conn._get_or_build_state_sessions("engine")
        self.assertEqual(
            sessions,
            [((b"k-ours", b"k-theirs"), 24), ((b"v-ours", b"v-theirs"), 128)],
        )
        # Built once per consumer.
        conn.moriio_wrapper.build_session = None
        self.assertIs(conn._get_or_build_state_sessions("engine"), sessions)

    def test_state_sessions_refuse_a_peer_with_different_state(self):
        descs = {"kda.k": b"k-theirs", "kda.v": b"v-theirs"}
        for remote in (
            {"state_slot_bytes": None, "state_descs": None},
            {"state_slot_bytes": {"kda.k": 24, "kda.v": 64}, "state_descs": descs},
            {"state_slot_bytes": {"kda.k": 24}, "state_descs": descs},
        ):
            with self.subTest(remote=remote):
                conn = self.stateful_peer(self.make(producer=True), **remote)
                with self.assertRaises(ValueError):
                    conn._get_or_build_state_sessions("engine")
                self.assertEqual(conn._built_state_sessions, {})

    def test_state_sessions_refuse_our_own_descriptors(self):
        conn = self.stateful_peer(
            self.make(producer=True),
            state_slot_bytes={"kda.k": 24, "kda.v": 128},
            state_descs={"kda.k": b"k-ours", "kda.v": b"v-theirs"},
        )
        with self.assertRaises(ValueError):
            conn._get_or_build_state_sessions("engine")


class SchedulerSlotTest(unittest.TestCase):
    """Both ends' state slots ride the scheduler's transfer params."""

    @classmethod
    def setUpClass(cls):
        cls.scheduler = moriio_connector.MoRIIOConnectorScheduler

    def make(self, *, producer: bool):
        """A scheduler holding only what `request_finished` and the recv path read."""
        sched = object.__new__(self.scheduler)
        sched.is_producer = producer
        sched.engine_id = "10.0.0.1:7300"
        sched.host_ip = "10.0.0.1"
        sched.handshake_port = 7300
        sched.base_handshake_port = 7300
        sched.tp_size = 8
        sched.dp_rank = 0
        sched._reqs_need_recv = {}
        sched._awaiting_send = set()
        sched.request_id_to_transfer_id = {}
        sched.transfer_id_to_request_id = {}
        return sched

    @staticmethod
    def seq(**attrs):
        import types

        fields = {
            "id": 7,
            "block_table": [1, 2, 3],
            "kv_transfer_params": {},
            "output_tokens": [42],
            "spec_token_ids": None,
        }
        fields.update(attrs)
        return types.SimpleNamespace(**fields)

    def test_the_producer_publishes_its_state_slot(self):
        sched = self.make(producer=True)
        seq = self.seq(state_slot=6)
        sched.request_finished(seq)
        self.assertEqual(seq.kv_transfer_params_output["remote_slot_index"], 6)

    def test_a_model_without_state_publishes_no_slot(self):
        sched = self.make(producer=True)
        seq = self.seq()
        sched.request_finished(seq)
        self.assertEqual(seq.kv_transfer_params_output["remote_slot_index"], -1)

    def test_the_consumer_hands_both_slots_to_its_worker(self):
        sched = self.make(producer=False)
        seq = self.seq(
            state_slot=4,
            kv_transfer_params={
                "do_remote_prefill": True,
                "transfer_id": 9,
                "remote_block_ids": [5, 6, 7],
                "remote_slot_index": 6,
                "remote_host": "10.0.0.1",
                "remote_handshake_port": 7300,
                "tp_size": 8,
            },
        )
        sched.update_state_after_alloc(seq)
        meta = sched.build_connector_meta().reqs_to_recv[7]
        self.assertEqual((meta.local_slot_index, meta.remote_slot_index), (4, 6))
        self.assertEqual(meta.local_block_ids, [1, 2, 3])


class WrapperMessagingTest(unittest.TestCase):
    """The wrapper's control-plane sends and the status-returning write.

    tests/test_transfer_engine.py would cover the wrapper but is skipped
    module-wide, so the socket cache shared by send_notify and send_message is
    pinned here.
    """

    @classmethod
    def setUpClass(cls):
        cls.module = moriio_engine

    def setUp(self):
        import types

        self.sockets = []
        self.fail_next = False

        def make_socket(**kwargs):
            sock = types.SimpleNamespace(path=kwargs["path"], frames=[])

            def send_multipart(frames):
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("peer gone")
                sock.frames.append(frames)

            sock.send_multipart = send_multipart
            self.sockets.append(sock)
            return sock

        self.original = self.module.make_zmq_socket
        self.module.make_zmq_socket = make_socket
        self.wrapper = object.__new__(self.module.MoRIIOWrapper)
        self.wrapper._sockets = {}

    def tearDown(self):
        self.module.make_zmq_socket = self.original

    def test_notify_and_messages_share_one_socket_per_peer(self):
        constants = self.module.MoRIIOConstants
        self.wrapper.send_notify(7, "10.0.0.1", 7302)
        self.wrapper.send_message([constants.WRITE_REQ, b"x"], "10.0.0.1", 7302)
        self.wrapper.send_message([constants.WRITE_DONE, b"y"], "10.0.0.2", 7401)
        self.assertEqual(len(self.sockets), 2)
        self.assertEqual(
            self.sockets[0].frames,
            [[constants.POP_DONE_RECV, b"7"], [constants.WRITE_REQ, b"x"]],
        )

    def test_a_failed_send_drops_the_socket_so_the_next_reconnects(self):
        self.fail_next = True
        with self.assertRaises(RuntimeError):
            self.wrapper.send_message([b"t", b"x"], "10.0.0.1", 7302)
        self.assertEqual(self.wrapper._sockets, {})
        self.wrapper.send_message([b"t", b"y"], "10.0.0.1", 7302)
        self.assertEqual(len(self.sockets), 2)

    def test_the_tracked_write_hands_back_its_status(self):
        import types

        calls = []
        session = types.SimpleNamespace(
            batch_write=lambda *args: calls.append(args) or "status"
        )
        self.wrapper.local_memory_registered = True
        self.wrapper.moriio_engine = types.SimpleNamespace(
            allocate_transfer_uid=lambda: 42
        )
        self.wrapper.transfer_status = []
        status = self.wrapper.write_remote_data_status([8], [16], [24], session)
        self.assertEqual(status, "status")
        # MoRI's order is (local offsets, remote offsets, sizes, uid).
        self.assertEqual(calls, [([16], [24], [8], 42)])
        # Tracked by the caller, not parked on the wrapper's shared list.
        self.assertEqual(self.wrapper.transfer_status, [])


if __name__ == "__main__":
    unittest.main()
