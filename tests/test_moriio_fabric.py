# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for MoRIIO over the fabric (`moriio_backend` `fabric`).

The MoRIIO modules load against the AITER and Triton stand-ins of
`tests/aiter_stub.py` where the GPU stack is absent, so every fabric and
STATE-slot test runs on the CPU CI runner as well as on GPU hosts.
"""

from __future__ import annotations

import ast
import collections
import json
import queue
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import msgpack
import msgspec
import torch
from aiter_stub import atom_without_aiter

from atom.kv_transfer.disaggregation.multi.multi_connector import MultiConnector
from atom.model_engine.kv_block_pool import KVPoolMemory

with atom_without_aiter() as load:
    fabric = load("atom.kv_transfer.disaggregation.moriio.fabric")
    moriio_common = load("atom.kv_transfer.disaggregation.moriio.moriio_common")
    moriio_connector = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")
    # Build the decoder while `moriio_common` is in `sys.modules` so msgspec
    # resolves its postponed (`from __future__ import annotations`) types.
    _META_DECODER = msgspec.msgpack.Decoder(moriio_common.MoRIIOAgentMetadata)

MoRIIOAgentMetadata = moriio_common.MoRIIOAgentMetadata
MoRIIOConnector = moriio_connector.MoRIIOConnector
_Region = moriio_connector._Region

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"


def packed_desc(handle: bytes, vpod: int = 16) -> bytes:
    fields = [b"key", 1, 0, b"bus", 0x1000, 4096, 1, b"", 0, 0, handle, vpod]
    return msgpack.packb(fields + [b"ppod", 0, 4096, {}])


class RepeatedBlocksTest(unittest.TestCase):
    def test_each_repeated_block_once(self):
        self.assertEqual(fabric.repeated_blocks([7, 3, 7, 5, 3, 7]), [3, 7])

    def test_distinct_blocks(self):
        self.assertEqual(fabric.repeated_blocks([4, 1, 9]), [])


class PoolSpanTest(unittest.TestCase):
    def tearDown(self):
        fabric._pool_range = None

    def test_regions_in_the_pool_register_the_whole_pool(self):
        fabric._pool_range = (1000, 500)
        self.assertEqual(fabric.pool_span([(1100, 10), (1300, 50)]), (1000, 500))

    def test_regions_outside_any_pool_register_their_hull(self):
        self.assertEqual(fabric.pool_span([(300, 10), (100, 50)]), (100, 210))

    def test_a_region_outside_the_pool_falls_back_to_the_hull(self):
        fabric._pool_range = (1000, 500)
        with self.assertLogs("atom", "WARNING"):
            self.assertEqual(fabric.pool_span([(1100, 10), (1600, 4)]), (1100, 504))


class DescFabricInfoTest(unittest.TestCase):
    def test_a_handle_and_its_vpod(self):
        self.assertEqual(fabric.desc_fabric_info(packed_desc(b"\x01" * 64)), (True, 16))

    def test_an_all_zero_handle_is_no_handle(self):
        self.assertFalse(fabric.desc_fabric_info(packed_desc(b"\x00" * 64, -1))[0])


class MetadataTest(unittest.TestCase):
    def test_page_layout_survives_the_handshake_encoding(self):
        meta = MoRIIOAgentMetadata(
            engine_id="e",
            agent_metadata=b"a",
            page_desc=b"d",
            region_layout='[["page.0.k", "page", 16, 128, false, 1024]]',
            page_offsets=[0, 16384],
        )
        decoded = msgspec_roundtrip(meta)
        self.assertEqual(decoded.page_desc, b"d")
        self.assertEqual(decoded.region_layout, meta.region_layout)
        self.assertEqual(decoded.page_offsets, meta.page_offsets)

    def test_an_rdma_peer_decodes_without_a_page_layout(self):
        decoded = msgspec_roundtrip(
            MoRIIOAgentMetadata(engine_id="e", agent_metadata=b"a")
        )
        self.assertIsNone(decoded.page_desc)
        self.assertIsNone(decoded.page_offsets)


def msgspec_roundtrip(meta):
    return _META_DECODER.decode(msgspec.msgpack.Encoder().encode(meta))


class FabricPoolMemoryTest(unittest.TestCase):
    def test_one_allocation_outside_torch_statistics(self):
        memory = fabric.FabricPoolMemory()
        self.assertIsInstance(memory, KVPoolMemory)
        self.assertFalse(memory.counted_by_torch)
        self.assertTrue(memory.transport_only)
        self.assertTrue(memory.single_allocation)
        self.assertFalse(memory.shares_blocks)

    def test_allocate_takes_fabric_memory(self):
        pool = torch.zeros(8, dtype=torch.uint8)
        with mock.patch.object(
            fabric, "allocate_fabric_pool", return_value=pool
        ) as alloc:
            self.assertIs(fabric.FabricPoolMemory().allocate(8, "cuda:1"), pool)
        alloc.assert_called_once_with(8, "cuda:1")

    def test_only_the_fabric_backend_provides_the_pool(self):
        memory = MoRIIOConnector.kv_pool_memory(
            SimpleNamespace(use_fabric=True), None, 0
        )
        self.assertIsInstance(memory, fabric.FabricPoolMemory)
        self.assertIsNone(
            MoRIIOConnector.kv_pool_memory(SimpleNamespace(use_fabric=False), None, 0)
        )

    def multi_pool_memory(self, *others):
        """`multi.kv_pool_memory` over moriio fabric and `others` (pool memories)."""
        moriio = SimpleNamespace(
            kv_pool_memory=lambda config, rank: MoRIIOConnector.kv_pool_memory(
                SimpleNamespace(use_fabric=True), config, rank
            )
        )
        multi = MultiConnector.__new__(MultiConnector)
        multi._connectors = [moriio] + [
            SimpleNamespace(kv_pool_memory=lambda config, rank, m=m: m) for m in others
        ]
        return multi.kv_pool_memory(None, 0)

    @staticmethod
    def shared_pool():
        class Shared(KVPoolMemory):
            shares_blocks = True

            def allocate(self, nbytes, device):
                raise AssertionError("not allocated here")

        return Shared()

    def test_alone_the_fabric_pool_is_used(self):
        self.assertIsInstance(self.multi_pool_memory(), fabric.FabricPoolMemory)

    def test_a_pool_another_sub_provides_wins_over_the_fabric_pool(self):
        # moriio then checks at registration that FABRIC can move it.
        shared = self.shared_pool()
        self.assertIs(self.multi_pool_memory(shared), shared)

    def test_two_pools_that_own_their_memory_are_refused(self):
        with self.assertRaisesRegex(ValueError, "at most one"):
            self.multi_pool_memory(self.shared_pool(), self.shared_pool())


class FabricBatchAndSlotTest(unittest.TestCase):
    """CPU coverage for `_page_batch`, `_Region.offset`, STATE slot transfers,
    slotless refusal on both write and read paths, and bounded `_page_digests`."""

    def make_conn(self, *, producer: bool, with_slot: bool = False):
        conn = object.__new__(MoRIIOConnector)
        conn.is_producer = producer
        conn.use_fabric = True
        conn.transfer_mode = "write"
        conn.tp_rank = 1
        conn.tp_size = 8
        conn.dp_rank = 0
        conn.local_ip = "10.0.0.2"
        conn.base_handshake_port = 7400
        conn._verify_kv = False
        conn._regions = None
        conn._state_tensors = {}
        conn._write_timeout_s = 600.0
        conn._awaiting_write = {}
        conn._failed_before_read = set()
        conn.request_id_to_transfer_id = {}
        conn._page_reads = {}
        conn._page_sessions = {}
        conn._verify_page_dst = {}
        conn._recving_transfers = collections.defaultdict(list)
        conn._recving_transfers_callback_addr = {}
        conn._gated_recvs = collections.deque()
        conn._recv_fences = {}
        conn._ready_requests = queue.Queue()
        conn._awaiting_handshake = {}
        conn._handshake_timeout_s = 300.0
        conn._held_failures = {}
        conn._write_reports = {}
        conn._write_reports_lock = threading.Lock()
        conn.done_sending = set()
        conn._done_sending_lock = threading.Lock()
        conn._page_regions = [
            _Region("page.0.k", "page", 0, 128, 16, False, 128),
            _Region("page.1.k_scale", "page", 0, 32, 4, False, 32),
        ]
        conn._page_offsets = [0, 1000]
        conn._has_fabric_slots = with_slot
        remote_offsets = [64, 5000]
        if with_slot:
            conn._page_regions.append(
                _Region("slot.0.state", "slot", 0, 400, 100, False, 400)
            )
            conn._page_offsets.append(2000)
            remote_offsets.append(9000)

        conn.sent = []
        conn.writes = []
        conn.reads = []
        conn.notified = []

        def write(szs, local_offsets, remote_offsets_arg, session):
            conn.writes.append((session, local_offsets, remote_offsets_arg, szs))
            return SimpleNamespace(Succeeded=lambda: True, Failed=lambda: False)

        def read(szs, local_offsets, remote_offsets_arg, session):
            conn.reads.append((session, local_offsets, remote_offsets_arg, szs))
            return SimpleNamespace(Succeeded=lambda: True, Failed=lambda: False)

        conn.moriio_wrapper = SimpleNamespace(
            lock=threading.Lock(),
            send_message=lambda frames, host, port: conn.sent.append(
                (frames, host, port)
            ),
            send_notify=lambda transfer_id, host, port: conn.notified.append(
                (transfer_id, host, port)
            ),
            write_remote_data_status=write,
            read_remote_data=read,
        )
        conn._get_or_build_page_session = lambda engine_id: (
            "pool",
            list(conn._page_regions),
            list(remote_offsets),
        )
        return conn, list(conn._page_regions), remote_offsets

    @staticmethod
    def recv_meta(local, remote, **extra):
        fields = {
            "num_computed_blocks": 0,
            "src_block_skip_factor": 1,
            "local_block_ids": local,
            "remote_block_ids": remote,
            "remote_engine_id": "10.0.0.1:7301",
            "remote_host": "10.0.0.1",
            "remote_handshake_port": 7301,
            "remote_dp_rank": 0,
            "remote_dp_size": 1,
            "tp_size": 8,
            "transfer_id": 0,
            "local_slot_index": -1,
            "remote_slot_index": -1,
        }
        fields.update(extra)
        return SimpleNamespace(**fields)

    def test_a_fabric_batch_never_writes_a_block_twice(self):
        conn, remote, offsets = self.make_conn(producer=True)
        l_offs, r_offs, sizes = conn._page_batch(
            [2, 3, 7], [3, 4, 0], remote, offsets, into_remote=True
        )
        # Blocks 2 and 3 are contiguous on both ends and merge.
        self.assertEqual(l_offs, [32, 112, 1008, 1028])
        self.assertEqual(r_offs, [112, 64, 5012, 5000])
        self.assertEqual(sizes, [32, 16, 8, 4])
        with self.assertRaisesRegex(ValueError, r"remote blocks \[4\] appear more"):
            conn._page_batch([2, 3, 7], [4, 5, 4], remote, offsets, into_remote=True)
        # A read writes the local blocks; a source read twice is allowed.
        conn._page_batch([2, 3, 7], [4, 5, 4], remote, offsets, into_remote=False)
        with self.assertRaisesRegex(ValueError, r"local blocks \[2\] appear more"):
            conn._page_batch([2, 3, 2], [4, 5, 6], remote, offsets, into_remote=False)

    def test_a_fabric_batch_refuses_a_block_outside_the_pool(self):
        conn, remote, offsets = self.make_conn(producer=True)
        with self.assertRaisesRegex(ValueError, "page.0.k: unit 8 is out of range"):
            conn._page_batch([2], [8], remote, offsets, into_remote=True)
        with self.assertRaisesRegex(ValueError, "unit -1 is out of range"):
            conn._page_batch([-1], [2], remote, offsets, into_remote=False)

    def test_a_fabric_batch_moves_the_state_slot_and_refuses_slotless(self):
        conn, remote, offsets = self.make_conn(producer=True, with_slot=True)
        l_offs, r_offs, sizes = conn._page_batch(
            [2],
            [3],
            remote,
            offsets,
            into_remote=True,
            local_slot=1,
            remote_slot=3,
        )
        self.assertEqual(l_offs, [32, 1008, 2100])
        self.assertEqual(r_offs, [112, 5012, 9300])
        self.assertEqual(sizes, [16, 4, 100])
        with self.assertRaisesRegex(ValueError, "slot.0.state: unit -1"):
            conn._page_batch([2], [3], remote, offsets, into_remote=True)

    def test_a_fabric_push_moves_the_slots_the_consumer_named(self):
        consumer, _, _ = self.make_conn(producer=False, with_slot=True)
        meta = self.recv_meta([3], [2], local_slot_index=1, remote_slot_index=3)
        consumer._request_write("d1", meta)
        ((frames, _host, _port),) = consumer.sent
        request = msgpack.loads(frames[1])
        self.assertEqual((request["src_slot_index"], request["dst_slot_index"]), (3, 1))

        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        producer._write_blocks(request, "engine")
        ((session, l_offs, r_offs, sizes),) = producer.writes
        self.assertEqual(session, "pool")
        self.assertEqual(l_offs, [32, 1008, 2300])
        self.assertEqual(r_offs, [112, 5012, 9100])
        self.assertEqual(sizes, [16, 4, 100])

    def test_a_fabric_read_moves_the_slots_it_names(self):
        conn, _, _ = self.make_conn(producer=False, with_slot=True)
        conn.transfer_mode = "read"
        meta = self.recv_meta([2], [3], local_slot_index=1, remote_slot_index=3)
        conn._issue_read_for_req("r", meta)
        ((session, l_offs, r_offs, sizes),) = conn.reads
        self.assertEqual(session, "pool")
        self.assertEqual(l_offs, [32, 1008, 2100])
        self.assertEqual(r_offs, [112, 5012, 9300])
        self.assertEqual(sizes, [16, 4, 100])

    def test_a_fabric_transfer_without_a_slot_is_refused_on_both_paths(self):
        for mode in ("write", "read"):
            conn, _, _ = self.make_conn(producer=False, with_slot=True)
            conn.transfer_mode = mode
            conn.moriio_wrapper.read_remote_data = None  # never reached
            meta = self.recv_meta([3], [2], local_slot_index=1)
            conn.request_id_to_transfer_id = {"r": 77}
            issue = conn._request_write if mode == "write" else conn._issue_read_for_req
            with self.assertLogs("atom", "ERROR") as logs:
                issue("r", meta)
            self.assertIn("refusing to move the KV without it", logs.output[0])
            self.assertEqual(conn.sent, [])
            self.assertEqual(conn._failed_before_read, {"r"})
            self.assertEqual(conn.notified, [(77, "10.0.0.1", 7302)])

    def test_page_digests_match_whole_block_reference(self):
        conn, _, _ = self.make_conn(producer=True)
        g = torch.Generator().manual_seed(7)
        views = [
            torch.randint(0, 256, (10, 32), dtype=torch.uint8, generator=g),
            torch.randint(0, 256, (10, 16), dtype=torch.uint8, generator=g).view(
                torch.bfloat16
            ),
        ]
        conn._page_views = views
        blocks = [4, 1, 7, 2]
        got = conn._page_digests(blocks)
        idx = torch.tensor(blocks, dtype=torch.int64)
        want = []
        for view in views:
            flat = view.index_select(0, idx).reshape(-1).view(torch.uint8)
            weights = torch.arange(flat.numel(), dtype=torch.int64) % 65521 + 1
            want.append(int(torch.sum(flat.to(torch.int64) * weights)))
        self.assertEqual(got, want)

    def test_fabric_refuses_mismatched_tp_size(self):
        # Consumer read path rejects before initiating a background handshake.
        reader, _, _ = self.make_conn(producer=False, with_slot=True)
        reader.transfer_mode = "read"
        reader._handshake_lock = threading.RLock()
        reader._remote_agents = {}
        reader._awaiting_handshake = {}
        handshakes = []
        reader._initiate_background_handshake = lambda *args: handshakes.append(args)
        meta = self.recv_meta(
            [2], [3], tp_size=4, local_slot_index=1, remote_slot_index=3
        )
        metadata = SimpleNamespace(
            reqs_to_recv={"r1": meta}, request_id_to_transfer_id={"r1": 11}
        )
        with self.assertLogs("atom", "ERROR") as logs:
            reader.start_load_kv(metadata)
        self.assertIn("equal TP", logs.output[0])
        self.assertEqual(handshakes, [])
        self.assertEqual(reader._failed_before_read, {"r1"})

        # Read path also refuses a missing STATE slot before handshake.
        slotless = self.recv_meta([2], [3], local_slot_index=1)
        slotless_meta = SimpleNamespace(
            reqs_to_recv={"r1b": slotless}, request_id_to_transfer_id={"r1b": 13}
        )
        with self.assertLogs("atom", "ERROR") as logs:
            reader.start_load_kv(slotless_meta)
        self.assertIn("refusing to move the KV without it", logs.output[0])
        self.assertEqual(handshakes, [])
        self.assertIn("r1b", reader._failed_before_read)

        # Consumer write path refuses before sending WRITE_REQ.
        writer, _, _ = self.make_conn(producer=False, with_slot=True)
        writer.request_id_to_transfer_id = {"r2": 12}
        with self.assertLogs("atom", "ERROR") as logs:
            writer._request_write("r2", meta)
        self.assertIn("equal TP", logs.output[0])
        self.assertEqual(writer.sent, [])
        self.assertEqual(writer._failed_before_read, {"r2"})

        # Producer refuses a push request from a consumer with different TP.
        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        req = {
            "transfer_id": 12,
            "decode_tp_size": 4,
            "dst_block_ids": [2],
            "src_block_ids": [3],
            "src_slot_index": 3,
            "dst_slot_index": 1,
        }
        with self.assertRaisesRegex(ValueError, "equal TP"):
            producer._write_blocks(req, "engine")
        self.assertEqual(producer.writes, [])

    def test_page_session_and_batch_refuse_mismatched_page_offsets(self):
        conn, remote_regions, remote_offsets = self.make_conn(
            producer=True, with_slot=True
        )
        del conn._get_or_build_page_session
        conn._page_desc = packed_desc(b"\x01" * 64)
        conn._page_sessions = {}
        conn.remote_moriio_metadata = {
            "peer": MoRIIOAgentMetadata(
                engine_id="peer",
                agent_metadata=b"a",
                page_desc=packed_desc(b"\x02" * 64),
                region_layout=json.dumps([r.layout() for r in remote_regions]),
                # Missing the trailing slot region's offset.
                page_offsets=remote_offsets[:-1],
            )
        }
        with self.assertRaisesRegex(ValueError, "page_offsets"):
            conn._get_or_build_page_session("peer")
        with self.assertRaises(ValueError):
            conn._page_batch(
                [2],
                [3],
                remote_regions,
                remote_offsets[:-1],
                into_remote=True,
                local_slot=1,
                remote_slot=3,
            )

    def test_vectorized_page_batch_matches_scalar_reference(self):
        """Multi-region PAGE + SLOT batch with contiguous runs, gaps, and empty
        blocks matches an elementwise reference bit for bit."""
        conn, remote_regions, remote_offsets = self.make_conn(
            producer=True, with_slot=True
        )
        # Add an adjacent PAGE region whose boundary touches page.0.k on both
        # ends when block 7 -> block 0 is copied, plus a second SLOT region.
        conn._page_regions.append(
            _Region("slot.1.cursor", "slot", 0, 128, 32, False, 128)
        )
        conn._page_offsets.append(2400)
        remote_regions = list(conn._page_regions)
        remote_offsets = remote_offsets + [9400]

        for lb_ids, rb_ids in (
            ([2, 3, 4, 7, 0, 1], [5, 6, 7, 0, 2, 3]),
            ([], []),
        ):
            got = conn._page_batch(
                lb_ids,
                rb_ids,
                remote_regions,
                remote_offsets,
                into_remote=True,
                local_slot=2,
                remote_slot=1,
            )
            # Scalar reference
            raw_l, raw_r, raw_s = [], [], []
            for local, peer, l_base, r_base in zip(
                conn._page_regions,
                remote_regions,
                conn._page_offsets,
                remote_offsets,
                strict=True,
            ):
                pairs = [(2, 1)] if local.kind == "slot" else list(zip(lb_ids, rb_ids))
                for lb, rb in pairs:
                    lo = l_base + local.offset(lb)
                    ro = r_base + peer.offset(rb)
                    if (
                        raw_l
                        and lo == raw_l[-1] + raw_s[-1]
                        and ro == raw_r[-1] + raw_s[-1]
                    ):
                        raw_s[-1] += local.unit
                    else:
                        raw_l.append(lo)
                        raw_r.append(ro)
                        raw_s.append(local.unit)
            self.assertEqual(got, (raw_l, raw_r, raw_s))

    def test_page_session_caches_peer_layout_until_forgotten(self):
        conn, remote_regions, remote_offsets = self.make_conn(
            producer=True, with_slot=True
        )
        del conn._get_or_build_page_session
        conn._page_desc = packed_desc(b"\x01" * 64)
        conn._handshake_lock = threading.RLock()
        conn._remote_agents = {"peer": {"agent"}}
        conn._built_sessions = {}
        conn._region_sessions = {}
        conn._built_state_sessions = {}
        conn._retired_sessions = []
        conn.layer_name_to_remote_kv_cache_metadata = {}
        conn.remote_moriio_metadata = {
            "peer": MoRIIOAgentMetadata(
                engine_id="peer",
                agent_metadata=b"a",
                page_desc=packed_desc(b"\x02" * 64),
                region_layout=json.dumps([r.layout() for r in remote_regions]),
                page_offsets=list(remote_offsets),
            )
        }
        built = []
        conn.moriio_wrapper.get_unpack_memory_metadata = lambda desc: desc
        conn.moriio_wrapper.build_session = (
            lambda local_md, remote_md: built.append((local_md, remote_md))
            or f"session-{len(built)}"
        )
        parsed = []
        orig_remote_regions = conn._remote_regions

        def counting_remote_regions(engine_id, local):
            parsed.append(engine_id)
            return orig_remote_regions(engine_id, local)

        conn._remote_regions = counting_remote_regions

        first = conn._get_or_build_page_session("peer")
        second = conn._get_or_build_page_session("peer")
        self.assertEqual(first, second)
        self.assertEqual(first[0], "session-1")
        self.assertEqual(len(built), 1)
        self.assertEqual(parsed, ["peer"])

        conn._forget_peer("peer")
        self.assertEqual(conn._retired_sessions, ["session-1"])
        self.assertEqual(conn._page_sessions, {})

        conn._remote_agents["peer"] = {"agent-restarted"}
        conn.remote_moriio_metadata["peer"] = MoRIIOAgentMetadata(
            engine_id="peer",
            agent_metadata=b"a2",
            page_desc=packed_desc(b"\x03" * 64),
            region_layout=json.dumps([r.layout() for r in remote_regions]),
            page_offsets=list(remote_offsets),
        )
        rebuilt = conn._get_or_build_page_session("peer")
        self.assertEqual(rebuilt[0], "session-2")
        self.assertEqual(len(built), 2)
        self.assertEqual(parsed, ["peer", "peer"])

    def test_consumer_waits_for_stream_fence_before_transfer(self):
        class Gate:
            def __init__(self) -> None:
                self.ready = False

            def query(self) -> bool:
                return self.ready

        # 1. Write mode holds WRITE_REQ until the stream fence completes.
        writer, _, _ = self.make_conn(producer=False, with_slot=True)
        gate = Gate()
        writer._record_recv_fence = lambda: gate
        meta = self.recv_meta([3], [2], local_slot_index=1, remote_slot_index=3)
        writer.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"w1": meta}, request_id_to_transfer_id={"w1": 91}
            )
        )
        self.assertEqual(writer.sent, [])
        writer.get_finished()
        self.assertEqual(writer.sent, [])

        # Even if a later empty step replaces request_id_to_transfer_id, the
        # gated receive keeps its transfer_id when the fence completes.
        writer.start_load_kv(
            SimpleNamespace(reqs_to_recv={}, request_id_to_transfer_id={})
        )
        self.assertEqual(writer.sent, [])
        gate.ready = True
        writer.get_finished()
        ((frames, _host, _port),) = writer.sent
        pushed = msgpack.loads(frames[1])
        self.assertEqual(pushed["transfer_id"], 91)
        self.assertEqual((pushed["src_slot_index"], pushed["dst_slot_index"]), (3, 1))

        # 2. Read mode with an unhandshaken peer starts the handshake right away
        #    but still holds _read_blocks until the fence completes.
        reader, _, _ = self.make_conn(producer=False, with_slot=True)
        reader.transfer_mode = "read"
        reader._handshake_lock = threading.RLock()
        reader._handshake_timeout_s = 300.0
        reader._remote_agents = {}
        reader._awaiting_handshake = {}
        reader._ready_requests = queue.Queue()
        read_gate = Gate()
        reader._record_recv_fence = lambda: read_gate
        handshakes = []
        reader._initiate_background_handshake = (
            lambda req_id, remote_id, m: handshakes.append((req_id, remote_id))
        )
        rmeta = self.recv_meta([2], [3], local_slot_index=1, remote_slot_index=3)
        reader.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"r1": rmeta}, request_id_to_transfer_id={"r1": 92}
            )
        )
        self.assertEqual(handshakes, [("r1", "10.0.0.1:7301")])
        self.assertEqual(reader.reads, [])

        # Handshake completes before the decode forward fence does.
        reader._remote_agents["10.0.0.1:7301_dp0"] = {"agent"}
        reader._ready_requests.put(("r1", rmeta, None))
        reader.get_finished()
        self.assertEqual(reader.reads, [])

        read_gate.ready = True
        out = reader.get_finished()
        self.assertEqual(len(reader.reads), 1)
        self.assertEqual(out.finished_recving, {"r1"})
        self.assertEqual(reader.notified, [(92, "10.0.0.1", "7302")])

    def test_v41_backend_publishes_state_slots_for_moriio(self):
        from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
            V41PoolGeometry,
        )

        with atom_without_aiter() as load_mod:
            v41_cache = load_mod("atom.model_ops.attentions.deepseek_v41.cache")
            v41_backend = load_mod("atom.model_ops.attentions.deepseek_v41.backend")
        geo = V41PoolGeometry(
            2, ((0, 1),), 32, 32, 128, 32, layer_ratios=(1,), index_topk=4
        )
        cache = v41_cache.PagedAttentionCache(geo, 8, 4, "cpu")
        builder_cls = v41_backend.DeepseekV41MetadataBuilder
        builder = builder_cls.__new__(builder_cls)
        builder.cache = cache
        builder.model_runner = SimpleNamespace(
            config=SimpleNamespace(
                kv_transfer_config={
                    "kv_connector": "moriio",
                    "moriio_backend": "fabric",
                    "kv_role": "kv_consumer",
                    "moriio_mode": "write",
                },
                tensor_parallel_size=2,
            ),
            state_runtime=SimpleNamespace(checkpoint_spec=None),
        )
        transfer = builder.get_kv_transfer_tensors()
        self.assertEqual(transfer.num_slots, 4)
        self.assertEqual(
            sum(r.unit_bytes for r in transfer.slot_regions), geo.state_bytes
        )
        for region, (_, view) in zip(transfer.slot_regions, cache.state_regions):
            self.assertFalse(region.reverse_indexed)
            for slot in range(4):
                self.assertEqual(region.unit_addr(slot), view[slot].data_ptr())

        builder.model_runner.config.kv_transfer_config = {"kv_connector": "lmcache_mp"}
        self.assertEqual(builder.get_kv_transfer_tensors().slot_regions, [])


class ConnectorWiringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = CONNECTOR.read_text()

    def segment(self, name: str) -> str:
        tree = ast.parse(self.source)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return ast.get_source_segment(self.source, node) or ""
        raise AssertionError(f"{name} not found")

    def test_fabric_never_creates_rdma_next_to_it(self):
        init = self.segment("__init__")
        self.assertIn("if self.use_fabric:", init)
        self.assertIn("self._create_fabric_backend", init)
        self.assertIn("else:\n            self._create_rdma_backend", init)

    def test_a_missing_copy_kernel_is_an_error(self):
        body = self.segment("_create_fabric_backend")
        self.assertIn("from mori.io import FabricBackendConfig", body)
        self.assertIn('simplefilter("error", RuntimeWarning)', body)

    def test_fabric_backend_config_is_not_imported_at_module_top_level(self):
        tree = ast.parse(self.source)
        top_imports = [
            alias.name
            for node in tree.body
            for sub in (
                [node]
                if isinstance(node, ast.ImportFrom)
                else (
                    [s for s in node.body if isinstance(s, ast.ImportFrom)]
                    if isinstance(node, ast.If)
                    else []
                )
            )
            for alias in sub.names
        ]
        self.assertNotIn("FabricBackendConfig", top_imports)

    def test_the_pool_is_registered_once_and_checked_for_a_handle(self):
        body = self.segment("_register_pages")
        self.assertEqual(body.count("register_local_buffer"), 1)
        self.assertIn("if not has_handle:", body)

    def test_both_directions_take_the_page_path(self):
        self.assertIn("self._write_pages(", self.segment("_write_blocks"))
        self.assertIn("self._get_or_build_page_session(", self.segment("_read_blocks"))

    def test_the_peer_layout_is_compared_before_a_session(self):
        body = self.segment("_get_or_build_page_session")
        self.assertLess(
            body.index("self._remote_regions("), body.index("build_session")
        )
        self.assertIn("our own PAGE descriptor", body)

    def test_a_failed_read_post_leaves_no_stats_behind(self):
        body = self.segment("_read_blocks")
        self.assertLess(
            body.index("self.moriio_wrapper.read_remote_data("),
            body.index("self._page_reads[request_id] ="),
        )


if __name__ == "__main__":
    unittest.main()
