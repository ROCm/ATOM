# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for MoRIIO over the fabric (`moriio_backend` `fabric`).

The MoRIIO modules load against the AITER and Triton stand-ins of
`tests/aiter_stub.py` where the GPU stack is absent, so every fabric and
STATE-slot test runs on the CPU CI runner as well as on GPU hosts.
"""

from __future__ import annotations

import collections
import json
import queue
import sys
import threading
import time
import types
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import msgpack
import msgspec
import torch
from aiter_stub import atom_without_aiter

from atom.kv_transfer.disaggregation.types import (
    KVTransferRegion,
    KVTransferTensors,
    PageRegion,
)
from atom.model_engine.kv_block_pool import KVPoolMemory

with atom_without_aiter() as load:
    fabric = load("atom.kv_transfer.disaggregation.moriio.fabric")
    moriio_common = load("atom.kv_transfer.disaggregation.moriio.moriio_common")
    moriio_connector = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")
    _META_DECODER = msgspec.msgpack.Decoder(moriio_common.MoRIIOAgentMetadata)

MoRIIOAgentMetadata = moriio_common.MoRIIOAgentMetadata
MoRIIOConstants = moriio_common.MoRIIOConstants
MoRIIOConnector = moriio_connector.MoRIIOConnector
MoRIIOConnectorScheduler = moriio_connector.MoRIIOConnectorScheduler
_Region = moriio_connector._Region


def packed_desc(handle: bytes, vpod: int = 16) -> bytes:
    fields = [b"key", 1, 0, b"bus", 0x1000, 4096, 1, b"", 0, 0, handle, vpod]
    return msgpack.packb(fields + [b"ppod", 0, 4096, {}])


def msgspec_roundtrip(meta):
    return _META_DECODER.decode(msgspec.msgpack.Encoder().encode(meta))


class FabricPrimitivesAndConfigTest(unittest.TestCase):
    def tearDown(self):
        fabric._pool_range = None

    def test_repeated_blocks_and_desc_fabric_info(self):
        self.assertEqual(fabric.repeated_blocks([7, 3, 7, 5, 3, 7]), [3, 7])
        self.assertEqual(fabric.repeated_blocks([4, 1, 9]), [])
        self.assertEqual(fabric.desc_fabric_info(packed_desc(b"\x01" * 64)), (True, 16))
        self.assertFalse(fabric.desc_fabric_info(packed_desc(b"\x00" * 64, -1))[0])

    def test_pool_span_covers_pool_hull_and_refuses_out_of_pool(self):
        self.assertEqual(fabric.pool_span([(300, 10), (100, 50)]), (100, 210))
        fabric._pool_range = (1000, 500)
        self.assertEqual(fabric.pool_span([(1100, 10), (1300, 50)]), (1000, 500))
        with self.assertRaisesRegex(RuntimeError, "not all inside the fabric KV pool"):
            fabric.pool_span([(1100, 10), (1600, 4)])

    def test_metadata_roundtrip_with_and_without_page_layout(self):
        meta = MoRIIOAgentMetadata(
            engine_id="e",
            agent_metadata=b"a",
            page_desc=b"d",
            region_layout='[["page.0.k", "page", 16, 128, false, 1024]]',
            page_offsets=[0, 16384],
        )
        decoded = msgspec_roundtrip(meta)
        self.assertEqual(
            (decoded.page_desc, decoded.region_layout, decoded.page_offsets),
            (b"d", meta.region_layout, [0, 16384]),
        )
        rdma = msgspec_roundtrip(
            MoRIIOAgentMetadata(engine_id="e", agent_metadata=b"a")
        )
        self.assertEqual((rdma.page_desc, rdma.page_offsets), (None, None))

    def test_backend_and_topology_validation(self):
        self.assertFalse(fabric.is_fabric_backend({}))
        self.assertFalse(fabric.is_fabric_backend({"moriio_backend": "RDMA"}))
        self.assertTrue(fabric.is_fabric_backend({"moriio_backend": "Fabric"}))
        with self.assertRaisesRegex(ValueError, "must be 'rdma' or 'fabric'"):
            fabric.is_fabric_backend({"moriio_backend": "fabirc"})

        base = {
            "kv_transfer_config": {
                "kv_connector": "moriio",
                "moriio_backend": "fabric",
            },
            "pipeline_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "sequence_parallel_size": 1,
            "tensor_parallel_size": 8,
            "parallel_config": SimpleNamespace(
                data_parallel_size=1, data_parallel_rank=0
            ),
            "state_transfer_slots": 0,
        }
        fabric.validate_fabric_config(SimpleNamespace(**base))
        for bad_field in (
            "pipeline_parallel_size",
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
            "sequence_parallel_size",
        ):
            with self.assertRaisesRegex(ValueError, bad_field):
                MoRIIOConnectorScheduler(SimpleNamespace(**{**base, bad_field: 2}))

    def test_fabric_pool_memory_and_allocate_fabric_pool(self):
        memory = fabric.FabricPoolMemory()
        self.assertIsInstance(memory, KVPoolMemory)
        self.assertEqual(
            (
                memory.counted_by_torch,
                memory.transport_only,
                memory.single_allocation,
                memory.shares_blocks,
            ),
            (False, True, True, False),
        )
        self.assertIsInstance(
            MoRIIOConnector.kv_pool_memory(SimpleNamespace(use_fabric=True), None, 0),
            fabric.FabricPoolMemory,
        )
        self.assertIsNone(
            MoRIIOConnector.kv_pool_memory(SimpleNamespace(use_fabric=False), None, 0)
        )

        fake_io = types.ModuleType("mori.io")
        fake_mori = types.ModuleType("mori")
        fake_mori.io = fake_io
        buf = torch.ones(16, dtype=torch.uint8)
        calls = []
        fake_io.fabric_alloc = lambda n, d: calls.append((n, d)) or 0x4000
        fake_io.fabric_free = lambda ptr: None
        with (
            mock.patch.dict(sys.modules, {"mori": fake_mori, "mori.io": fake_io}),
            mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
            mock.patch.object(torch, "as_tensor", return_value=buf),
        ):
            self.assertIs(memory.allocate(16, "cuda:2"), buf)
            self.assertEqual(
                (int(buf.sum()), calls, fabric._pool_range),
                (0, [(16, 2)], (0x4000, 16)),
            )
            fake_io.fabric_alloc = lambda n, d: 0
            with self.assertRaisesRegex(RuntimeError, "fabric_alloc failed"):
                fabric.allocate_fabric_pool(16, "cuda:2")


class FabricBatchAndSlotTest(unittest.TestCase):
    """CPU coverage for `_page_batch`, `_Region.offset`, STATE slot transfers,
    slotless refusal, stream fences, and bounded `_page_digests`."""

    def make_conn(self, *, producer: bool, with_slot: bool = False):
        conn = object.__new__(MoRIIOConnector)
        conn.__dict__.update(
            is_producer=producer,
            use_fabric=True,
            transfer_mode="write",
            tp_rank=1,
            tp_size=8,
            dp_rank=0,
            local_ip="10.0.0.2",
            base_handshake_port=7400,
            _verify_kv=False,
            _transfer_stats=False,
            _regions=None,
            _state_tensors={},
            _write_timeout_s=600.0,
            _awaiting_write={},
            _failed_before_read=set(),
            request_id_to_transfer_id={},
            _page_reads={},
            _read_arrived={},
            _page_sessions={},
            _verify_page_dst={},
            _write_page_digests={},
            _write_state_digests={},
            _recving_transfers=collections.defaultdict(list),
            _recving_transfers_callback_addr={},
            _gated_recvs=collections.deque(),
            _recv_fences={},
            _ready_requests=queue.Queue(),
            _awaiting_handshake={},
            _handshake_timeout_s=300.0,
            _handshake_lock=threading.RLock(),
            _remote_agents={},
            _held_failures={},
            _write_reports={},
            _write_reports_lock=threading.Lock(),
            done_sending=set(),
            _done_sending_lock=threading.Lock(),
            _page_offsets=[0, 1000],
            _has_fabric_slots=with_slot,
            sent=[],
            writes=[],
            reads=[],
            notified=[],
        )
        # Local pool has 8 blocks; peer has 16 (distinct totals catch region swaps).
        conn._page_regions = [
            _Region("page.0.k", "page", 0, 128, 16, False, 128),
            _Region("page.1.k_scale", "page", 0, 32, 4, False, 32),
        ]
        remote_regions = [
            _Region("page.0.k", "page", 0, 256, 16, False, 128),
            _Region("page.1.k_scale", "page", 0, 64, 4, False, 32),
        ]
        remote_offsets = [64, 5000]
        if with_slot:
            conn._page_regions.append(
                _Region("slot.0.state", "slot", 0, 400, 100, False, 400)
            )
            remote_regions.append(
                _Region("slot.0.state", "slot", 0, 800, 100, False, 400)
            )
            conn._page_offsets.append(2000)
            remote_offsets.append(9000)

        ok_status = SimpleNamespace(Succeeded=lambda: True, Failed=lambda: False)
        conn.moriio_wrapper = SimpleNamespace(
            lock=threading.Lock(),
            send_message=lambda frames, host, port: conn.sent.append(
                (frames, host, port)
            ),
            send_notify=lambda tid, host, port: conn.notified.append((tid, host, port)),
            write_remote_data_status=lambda szs, lo, ro, s: conn.writes.append(
                (s, lo, ro, szs)
            )
            or ok_status,
            read_remote_data=lambda szs, lo, ro, s: conn.reads.append((s, lo, ro, szs))
            or ok_status,
        )
        conn._get_or_build_page_session = lambda eid: (
            "pool",
            list(remote_regions),
            list(remote_offsets),
        )
        return conn, remote_regions, remote_offsets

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

    def test_fabric_batch_dedup_bounds_and_reverse_refusal(self):
        conn, remote, offsets = self.make_conn(producer=True)
        self.assertEqual(
            conn._page_batch([2, 3, 7], [3, 4, 12], remote, offsets, into_remote=True),
            ([32, 112, 1008, 1028], [112, 256, 5012, 5048], [32, 16, 8, 4]),
        )
        with self.assertRaisesRegex(ValueError, r"remote blocks \[4\] appear more"):
            conn._page_batch([2, 3, 7], [4, 5, 4], remote, offsets, into_remote=True)
        conn._page_batch([2, 3, 7], [4, 5, 4], remote, offsets, into_remote=False)
        with self.assertRaisesRegex(ValueError, r"local blocks \[2\] appear more"):
            conn._page_batch([2, 3, 2], [4, 5, 6], remote, offsets, into_remote=False)
        for lb, rb, msg in (
            ([2], [16], "unit 16"),
            ([8], [2], "unit 8"),
            ([-1], [2], "unit -1"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                conn._page_batch(lb, rb, remote, offsets, into_remote=True)
        rev = [_Region("page.0.k", "page", 0, 256, 16, True, 128), remote[1]]
        with self.assertRaisesRegex(ValueError, "forward only"):
            conn._page_batch([2], [3], rev, offsets, into_remote=True)

    def test_state_slot_batch_push_read_and_slotless_refusal(self):
        conn, remote, offsets = self.make_conn(producer=True, with_slot=True)
        self.assertEqual(
            conn._page_batch(
                [2],
                [11],
                remote,
                offsets,
                into_remote=True,
                local_slot=1,
                remote_slot=5,
            ),
            ([32, 1008, 2100], [240, 5044, 9500], [16, 4, 100]),
        )
        with self.assertRaisesRegex(ValueError, "slot.0.state: unit -1"):
            conn._page_batch([2], [3], remote, offsets, into_remote=True)

        consumer, _, _ = self.make_conn(producer=False, with_slot=True)
        consumer._request_write(
            "d1", self.recv_meta([3], [2], local_slot_index=1, remote_slot_index=3)
        )
        request = msgpack.loads(consumer.sent[0][0][1])
        self.assertEqual((request["src_slot_index"], request["dst_slot_index"]), (3, 1))
        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        producer._write_blocks(request, "engine")
        self.assertEqual(
            producer.writes,
            [("pool", [32, 1008, 2300], [112, 5012, 9100], [16, 4, 100])],
        )

        reader, _, _ = self.make_conn(producer=False, with_slot=True)
        reader.transfer_mode = "read"
        reader._remote_agents["10.0.0.1:7301_dp0"] = {"agent"}
        rmeta = self.recv_meta([2], [10], local_slot_index=1, remote_slot_index=5)
        reader.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"r": rmeta}, request_id_to_transfer_id={"r": 7}
            )
        )
        self.assertEqual(
            reader.reads, [("pool", [32, 1008, 2100], [224, 5040, 9500], [16, 4, 100])]
        )

        for mode in ("write", "read"):
            c, _, _ = self.make_conn(producer=False, with_slot=True)
            c.transfer_mode = mode
            c.moriio_wrapper.read_remote_data = None
            step = SimpleNamespace(
                reqs_to_recv={"r": self.recv_meta([3], [2], local_slot_index=1)},
                request_id_to_transfer_id={"r": 77},
            )
            with self.assertLogs("atom", "ERROR") as logs:
                c.start_load_kv(step)
            self.assertIn("refusing to move the KV without it", logs.output[0])
            self.assertEqual(
                (c.sent, c._failed_before_read, c.notified),
                ([], {"r"}, [(77, "10.0.0.1", 7302)]),
            )

    def test_page_digests_and_tp_mismatch_refusals(self):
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
        idx = torch.tensor(blocks, dtype=torch.int64)
        want = [
            int(
                torch.sum(
                    v.index_select(0, idx).reshape(-1).view(torch.uint8).to(torch.int64)
                    * (
                        torch.arange(
                            v[0].numel() * v.element_size() * len(blocks),
                            dtype=torch.int64,
                        )
                        % 65521
                        + 1
                    )
                )
            )
            for v in views
        ]
        self.assertEqual(conn._page_digests(blocks), want)

        for bad_tp in (4, 0):
            meta = self.recv_meta(
                [2], [3], tp_size=bad_tp, local_slot_index=1, remote_slot_index=3
            )
            for mode in ("read", "write"):
                c, _, _ = self.make_conn(producer=False, with_slot=True)
                c.transfer_mode = mode
                hs = []
                c._initiate_background_handshake = lambda *a, h=hs: h.append(a)
                with self.assertLogs("atom", "ERROR") as logs:
                    c.start_load_kv(
                        SimpleNamespace(
                            reqs_to_recv={"r": meta},
                            request_id_to_transfer_id={"r": 11},
                        )
                    )
                self.assertIn("equal TP", logs.output[0])
                self.assertEqual((hs, c.sent, c._failed_before_read), ([], [], {"r"}))

        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        for bad_tp in (4, 0, None):
            with self.assertRaisesRegex(ValueError, "equal TP"):
                producer._write_blocks(
                    {
                        "transfer_id": 12,
                        "decode_tp_size": bad_tp,
                        "dst_block_ids": [2],
                        "src_block_ids": [3],
                        "src_slot_index": 3,
                        "dst_slot_index": 1,
                    },
                    "engine",
                )

    def test_vectorized_page_batch_matches_scalar_reference(self):
        conn, remote_regions, remote_offsets = self.make_conn(
            producer=True, with_slot=True
        )
        conn._page_regions.append(
            _Region("slot.1.cursor", "slot", 0, 128, 32, False, 128)
        )
        remote_regions.append(_Region("slot.1.cursor", "slot", 0, 256, 32, False, 128))
        conn._page_offsets.append(2400)
        remote_offsets = remote_offsets + [9400]

        for lb_ids, rb_ids in (([2, 3, 4, 7, 0, 1], [5, 6, 7, 0, 12, 13]), ([], [])):
            got = conn._page_batch(
                lb_ids,
                rb_ids,
                remote_regions,
                remote_offsets,
                into_remote=True,
                local_slot=2,
                remote_slot=1,
            )
            raw_l, raw_r, raw_s = [], [], []
            for local, peer, l_base, r_base in zip(
                conn._page_regions,
                remote_regions,
                conn._page_offsets,
                remote_offsets,
                strict=True,
            ):
                for lb, rb in (
                    [(2, 1)] if local.kind == "slot" else list(zip(lb_ids, rb_ids))
                ):
                    lo, ro = l_base + local.offset(lb), r_base + peer.offset(rb)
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

    def test_consumer_stream_fence_async_read_and_peer_eviction(self):
        bare, _, _ = self.make_conn(producer=False)
        self.assertIsNone(bare._record_recv_fence())
        recorded = []
        fake_ev = SimpleNamespace(record=lambda s: recorded.append(s))
        bare._cuda_device = 3
        with (
            mock.patch.object(torch.cuda, "Event", return_value=fake_ev),
            mock.patch.object(
                torch.cuda, "current_stream", side_effect=lambda d: f"s-{d}"
            ),
        ):
            self.assertIs(bare._record_recv_fence(), fake_ev)
        self.assertEqual(recorded, ["s-3"])

        writer, _, _ = self.make_conn(producer=False, with_slot=True)
        wgate = SimpleNamespace(ready=False, query=lambda: wgate.ready)
        writer._record_recv_fence = lambda: wgate
        meta = self.recv_meta([3], [2], local_slot_index=1, remote_slot_index=3)
        writer.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"w1": meta}, request_id_to_transfer_id={"w1": 91}
            )
        )
        writer.start_load_kv(
            SimpleNamespace(reqs_to_recv={}, request_id_to_transfer_id={})
        )
        self.assertEqual(writer.sent, [])
        wgate.ready = True
        writer.get_finished()
        self.assertEqual(msgpack.loads(writer.sent[0][0][1])["transfer_id"], 91)

        reader, _, _ = self.make_conn(producer=False, with_slot=True)
        reader.transfer_mode = "read"
        reader.__dict__.update(
            _built_sessions={},
            _region_sessions={},
            _built_state_sessions={},
            _retired_sessions=[],
            remote_moriio_metadata={},
            layer_name_to_remote_kv_cache_metadata={},
        )
        pending = SimpleNamespace(
            done=False, Succeeded=lambda: pending.done, Failed=lambda: False
        )
        reader.moriio_wrapper.read_remote_data = (
            lambda szs, lo, ro, s: reader.reads.append(s) or pending
        )
        handshakes = []
        reader._initiate_background_handshake = (
            lambda req_id, rid, m: handshakes.append((req_id, rid))
        )

        g1 = SimpleNamespace(ready=False, query=lambda: g1.ready)
        reader._record_recv_fence = lambda: g1
        m1 = self.recv_meta([2], [3], local_slot_index=1, remote_slot_index=3)
        reader.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"r1": m1}, request_id_to_transfer_id={"r1": 92}
            )
        )
        reader._remote_agents["10.0.0.1:7301_dp0"] = {"agent"}
        reader._ready_requests.put(("r1", m1, None))
        reader.get_finished()
        self.assertEqual(reader.reads, [])
        g1.ready = True
        self.assertEqual(reader.get_finished().finished_recving, set())
        reader.start_load_kv(
            SimpleNamespace(reqs_to_recv={}, request_id_to_transfer_id={})
        )
        pending.done = True
        self.assertEqual(reader.get_finished().finished_recving, {"r1"})
        self.assertEqual(reader.notified, [(92, "10.0.0.1", "7302")])
        self.assertNotIn("r1", reader.request_id_to_transfer_id)

        g2 = SimpleNamespace(ready=False, query=lambda: g2.ready)
        reader._record_recv_fence = lambda: g2
        m2 = self.recv_meta([4], [5], local_slot_index=1, remote_slot_index=3)
        reader.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"r2": m2}, request_id_to_transfer_id={"r2": 93}
            )
        )
        reader._forget_peer("10.0.0.1:7301_dp0")
        g2.ready = True
        reader.get_finished()
        self.assertEqual(
            (handshakes[-1], reader._failed_before_read),
            (("r2", "10.0.0.1:7301"), set()),
        )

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
        builder = v41_backend.DeepseekV41MetadataBuilder.__new__(
            v41_backend.DeepseekV41MetadataBuilder
        )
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
        self.assertEqual(
            (transfer.num_slots, sum(r.unit_bytes for r in transfer.slot_regions)),
            (4, geo.state_bytes),
        )
        for region, (_, view) in zip(transfer.slot_regions, cache.state_regions):
            self.assertFalse(region.reverse_indexed)
            for slot in range(4):
                self.assertEqual(region.unit_addr(slot), view[slot].data_ptr())
        builder.model_runner.config.kv_transfer_config = {"kv_connector": "lmcache_mp"}
        self.assertEqual(builder.get_kv_transfer_tensors().slot_regions, [])


class ConnectorBehaviourWiringTest(unittest.TestCase):
    def test_create_fabric_backend_promotes_fabric_copy_warning_only(self):
        fake_io = types.ModuleType("mori.io")
        fake_mori = types.ModuleType("mori")
        fake_mori.io = fake_io
        fake_io.FabricBackendConfig = lambda s, e: ("fabric_cfg", s, e)
        calls = []
        conn = object.__new__(MoRIIOConnector)
        conn.transfer_mode = "write"
        conn.moriio_wrapper = SimpleNamespace(
            set_backend_type=lambda bt, cfg: calls.append((bt, cfg))
        )
        with (
            mock.patch.dict(sys.modules, {"mori": fake_mori, "mori.io": fake_io}),
            mock.patch.object(
                moriio_connector,
                "BackendType",
                SimpleNamespace(FABRIC="FABRIC", RDMA="RDMA"),
                create=True,
            ),
        ):
            conn._create_fabric_backend(
                {"fabric_num_streams": 32, "fabric_num_events": 16}
            )
            self.assertEqual(calls, [("FABRIC", ("fabric_cfg", 32, 16))])
            conn.moriio_wrapper.set_backend_type = lambda bt, cfg: warnings.warn(
                "unrelated", RuntimeWarning
            )
            conn._create_fabric_backend({})
            conn.moriio_wrapper.set_backend_type = lambda bt, cfg: warnings.warn(
                "Failed to load fabric_copy kernel", RuntimeWarning
            )
            with self.assertRaisesRegex(RuntimeWarning, "fabric_copy"):
                conn._create_fabric_backend({})

    def _make_reg_conn(
        self, *, producer: bool = True, mode: str = "write", verify: bool = False
    ):
        conn = object.__new__(MoRIIOConnector)
        conn.__dict__.update(
            use_fabric=True,
            is_producer=producer,
            transfer_mode=mode,
            _verify_kv=verify,
            kv_cache_block_size=16,
            engine_id="10.0.0.1:7300",
            started_meta=None,
            moriio_wrapper=SimpleNamespace(
                register_local_buffer=lambda base, size, dev: packed_desc(
                    b"\x05" * 64, 12
                ),
                get_agent_metadata=lambda: b"agent",
            ),
        )
        conn._start_handshake_listener = lambda meta: setattr(
            conn, "started_meta", meta
        )
        return conn

    def test_register_kv_caches_routes_to_register_pages_and_checks_invariants(self):
        buf = torch.zeros(1024, dtype=torch.uint8)
        base = buf.data_ptr()
        p0 = PageRegion(
            region=KVTransferRegion(base + 64, 128, 16, semantic_role="k"),
            view=buf[64:192].view(8, 16),
        )
        s0 = KVTransferRegion(base + 512, 200, 50, semantic_role="state")
        tt = KVTransferTensors(pages=[p0], slot_regions=[s0])

        conn = self._make_reg_conn()
        conn.register_kv_caches({}, transfer_tensors=tt, num_blocks=8)
        self.assertIsNotNone(conn.started_meta)
        self.assertEqual(
            (
                conn._page_offsets,
                conn._has_fabric_slots,
                [r.kind for r in conn._page_regions],
            ),
            ([0, 448], True, ["page", "slot"]),
        )

        with self.assertRaisesRegex(NotImplementedError, "publishes none"):
            self._make_reg_conn()._register_pages({}, KVTransferTensors(), 8)
        with self.assertRaisesRegex(NotImplementedError, "per-request state"):
            self._make_reg_conn()._register_pages(
                {"l0": SimpleNamespace(per_request_state=True)}, tt, 8
            )
        swa_tt = KVTransferTensors(
            pages=[p0],
            swa_block_regions=[
                KVTransferRegion(base + 256, 64, 16, semantic_role="swa")
            ],
        )
        with self.assertRaisesRegex(NotImplementedError, "per-request state"):
            self._make_reg_conn()._register_pages({}, swa_tt, 8)
        rev_slot = KVTransferRegion(
            base + 512, 200, 50, semantic_role="state", reverse_indexed=True
        )
        with self.assertRaisesRegex(NotImplementedError, "forward only"):
            self._make_reg_conn()._register_pages(
                {}, KVTransferTensors(pages=[p0], slot_regions=[rev_slot]), 8
            )
        no_handle = self._make_reg_conn()
        no_handle.moriio_wrapper.register_local_buffer = lambda b, sz, d: packed_desc(
            b"\x00" * 64, -1
        )
        with self.assertRaisesRegex(RuntimeError, "no fabric handle"):
            no_handle._register_pages({}, tt, 8)

        reader = self._make_reg_conn(producer=False, mode="read", verify=True)
        with self.assertLogs("atom", "WARNING") as logs:
            reader._register_pages({}, tt, 8)
        self.assertFalse(reader._verify_kv)
        self.assertIn("checks write mode only", logs.output[0])

    def test_page_session_caches_and_validates_peer_descriptors(self):
        conn, remote_regions, remote_offsets = FabricBatchAndSlotTest().make_conn(
            producer=True, with_slot=True
        )
        del conn._get_or_build_page_session
        own_desc, peer_desc = packed_desc(b"\x01" * 64, 10), packed_desc(
            b"\x02" * 64, 10
        )
        conn.__dict__.update(
            _page_desc=own_desc,
            _built_sessions={},
            _region_sessions={},
            _built_state_sessions={},
            _retired_sessions=[],
            layer_name_to_remote_kv_cache_metadata={},
        )
        layout_json = json.dumps([r.layout() for r in remote_regions])
        built = []
        conn.moriio_wrapper.get_unpack_memory_metadata = lambda desc: desc
        conn.moriio_wrapper.build_session = (
            lambda l_md, r_md: built.append((l_md, r_md)) or f"session-{len(built)}"
        )

        for bad_meta, exc_type, pattern in (
            (
                MoRIIOAgentMetadata(engine_id="p", agent_metadata=b"a"),
                ValueError,
                "no PAGE layout",
            ),
            (
                MoRIIOAgentMetadata(
                    engine_id="p",
                    agent_metadata=b"a",
                    page_desc=peer_desc,
                    region_layout=layout_json,
                    page_offsets=remote_offsets[:-1],
                ),
                ValueError,
                "page_offsets",
            ),
            (
                MoRIIOAgentMetadata(
                    engine_id="p",
                    agent_metadata=b"a",
                    page_desc=own_desc,
                    region_layout=layout_json,
                    page_offsets=list(remote_offsets),
                ),
                ValueError,
                "our own PAGE descriptor",
            ),
            (
                MoRIIOAgentMetadata(
                    engine_id="p",
                    agent_metadata=b"a",
                    page_desc=packed_desc(b"\x00" * 64, -1),
                    region_layout=layout_json,
                    page_offsets=list(remote_offsets),
                ),
                RuntimeError,
                "no fabric handle",
            ),
        ):
            conn.remote_moriio_metadata = {"p": bad_meta}
            with self.assertRaisesRegex(exc_type, pattern):
                conn._get_or_build_page_session("p")
        self.assertEqual(built, [])

        conn.remote_moriio_metadata = {
            "p": MoRIIOAgentMetadata(
                engine_id="p",
                agent_metadata=b"a",
                page_desc=packed_desc(b"\x02" * 64, 99),
                region_layout=layout_json,
                page_offsets=list(remote_offsets),
            )
        }
        conn.moriio_wrapper.build_session = lambda l_md, r_md: None
        with self.assertRaisesRegex(RuntimeError, "vPOD 99, ours 10"):
            conn._get_or_build_page_session("p")

        conn.moriio_wrapper.build_session = (
            lambda l_md, r_md: built.append((l_md, r_md)) or f"session-{len(built)}"
        )
        conn._remote_agents = {"p": {"agent"}}
        self.assertEqual(
            conn._get_or_build_page_session("p"), conn._get_or_build_page_session("p")
        )
        self.assertEqual(len(built), 1)
        conn._forget_peer("p")
        self.assertEqual(
            (conn._retired_sessions, conn._page_sessions), (["session-1"], {})
        )

    def test_fabric_verify_end_to_end_failure_cleanup_and_transfer_stats(self):
        helper = FabricBatchAndSlotTest()
        producer, _, _ = helper.make_conn(producer=True, with_slot=True)
        consumer, _, _ = helper.make_conn(producer=False, with_slot=True)
        producer.__dict__.update(
            _verify_kv=True,
            _transfer_stats=True,
            _write_ids={},
            _finished_writes=collections.deque(),
            _sending_writes={},
        )
        consumer._verify_kv = True
        src_k, src_s = torch.arange(128, dtype=torch.uint8).reshape(
            8, 16
        ), torch.arange(32, dtype=torch.uint8).reshape(8, 4)
        dst_k, dst_s = torch.zeros((8, 16), dtype=torch.uint8), torch.zeros(
            (8, 4), dtype=torch.uint8
        )
        producer._page_views, consumer._page_views = [src_k, src_s], [dst_k, dst_s]

        meta = helper.recv_meta([1, 2], [3, 4], local_slot_index=0, remote_slot_index=1)
        consumer.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"req-ok": meta}, request_id_to_transfer_id={"req-ok": 55}
            )
        )
        self.assertEqual(consumer._verify_page_dst["req-ok"], [1, 2])
        write_req = msgpack.loads(consumer.sent[0][0][1])
        write_req["_accepted_at"] = time.monotonic() - 0.005
        producer._write_blocks(write_req, "engine")
        with self.assertLogs("atom", "INFO") as stat_logs:
            producer._finish_write(write_req, ok=True)
        self.assertIn("tp_rank=1", stat_logs.output[0])
        done_frame, done_payload = producer.sent[0][0]
        self.assertEqual(done_frame, MoRIIOConstants.WRITE_DONE)

        dst_k[1:3], dst_s[1:3] = src_k[3:5], src_s[3:5]
        frames = iter([[b"peer", MoRIIOConstants.WRITE_DONE, done_payload]])
        fake_sock = mock.MagicMock()
        fake_sock.__enter__.return_value.recv_multipart.side_effect = lambda: next(
            frames
        )
        with (
            mock.patch.object(moriio_connector, "_zmq_ctx", return_value=fake_sock),
            self.assertRaises(StopIteration),
        ):
            consumer._handshake_listener(
                MoRIIOAgentMetadata(engine_id="c", agent_metadata=b"a"),
                threading.Event(),
                7400,
                1,
                0,
                {},
            )
        with self.assertLogs("atom", "INFO") as vlogs:
            out = consumer.get_finished()
        self.assertEqual(out.finished_recving, {"req-ok"})
        self.assertIn("SLOT regions not digested", vlogs.output[0])
        self.assertEqual(
            (consumer._verify_page_dst, consumer._write_page_digests), ({}, {})
        )

        consumer.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"req-bad": meta},
                request_id_to_transfer_id={"req-bad": 56},
            )
        )
        dst_k[1, 0] ^= 0xFF
        with consumer._write_reports_lock:
            consumer._write_reports["req-bad"] = True
            consumer._write_page_digests["req-bad"] = msgpack.loads(done_payload)[
                "page_digests"
            ]
        with self.assertLogs("atom", "ERROR") as elogs:
            consumer.get_finished()
        self.assertIn("page.0.k", elogs.output[0])

        consumer._verify_page_dst["req-fail"] = [1]
        consumer._write_page_digests["req-fail"] = [123, 456]
        consumer._held_failures["req-fail"] = time.monotonic() - 1.0
        self.assertEqual(consumer.get_finished().failed_recving, {"req-fail"})
        self.assertEqual(
            (consumer._verify_page_dst, consumer._write_page_digests), ({}, {})
        )

        with consumer._write_reports_lock:
            consumer._write_reports["req-stray"] = True
            consumer._write_page_digests["req-stray"] = [999]
            consumer._write_state_digests["req-stray"] = {"s": 1}
        with self.assertLogs("atom", "WARNING"):
            consumer.get_finished()
        self.assertEqual(
            (consumer._write_page_digests, consumer._write_state_digests), ({}, {})
        )


if __name__ == "__main__":
    unittest.main()
