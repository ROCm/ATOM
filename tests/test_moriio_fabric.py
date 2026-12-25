# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for MoRIIO over the fabric (``moriio_fabric``).

The MoRIIO modules load against the AITER and Triton stand-ins of
``tests/aiter_stub.py`` where the GPU stack is absent, so every fabric and
STATE-slot test runs on the CPU CI runner as well as on GPU hosts.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import threading
import time
import types
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

import msgpack
import msgspec
import torch
from aiter_stub import atom_without_aiter

from atom.kv_transfer.disaggregation.factory import (
    PD_TRANSFER_BACKENDS,
    KVConnectorFactory,
)
from atom.kv_transfer.disaggregation.types import (
    KVTransferRegion,
    KVTransferTensors,
    PageRegion,
)
from atom.kv_transfer.disaggregation.write_fence import record_stream_fence
from atom.model_engine.kv_block_pool import KVPoolMemory

with atom_without_aiter() as load:
    fabric = load("atom.kv_transfer.disaggregation.moriio.fabric")
    moriio_common = load("atom.kv_transfer.disaggregation.moriio.moriio_common")
    moriio_connector = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")
    fabric_connector = load("atom.kv_transfer.disaggregation.moriio.fabric_connector")
    _META_DECODER = msgspec.msgpack.Decoder(moriio_common.MoRIIOAgentMetadata)

MoRIIOAgentMetadata = moriio_common.MoRIIOAgentMetadata
MoRIIOConstants = moriio_common.MoRIIOConstants
MoRIIOConnector = moriio_connector.MoRIIOConnector
MoRIIOConnectorScheduler = moriio_connector.MoRIIOConnectorScheduler
MoRIIOFabricConnector = fabric_connector.MoRIIOFabricConnector
MoRIIOFabricConnectorScheduler = fabric_connector.MoRIIOFabricConnectorScheduler
_Region = moriio_connector._Region


def packed_desc(handle: bytes, vpod: int = 16, reason: str = "") -> bytes:
    return msgpack.packb({"handle": handle, "vpod": vpod, "reason": reason})


def unpack_fake_desc(packed: bytes) -> SimpleNamespace:
    data = msgpack.unpackb(packed, raw=False)
    handle = data["handle"]
    return SimpleNamespace(
        fabric_handle=handle if any(handle) else b"",
        vpod_id=data["vpod"],
        fabric_reason=data["reason"],
    )


def msgspec_roundtrip(meta):
    return _META_DECODER.decode(msgspec.msgpack.Encoder().encode(meta))


def make_config(kv_transfer_config: dict, **overrides) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "kv_transfer_config": kv_transfer_config,
            "kv_cache_block_size": 16,
            "pipeline_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "sequence_parallel_size": 1,
            "tensor_parallel_size": 8,
            "parallel_config": SimpleNamespace(
                data_parallel_size=1, data_parallel_rank=0
            ),
            "state_transfer_slots": 0,
            **overrides,
        }
    )


def build_worker(
    case: unittest.TestCase,
    config: SimpleNamespace,
    *,
    cls=MoRIIOFabricConnector,
    tp_rank: int = 0,
    set_backend=None,
    reg_buf=None,
):
    tp_grp = SimpleNamespace(
        rank_in_group=tp_rank, world_size=config.tensor_parallel_size
    )
    wrapper = mock.MagicMock()
    wrapper.lock = threading.Lock()
    if set_backend is not None:
        wrapper.set_backend_type.side_effect = set_backend
    wrapper.register_local_buffer.side_effect = reg_buf or (
        lambda b, sz, d: packed_desc(b"\x05" * 64, 12)
    )
    wrapper.get_unpack_memory_metadata.side_effect = unpack_fake_desc
    wrapper.get_agent_metadata.return_value = b"agent"
    with (
        mock.patch.multiple(
            moriio_connector,
            create=True,
            get_tp_group=lambda: tp_grp,
            get_dp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
            get_ip=lambda: "10.0.0.2",
            MoRIIOWrapper=lambda moriio_engine: wrapper,
            BackendType=SimpleNamespace(FABRIC="FABRIC", RDMA="RDMA"),
            IOEngine=mock.MagicMock(),
            IOEngineConfig=mock.MagicMock(),
            RdmaBackendConfig=mock.MagicMock(return_value=SimpleNamespace()),
            PollCqMode=SimpleNamespace(POLLING=SimpleNamespace(name="POLLING")),
        ),
        mock.patch.multiple(
            fabric_connector,
            create=True,
            BackendType=SimpleNamespace(FABRIC="FABRIC", RDMA="RDMA"),
            FabricBackendConfig=lambda s, e: ("fabric_cfg", s, e),
        ),
    ):
        conn = cls(config)
    conn._start_handshake_listener = lambda meta: setattr(conn, "started_meta", meta)
    case.addCleanup(conn.zmq_context.term)
    case.addCleanup(conn._handshake_executor.shutdown, wait=False)
    return conn, wrapper


class FabricPrimitivesAndConfigTest(unittest.TestCase):
    def test_primitives_metadata_pool_span_and_buffer_del(self):
        self.assertEqual(fabric.repeated_blocks([7, 3, 7, 5, 3, 7]), [3, 7])
        self.assertEqual(fabric.repeated_blocks([4, 1, 9]), [])

        self.assertEqual(fabric.pool_span([(300, 10), (100, 50)]), (100, 210))
        pool = (1000, 500)
        self.assertEqual(fabric.pool_span([(1100, 10), (1300, 50)], pool), pool)
        # Upper bound and lower bound are both enforced.
        with self.assertRaisesRegex(RuntimeError, "not all inside the fabric KV pool"):
            fabric.pool_span([(1100, 10), (1600, 4)], pool)
        with self.assertRaisesRegex(RuntimeError, "not all inside the fabric KV pool"):
            fabric.pool_span([(999, 10), (1100, 10)], pool)

        meta = MoRIIOAgentMetadata(
            engine_id="e",
            agent_metadata=b"a",
            page_desc=b"d",
            region_layout='[["page.0.k", "page", 16, 128, false, 1024]]',
            page_offsets=[0, 16384],
        )
        d = msgspec_roundtrip(meta)
        self.assertEqual(
            (d.page_desc, d.region_layout, d.page_offsets),
            (b"d", meta.region_layout, [0, 16384]),
        )
        r = msgspec_roundtrip(MoRIIOAgentMetadata(engine_id="e", agent_metadata=b"a"))
        self.assertEqual((r.page_desc, r.page_offsets), (None, None))

        def failing_free(_ptr):
            raise RuntimeError("free failed")

        with self.assertLogs("atom", "ERROR") as logs:
            buf = fabric._FabricBuffer(0x1234, 64, failing_free)
            del buf
        self.assertIn("Failed to free fabric buffer at 0x1234", logs.output[0])

    def test_factory_resolution_topology_and_consumer_mode_validation(self):
        self.assertIn("moriio_fabric", PD_TRANSFER_BACKENDS)
        self.assertEqual(fabric.resolve_backend({}), "moriio")
        self.assertEqual(fabric.resolve_backend({"moriio_backend": "RDMA"}), "moriio")
        self.assertEqual(
            fabric.resolve_backend({"moriio_backend": "Fabric"}), "moriio_fabric"
        )
        with self.assertRaisesRegex(ValueError, "must be 'rdma' or 'fabric'"):
            fabric.resolve_backend({"moriio_backend": "fabirc"})

        # Internal backend cannot be named directly in a config.
        with self.assertRaisesRegex(ValueError, "not a KV connector of its own"):
            KVConnectorFactory.canonical_name("moriio_fabric")

        self.assertEqual(
            KVConnectorFactory.connector_name(
                {"kv_connector": "moriio", "moriio_backend": "fabric"}
            ),
            "moriio_fabric",
        )
        self.assertEqual(
            KVConnectorFactory.connector_name({"moriio_backend": "fabric"}),
            "moriio_fabric",
        )
        self.assertEqual(
            KVConnectorFactory.connector_name({"kv_connector": "moriio"}), "moriio"
        )

        prod_kv = {"kv_connector": "moriio", "moriio_backend": "fabric"}
        fabric.validate_fabric_config(make_config(prod_kv))
        for bad_field in (
            "pipeline_parallel_size",
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
            "sequence_parallel_size",
        ):
            with self.assertRaisesRegex(ValueError, bad_field):
                MoRIIOFabricConnectorScheduler(make_config(prod_kv, **{bad_field: 2}))

        for bad_kv in (
            {**prod_kv, "kv_role": "kv_consumer"},
            {**prod_kv, "kv_role": "kv_consumer", "moriio_mode": "read"},
        ):
            with self.assertRaisesRegex(ValueError, "moriio_mode='write'"):
                fabric.resolve_backend(bad_kv)
            with self.assertRaisesRegex(ValueError, "moriio_mode='write'"):
                KVConnectorFactory.create_connector(
                    make_config(bad_kv), role="scheduler"
                )

        stub_mods = {
            "atom.kv_transfer.disaggregation.moriio.moriio_connector": moriio_connector,
            "atom.kv_transfer.disaggregation.moriio.fabric_connector": fabric_connector,
        }
        with mock.patch.dict(sys.modules, stub_mods):
            with mock.patch.dict(os.environ, {"ATOM_MORIIO_MODE": "write"}):
                sched = KVConnectorFactory.create_connector(
                    make_config({**prod_kv, "kv_role": "kv_consumer"}),
                    role="scheduler",
                )
            self.assertIsInstance(sched, MoRIIOFabricConnectorScheduler)
            self.assertFalse(sched.is_producer)

            rdma_sched = KVConnectorFactory.create_connector(
                make_config({"kv_connector": "moriio"}), role="scheduler"
            )
            self.assertIs(type(rdma_sched), MoRIIOConnectorScheduler)

        # Config._check_connector_settings validates configs omitting kv_connector,
        # and KVConnectorFactory.validate_config refuses unsupported topologies
        # (standalone and under multi).
        from atom.config import _check_connector_settings

        _check_connector_settings({})
        with self.assertRaisesRegex(ValueError, "moriio_mode='write'"):
            _check_connector_settings(
                {"moriio_backend": "fabric", "kv_role": "kv_consumer"}
            )
        KVConnectorFactory.validate_config(make_config({}))
        KVConnectorFactory.validate_config(make_config({"kv_connector": "unknown_x"}))
        for cfg in (
            prod_kv,
            {"kv_connector": "multi", "connectors": [prod_kv]},
        ):
            with self.assertRaisesRegex(ValueError, "pipeline_parallel_size"):
                KVConnectorFactory.validate_config(
                    make_config(cfg, pipeline_parallel_size=2)
                )

    def test_fabric_pool_memory_and_allocate_fabric_pool(self):
        memory = fabric.FabricPoolMemory()
        self.assertIsInstance(memory, KVPoolMemory)
        attrs = (
            memory.counted_by_torch,
            memory.transport_only,
            memory.single_allocation,
            memory.shares_blocks,
        )
        self.assertEqual(attrs, (False, True, True, False))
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
                (int(buf.sum()), calls, memory.pool_range),
                (0, [(16, 2)], (0x4000, 16)),
            )
            fake_io.fabric_alloc = lambda n, d: 0
            with self.assertRaisesRegex(RuntimeError, "fabric_alloc failed"):
                memory.allocate(16, "cuda:2")

    def test_record_stream_fence_records_on_device_current_stream(self):
        recorded = []
        fake_ev = SimpleNamespace(record=lambda s: recorded.append(s))
        with (
            mock.patch.object(torch.cuda, "Event", return_value=fake_ev),
            mock.patch.object(
                torch.cuda, "current_stream", side_effect=lambda d: f"s-{d}"
            ),
        ):
            self.assertIs(record_stream_fence(3), fake_ev)
        self.assertEqual(recorded, ["s-3"])


class FabricBatchAndSlotTest(unittest.TestCase):
    """CPU coverage for `build_page_batch`, `_Region.offset`, STATE slot pushes,
    slotless refusal, step stream fences, overlapping transfer IDs, and digests."""

    def make_conn(self, *, producer: bool, with_slot: bool = False):
        kv_cfg = {
            "kv_connector": "moriio",
            "moriio_backend": "fabric",
            "kv_role": "kv_producer" if producer else "kv_consumer",
            "moriio_mode": "write",
            "handshake_port": 7400,
        }
        conn, wrapper = build_worker(self, make_config(kv_cfg), tp_rank=1)
        conn._cuda_device = 1
        conn.sent, conn.writes, conn.notified = [], [], []
        ok_status = SimpleNamespace(Succeeded=lambda: True, Failed=lambda: False)
        wrapper.send_message.side_effect = lambda f, h, p: conn.sent.append((f, h, p))
        wrapper.send_notify.side_effect = lambda t, h, p: conn.notified.append(
            (t, h, p)
        )
        wrapper.write_remote_data_status.side_effect = (
            lambda szs, lo, ro, s: conn.writes.append((s, lo, ro, szs)) or ok_status
        )
        # Local pool has 8 blocks; peer has 16 (distinct totals catch region swaps).
        conn._page_regions = [
            _Region("page.0.k", "page", 0, 128, 16, False, 128),
            _Region("page.1.k_scale", "page", 0, 32, 4, False, 32),
        ]
        conn._page_offsets = [0, 1000]
        conn._has_fabric_slots = with_slot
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
        conn._get_or_build_page_session = lambda eid: (
            "pool",
            list(remote_regions),
            list(remote_offsets),
        )
        return conn, remote_regions, remote_offsets

    @staticmethod
    def recv_meta(local, remote, **extra):
        return SimpleNamespace(
            **{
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
                **extra,
            }
        )

    def test_fabric_batch_dedup_bounds_and_length_check(self):
        conn, remote, offsets = self.make_conn(producer=True)
        call = lambda lb, rb, **kw: fabric.build_page_batch(
            conn._page_regions, remote, conn._page_offsets, offsets, lb, rb, **kw
        )
        self.assertEqual(
            call([2, 3, 7], [3, 4, 12]),
            ([32, 112, 1008, 1028], [112, 256, 5012, 5048], [32, 16, 8, 4]),
        )
        call([2, 3, 2], [4, 5, 6])
        with self.assertRaisesRegex(ValueError, r"remote blocks \[4\] appear more"):
            call([2, 3, 7], [4, 5, 4])
        with self.assertRaisesRegex(ValueError, "must have equal length"):
            call([2, 3], [4])
        # Covers local upper/lower bounds AND remote upper/lower bounds.
        for lb, rb, msg in (
            ([2], [16], "unit 16"),
            ([8], [2], "unit 8"),
            ([-1], [2], "unit -1"),
            ([2], [-1], "unit -1"),
        ):
            with self.assertRaisesRegex(ValueError, msg):
                call(lb, rb)

    def test_state_slot_batch_push_and_slotless_refusal(self):
        conn, remote, offsets = self.make_conn(producer=True, with_slot=True)
        self.assertEqual(
            fabric.build_page_batch(
                conn._page_regions,
                remote,
                conn._page_offsets,
                offsets,
                [2],
                [11],
                local_slot=1,
                remote_slot=5,
            ),
            ([32, 1008, 2100], [240, 5044, 9500], [16, 4, 100]),
        )
        with self.assertRaisesRegex(ValueError, "slot.0.state: unit -1"):
            fabric.build_page_batch(
                conn._page_regions, remote, conn._page_offsets, offsets, [2], [3]
            )

        # Consumer destination block 11 (>= producer's 8) and slot 5 (>= 4)
        # catch any swap of self._page_regions and remote regions in _write_pages.
        consumer, _, _ = self.make_conn(producer=False, with_slot=True)
        consumer._request_write(
            "d1", self.recv_meta([11], [2], local_slot_index=5, remote_slot_index=3)
        )
        request = msgpack.loads(consumer.sent[0][0][1])
        self.assertEqual((request["src_slot_index"], request["dst_slot_index"]), (3, 5))
        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        producer._write_blocks(request, "engine")
        self.assertEqual(
            producer.writes,
            [("pool", [32, 1008, 2300], [240, 5044, 9500], [16, 4, 100])],
        )

        # Both missing-remote-slot and missing-local-slot are refused.
        ready_fence = SimpleNamespace(query=lambda: True)
        for local_slot, remote_slot in ((1, -1), (-1, 3)):
            c, _, _ = self.make_conn(producer=False, with_slot=True)
            step = SimpleNamespace(
                reqs_to_recv={
                    "r": self.recv_meta(
                        [3],
                        [2],
                        local_slot_index=local_slot,
                        remote_slot_index=remote_slot,
                    )
                },
                request_id_to_transfer_id={"r": 77},
            )
            with (
                mock.patch.object(
                    fabric_connector, "record_stream_fence", return_value=ready_fence
                ),
                self.assertLogs("atom", "ERROR") as logs,
            ):
                c.start_load_kv(step)
            self.assertIn("refusing to move the KV without it", logs.output[0])
            self.assertEqual(
                (c.sent, c._failed_before_read, c.notified),
                ([], {"r"}, [(77, "10.0.0.1", 7302)]),
            )
            # Failed transfer IDs must be popped in get_finished.
            out = c.get_finished()
            self.assertEqual(out.failed_recving, {"r"})
            self.assertNotIn("r", c.request_id_to_transfer_id)

    def test_region_digests_and_tp_mismatch_refusals(self):
        conn, _, _ = self.make_conn(producer=True, with_slot=True)
        g = torch.Generator().manual_seed(7)
        page_views = [
            torch.randint(0, 256, (10, 32), dtype=torch.uint8, generator=g),
            torch.randint(0, 256, (10, 16), dtype=torch.uint8, generator=g).view(
                torch.bfloat16
            ),
        ]
        slot_views = [
            torch.randint(0, 256, (4, 100), dtype=torch.uint8, generator=g),
        ]
        conn._page_views = page_views
        conn._slot_views = slot_views
        blocks = [4, 1, 7, 2]
        slot_idx = 2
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
            for v in page_views
        ] + [
            int(
                torch.sum(
                    slot_views[0][slot_idx]
                    .reshape(-1)
                    .view(torch.uint8)
                    .to(torch.int64)
                    * (torch.arange(100, dtype=torch.int64) % 65521 + 1)
                )
            )
        ]
        self.assertEqual(conn._region_digests(blocks, slot_idx), want)

        ready_fence = SimpleNamespace(query=lambda: True)
        for bad_tp in (4, 0):
            meta = self.recv_meta(
                [2], [3], tp_size=bad_tp, local_slot_index=1, remote_slot_index=3
            )
            c, _, _ = self.make_conn(producer=False, with_slot=True)
            with (
                mock.patch.object(
                    fabric_connector, "record_stream_fence", return_value=ready_fence
                ),
                self.assertLogs("atom", "ERROR") as logs,
            ):
                c.start_load_kv(
                    SimpleNamespace(
                        reqs_to_recv={"r": meta}, request_id_to_transfer_id={"r": 11}
                    )
                )
            self.assertIn("equal TP", logs.output[0])
            self.assertEqual((c.sent, c._failed_before_read), ([], {"r"}))

        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        for bad_tp in (4, 0, None):
            req = {
                "transfer_id": 12,
                "decode_tp_size": bad_tp,
                "dst_block_ids": [2],
                "src_block_ids": [3],
                "src_slot_index": 3,
                "dst_slot_index": 1,
            }
            with self.assertRaisesRegex(ValueError, "equal TP"):
                producer._write_blocks(req, "engine")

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
            got = fabric.build_page_batch(
                conn._page_regions,
                remote_regions,
                conn._page_offsets,
                remote_offsets,
                lb_ids,
                rb_ids,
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

    def test_consumer_step_fence_queries_once_per_step_and_drains_from_both_hooks(self):
        writer, _, _ = self.make_conn(producer=False, with_slot=True)
        meta1 = self.recv_meta([3], [2], local_slot_index=1, remote_slot_index=3)
        meta2 = self.recv_meta([4], [5], local_slot_index=2, remote_slot_index=4)

        def make_fence(ready: bool):
            state = {"ready": ready, "queries": 0}

            def query():
                state["queries"] += 1
                return state["ready"]

            return SimpleNamespace(query=query), state

        # Case 1: ready fence -> ONE query() for a 2-request step, and
        # already-decoding IDs in metadata.request_id_to_transfer_id are ignored.
        f1, s1 = make_fence(True)
        with mock.patch.object(
            fabric_connector, "record_stream_fence", return_value=f1
        ) as rec:
            writer.start_load_kv(
                SimpleNamespace(
                    reqs_to_recv={"a": meta1, "b": meta2},
                    request_id_to_transfer_id={
                        "a": 10,
                        "b": 11,
                        "already_decoding": 999,
                    },
                )
            )
        rec.assert_called_once_with(1)
        self.assertNotIn("already_decoding", writer.request_id_to_transfer_id)
        self.assertEqual(
            (s1["queries"], len(writer.sent), len(writer._gated_recvs)), (1, 2, 0)
        )

        # Case 2: queued batch drained from start_load_kv (empty step).
        writer.sent.clear()
        f2, s2 = make_fence(False)
        empty = SimpleNamespace(reqs_to_recv={}, request_id_to_transfer_id={})
        with mock.patch.object(
            fabric_connector, "record_stream_fence", return_value=f2
        ):
            writer.start_load_kv(
                SimpleNamespace(
                    reqs_to_recv={"w1": meta1, "w2": meta2},
                    request_id_to_transfer_id={"w1": 91, "w2": 92},
                )
            )
            self.assertEqual((len(writer.sent), s2["queries"]), (0, 1))
            writer.start_load_kv(empty)
            self.assertEqual((len(writer.sent), s2["queries"]), (0, 2))
            s2["ready"] = True
            writer.start_load_kv(empty)
        self.assertEqual((len(writer.sent), s2["queries"]), (2, 3))
        self.assertEqual(
            [msgpack.loads(f[0][1])["transfer_id"] for f in writer.sent], [91, 92]
        )

        # Case 3: queued batch drained from get_finished, and transfer IDs popped.
        writer.sent.clear()
        f3, s3 = make_fence(False)
        with mock.patch.object(
            fabric_connector, "record_stream_fence", return_value=f3
        ):
            writer.start_load_kv(
                SimpleNamespace(
                    reqs_to_recv={"w3": meta1}, request_id_to_transfer_id={"w3": 93}
                )
            )
        self.assertEqual(writer.sent, [])
        s3["ready"] = True
        writer.get_finished()
        self.assertEqual(
            (msgpack.loads(writer.sent[0][0][1])["transfer_id"], s3["queries"]), (93, 2)
        )
        with writer._write_reports_lock:
            writer._write_reports["w3"] = True
        self.assertEqual(writer.get_finished().finished_recving, {"w3"})
        self.assertNotIn("w3", writer.request_id_to_transfer_id)

    def test_v41_backend_publishes_state_slots_and_views_for_moriio_fabric_only(self):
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
        self.assertEqual(len(transfer.slot_tensor_views), len(transfer.slot_regions))
        for region, view, (_, state) in zip(
            transfer.slot_regions, transfer.slot_tensor_views, cache.state_regions
        ):
            self.assertFalse(region.reverse_indexed)
            self.assertEqual(view.data_ptr(), state.data_ptr())
            for slot in range(4):
                self.assertEqual(region.unit_addr(slot), view[slot].data_ptr())

        # RDMA moriio and lmcache_mp do not get V4.1 slot_regions published.
        for cfg in ({"kv_connector": "moriio"}, {"kv_connector": "lmcache_mp"}):
            builder.model_runner.config.kv_transfer_config = cfg
            tt = builder.get_kv_transfer_tensors()
            self.assertEqual((tt.slot_regions, tt.slot_tensor_views), ([], []))


class ConnectorBehaviourWiringTest(unittest.TestCase):
    def test_worker_init_dispatch_refusals_and_cuda_device_binding(self):
        # MoRIIOConnector carries zero class-level fake defaults.
        for attr in ("use_fabric", "_has_fabric_slots", "_cuda_device", "_gated_recvs"):
            self.assertFalse(hasattr(MoRIIOConnector, attr))

        fab_kv = {
            "kv_connector": "moriio",
            "moriio_backend": "fabric",
            "kv_role": "kv_consumer",
            "moriio_mode": "write",
            "fabric_num_streams": 32,
            "fabric_num_events": 16,
        }
        with self.assertRaises(ValueError):
            build_worker(self, make_config(fab_kv, pipeline_parallel_size=2))

        reg_devs = []
        expected_desc = packed_desc(b"\x05" * 64, 12)
        conn, wrapper = build_worker(
            self,
            make_config(fab_kv),
            reg_buf=lambda b, sz, d: reg_devs.append(d) or expected_desc,
        )
        self.assertEqual(
            wrapper.set_backend_type.call_args_list,
            [mock.call("FABRIC", ("fabric_cfg", 32, 16))],
        )
        self.assertIsInstance(conn.kv_pool_memory(None, 0), fabric.FabricPoolMemory)
        self.assertEqual(conn._gated_recvs, collections.deque())

        p_view = SimpleNamespace(device=SimpleNamespace(type="cuda", index=2))
        s_view = SimpleNamespace(device=SimpleNamespace(type="cuda", index=2))
        p0 = PageRegion(
            region=KVTransferRegion(0x1040, 128, 16, semantic_role="k"), view=p_view
        )
        s0 = KVTransferRegion(0x1200, 200, 50, semantic_role="state")
        tt = KVTransferTensors(
            pages=[p0], slot_regions=[s0], slot_tensor_views=[s_view]
        )
        conn.register_kv_caches({}, transfer_tensors=tt, num_blocks=8)
        self.assertEqual(
            (
                conn._cuda_device,
                reg_devs,
                conn._page_offsets,
                conn._has_fabric_slots,
                [r.kind for r in conn._page_regions],
                conn.started_meta.page_desc,
                conn.started_meta.page_offsets,
                conn._slot_views,
            ),
            (
                2,
                [2],
                [0, 448],
                True,
                ["page", "slot"],
                expected_desc,
                [0, 448],
                [s_view],
            ),
        )
        # pool_range on _pool_memory is enforced by _register_pages.
        conn._pool_memory.pool_range = (0x2000, 0x1000)
        with self.assertRaisesRegex(RuntimeError, "not all inside the fabric KV pool"):
            conn._register_pages({}, tt, 8)
        conn._pool_memory.pool_range = None

        # ATOM_MORIIO_VERIFY disables itself with a warning when slot views are absent.
        conn._verify_kv = True
        with self.assertLogs("atom", "WARNING") as wlogs:
            conn._register_pages(
                {}, KVTransferTensors(pages=[p0], slot_regions=[s0]), 8
            )
        self.assertFalse(conn._verify_kv)
        self.assertIn("without views; off", wlogs.output[0])

        for bad_kv_caches, bad_tt, pattern in (
            ({}, KVTransferTensors(), "publishes none"),
            ({"l0": SimpleNamespace(per_request_state=True)}, tt, "per-request state"),
            (
                {},
                KVTransferTensors(pages=[p0], swa_block_regions=[s0]),
                "per-request state",
            ),
            (
                {},
                KVTransferTensors(
                    pages=[p0],
                    slot_regions=[
                        KVTransferRegion(
                            0x1200, 200, 50, semantic_role="s", reverse_indexed=True
                        )
                    ],
                ),
                "forward only",
            ),
        ):
            with self.assertRaisesRegex(NotImplementedError, pattern):
                conn._register_pages(bad_kv_caches, bad_tt, 8)
        for bad_handle, reason, expected_substr in (
            (b"\x00" * 64, "vmm export failed", "vmm export failed"),
            (b"", "", "no fabric handle"),
        ):
            wrapper.register_local_buffer.side_effect = (
                lambda b, sz, d, h=bad_handle, r=reason: packed_desc(h, -1, r)
            )
            with self.assertRaisesRegex(RuntimeError, expected_substr):
                conn._register_pages({}, tt, 8)

        rdma_kv = {
            "kv_connector": "moriio",
            "kv_role": "kv_consumer",
            "moriio_mode": "write",
        }
        rdma_conn, rdma_wrap = build_worker(
            self, make_config(rdma_kv), cls=MoRIIOConnector
        )
        self.assertEqual(rdma_wrap.set_backend_type.call_args[0][0], "RDMA")
        self.assertIsNone(rdma_conn.kv_pool_memory(None, 0))

    def test_page_session_caches_validates_and_handshake_refuses_incompatible_once(
        self,
    ):
        conn, remote_regions, remote_offsets = FabricBatchAndSlotTest.make_conn(
            self, producer=True, with_slot=True
        )
        del conn._get_or_build_page_session
        own_desc = packed_desc(b"\x01" * 64, 10)
        peer_desc = packed_desc(b"\x02" * 64, 10)
        conn._page_desc = own_desc
        layout_json = json.dumps([r.layout() for r in remote_regions])
        wrong_layout_json = json.dumps(
            [
                _Region("page.0.k", "page", 0, 256, 32, False, 128).layout(),
                remote_regions[1].layout(),
                remote_regions[2].layout(),
            ]
        )
        built = []
        conn.moriio_wrapper.build_session.side_effect = (
            lambda l_md, r_md: built.append((l_md, r_md)) or f"session-{len(built)}"
        )

        def agent_meta(desc=None, offsets=remote_offsets, layout=layout_json):
            return MoRIIOAgentMetadata(
                engine_id="p",
                agent_metadata=b"a",
                page_desc=desc,
                region_layout=layout,
                page_offsets=list(offsets) if offsets is not None else None,
            )

        # Covers page_desc=None alone, page_offsets=None alone, mismatched
        # layout, wrong offsets length, own descriptor, and missing fabric handle.
        for bad_meta, exc_type, pattern in (
            (agent_meta(desc=None, offsets=remote_offsets), ValueError, "no PAGE"),
            (agent_meta(desc=peer_desc, offsets=None), ValueError, "no PAGE"),
            (
                agent_meta(desc=peer_desc, layout=wrong_layout_json),
                ValueError,
                "transfer regions differ",
            ),
            (
                agent_meta(desc=peer_desc, offsets=remote_offsets[:-1]),
                ValueError,
                "page_offsets",
            ),
            (agent_meta(desc=own_desc), ValueError, "our own PAGE descriptor"),
            (
                agent_meta(desc=packed_desc(b"\x00" * 64, -1, "no export")),
                RuntimeError,
                "no fabric handle \\(no export\\)",
            ),
        ):
            conn.remote_moriio_metadata = {"p": bad_meta}
            with self.assertRaisesRegex(exc_type, pattern):
                conn._get_or_build_page_session("p")
        self.assertEqual(built, [])

        conn.remote_moriio_metadata = {
            "p": agent_meta(desc=packed_desc(b"\x02" * 64, 99))
        }
        conn.moriio_wrapper.build_session.side_effect = lambda l_md, r_md: None
        with self.assertRaisesRegex(RuntimeError, "vPOD 99, ours 10"):
            conn._get_or_build_page_session("p")

        conn.moriio_wrapper.build_session.side_effect = (
            lambda l_md, r_md: built.append((l_md, r_md)) or f"session-{len(built)}"
        )
        conn.remote_moriio_metadata = {"p": agent_meta(desc=peer_desc)}
        conn._remote_agents = {"p": {"agent"}}
        self.assertEqual(
            conn._get_or_build_page_session("p"), conn._get_or_build_page_session("p")
        )
        self.assertEqual(len(built), 1)
        conn._forget_peer("p")
        self.assertEqual(
            (conn._retired_sessions, conn._page_sessions), (["session-1"], {})
        )

        # Item 5: incompatible peer refused once at handshake time without
        # re-handshaking on subsequent requests.
        req = {
            "transfer_id": 1,
            "decode_host": "10.0.0.9",
            "decode_handshake_port": 7400,
            "decode_dp_rank": 0,
            "decode_tp_size": 8,
        }
        bad_engine = "10.0.0.9:7400_dp0"

        def fake_super_handshake(_self, _h, _p, _tp, expected_eid, _dp=0):
            conn.remote_moriio_metadata[expected_eid] = agent_meta(
                desc=None, offsets=None, layout=None
            )
            conn.layer_name_to_remote_kv_cache_metadata[expected_eid] = {}
            return {"rdma-peer"}

        submitted = []

        def sync_submit(fn, *args):
            submitted.append(args)
            fut = Future()
            try:
                fut.set_result(fn(*args))
            except (ValueError, RuntimeError, TimeoutError) as exc:
                fut.set_exception(exc)
            return fut

        conn._handshake_executor = SimpleNamespace(submit=sync_submit)
        with (
            mock.patch.object(
                MoRIIOConnector, "_execute_handshake", fake_super_handshake
            ),
            self.assertLogs("atom", "ERROR"),
        ):
            self.assertFalse(conn._write_target_ready(req))
            self.assertIn(bad_engine, conn._incompatible_peers)
            self.assertNotIn(bad_engine, conn.remote_moriio_metadata)
            self.assertNotIn(bad_engine, conn._write_handshakes)
            # Async handshake completing before next poll also drops _write_handshakes.
            stale = Future()
            conn._write_handshakes[bad_engine] = stale
            # Second request refuses immediately with ZERO extra handshakes.
            self.assertFalse(conn._write_target_ready({**req, "transfer_id": 2}))
            self.assertNotIn(bad_engine, conn._write_handshakes)
        self.assertEqual(len(submitted), 1)

        # Transient handshake failure is NOT cached as incompatible and retries.
        transient_req = {**req, "decode_host": "10.0.0.10"}

        def transient_fail(_self, *_args):
            raise TimeoutError("not up yet")

        submitted.clear()
        with (
            mock.patch.object(MoRIIOConnector, "_execute_handshake", transient_fail),
            self.assertLogs("atom", "ERROR"),
        ):
            self.assertFalse(conn._write_target_ready(transient_req))
            self.assertFalse(conn._write_target_ready(transient_req))
        self.assertEqual(len(submitted), 2)

        # RDMA producer facing a fabric consumer (empty layer metadata) raises
        # a clean ValueError instead of a raw KeyError.
        rdma_prod, _ = build_worker(
            self,
            make_config({"kv_connector": "moriio", "kv_role": "kv_producer"}),
            cls=MoRIIOConnector,
        )
        rdma_prod.blocks_per_chunk = 4
        rdma_prod.num_k_chunks = 1
        rdma_prod.layer_name_to_local_kv_cache_metadata = {"layer_0": [b"L0"]}
        rdma_prod.layer_name_to_remote_kv_cache_metadata = {"fab": {}}
        rdma_prod.remote_moriio_metadata = {
            "fab": MoRIIOAgentMetadata(engine_id="fab", agent_metadata=b"a")
        }
        with self.assertRaisesRegex(ValueError, "did not advertise per-layer RDMA"):
            rdma_prod._get_or_build_sessions("fab")

        rdma_prod._regions = [_Region("page.0.k", "page", 0, 128, 16, False, 128)]
        rdma_prod.layer_name_to_local_kv_cache_metadata = {"page.0.k": [b"L0"]}
        with self.assertRaisesRegex(ValueError, "did not advertise RDMA region"):
            rdma_prod._region_session("fab", 0, 0, 0)

    def test_fabric_verify_pages_and_slots_failure_cleanup_and_transfer_stats(self):
        producer, _, _ = FabricBatchAndSlotTest.make_conn(
            self, producer=True, with_slot=True
        )
        consumer, _, _ = FabricBatchAndSlotTest.make_conn(
            self, producer=False, with_slot=True
        )
        producer._verify_kv = producer._transfer_stats = consumer._verify_kv = True
        src_k = torch.arange(128, dtype=torch.uint8).reshape(8, 16)
        src_s = torch.arange(32, dtype=torch.uint8).reshape(8, 4)
        src_slot = torch.arange(400, dtype=torch.uint8).reshape(4, 100)
        dst_k, dst_s = torch.zeros_like(src_k), torch.zeros_like(src_s)
        dst_slot = torch.zeros_like(src_slot)
        producer._page_views, consumer._page_views = [src_k, src_s], [dst_k, dst_s]
        producer._slot_views, consumer._slot_views = [src_slot], [dst_slot]

        ready_fence = SimpleNamespace(query=lambda: True)
        meta = FabricBatchAndSlotTest.recv_meta(
            [1, 2], [3, 4], local_slot_index=0, remote_slot_index=1
        )

        def start_recv(req_id: str, tid: int) -> None:
            with mock.patch.object(
                fabric_connector, "record_stream_fence", return_value=ready_fence
            ):
                consumer.start_load_kv(
                    SimpleNamespace(
                        reqs_to_recv={req_id: meta},
                        request_id_to_transfer_id={req_id: tid},
                    )
                )

        start_recv("req-ok", 55)
        self.assertEqual(consumer._verify_page_dst["req-ok"], ([1, 2], 0))
        write_req = msgpack.loads(consumer.sent[0][0][1])
        producer._accept_write_request(write_req)
        producer._write_blocks(write_req, "engine")
        self.assertIsInstance(
            write_req["_page_stats"], fabric_connector._FabricTransferStats
        )
        with self.assertLogs("atom", "INFO") as stat_logs:
            producer._finish_write(write_req, ok=True)
        for tok in ("transfer_id=55", "protocol=fabric-write", "tp_rank=1"):
            self.assertIn(tok, stat_logs.output[0])
        done_frame, done_payload = producer.sent[0][0]
        self.assertEqual(done_frame, MoRIIOConstants.WRITE_DONE)

        dst_k[1:3], dst_s[1:3], dst_slot[0] = src_k[3:5], src_s[3:5], src_slot[1]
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
        self.assertIn("all 3 fabric regions", vlogs.output[0])
        self.assertEqual(
            (consumer._verify_page_dst, consumer._write_page_digests), ({}, {})
        )

        # Corrupted PAGE, corrupted SLOT, and digest length mismatch all report ERROR.
        good_digests = msgpack.loads(done_payload)["page_digests"]
        for req_id, tid, corrupt, digests, expected in (
            ("req-bad-page", 56, (dst_k, (1, 0)), good_digests, "page.0.k"),
            ("req-bad-slot", 57, (dst_slot, (0, 5)), good_digests, "slot.0.state"),
            ("req-bad-len", 58, None, good_digests[:-1], "1 of 3 fabric regions"),
        ):
            start_recv(req_id, tid)
            if corrupt is not None:
                corrupt[0][corrupt[1]] ^= 0xFF
            with consumer._write_reports_lock:
                consumer._write_reports[req_id] = True
                consumer._write_page_digests[req_id] = digests
            with self.assertLogs("atom", "ERROR") as elogs:
                consumer.get_finished()
            self.assertIn(expected, elogs.output[0])
            if corrupt is not None:
                corrupt[0][corrupt[1]] ^= 0xFF

        # Send failure pops _verify_page_dst immediately and pops transfer id.
        consumer.moriio_wrapper.send_message.side_effect = RuntimeError("send fail")
        with self.assertLogs("atom", "ERROR"):
            start_recv("req-send-err", 59)
        self.assertNotIn("req-send-err", consumer._verify_page_dst)
        self.assertEqual(consumer.get_finished().failed_recving, {"req-send-err"})
        self.assertNotIn("req-send-err", consumer.request_id_to_transfer_id)

        # Held failure and stray write report both clean up verify dicts.
        consumer._verify_page_dst["req-fail"] = ([1], 0)
        consumer._write_page_digests["req-fail"] = [123, 456, 789]
        consumer._held_failures["req-fail"] = time.monotonic() - 1.0
        self.assertEqual(consumer.get_finished().failed_recving, {"req-fail"})
        with consumer._write_reports_lock:
            consumer._write_reports["req-stray"] = True
            consumer._write_page_digests["req-stray"] = [999]
        with self.assertLogs("atom", "WARNING"):
            consumer.get_finished()
        self.assertEqual(
            (consumer._verify_page_dst, consumer._write_page_digests), ({}, {})
        )


if __name__ == "__main__":
    unittest.main()
