# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU tests for full per-request SLOT regions over MoRIIO's fabric backend.

DeepSeek-V4 publishes its KV only as transfer regions: PAGE blocks of its two
KV planes and of the CSA indexer pools, and one full SLOT region per plane
(``swa_block_regions``, reverse-indexed by state slot). With ``moriio_backend``
``fabric`` the connector registers each allocation those regions live in once
and pushes a request's PAGE blocks and its slot in one batch per allocation.

No GPU and no mori backend: the mori wrapper, its descriptors and sessions are
fakes, and the layout is described by fake storages at DeepSeek-V4-Pro sizes
(FP8 KV, FP4 indexer). The connector module reaches triton and the native P/D
stack, so the module is skipped where those cannot be imported.
"""

from __future__ import annotations

import threading
import types
import unittest
import zlib
from concurrent.futures import Future
from unittest import mock

import msgpack
import msgspec
import pytest
import torch
from aiter_stub import stubbed_aiter

from atom.utils.selector import Family

with stubbed_aiter():
    _SKIP = "P/D backend deps (triton, mori) are absent on a CPU-only runner"
    mc = pytest.importorskip(
        "atom.kv_transfer.disaggregation.moriio.moriio_connector", reason=_SKIP
    )
    fabric = pytest.importorskip(
        "atom.kv_transfer.disaggregation.moriio.fabric", reason=_SKIP
    )
    from atom.kv_transfer.disaggregation.moriio.moriio_common import (
        MoRIIOAgentMetadata,
    )
    from atom.kv_transfer.disaggregation.types import (
        KVTransferRegion,
        KVTransferTensors,
        PageRegion,
    )

from test_moriio_fabric_slots_helpers import (
    ENVELOPE_ROWS,
    IDX_DATA_UNIT,
    IDX_SCALE_UNIT,
    LAYOUT_ID,
    N_CSA,
    NUM_BLOCKS,
    NUM_SLOTS,
    PAGE_UNIT,
    PLANE_ROWS,
    ROW_NOPE,
    ROW_ROPE,
    UNIT_NOPE,
    UNIT_ROPE,
    dsv4_tensors,
    packed_desc,
)

P_HOST, D_HOST = "192.0.2.1", "192.0.2.2"


class FakeStatus:
    """A posted batch's status: settled and succeeded."""

    def __init__(self, n: int):
        self.n = n

    def Succeeded(self) -> bool:
        return True

    def Failed(self) -> bool:
        return False


class FakeWrapper:
    def __init__(self, key: bytes = b"local", handle: bool = True):
        self.key, self.handle = key, handle
        self.registered: list[tuple[int, int, int]] = []
        self.sessions: list[tuple[bytes, bytes]] = []
        self.writes: list[tuple[list[int], list[int], list[int], object]] = []
        self.fail_write_at: int | None = None
        self.lock = threading.Lock()

    def register_local_buffer(self, ptr, size, device_id):
        self.registered.append((ptr, size, device_id))
        key = self.key + b"%d" % len(self.registered)
        return packed_desc(key, ptr, size, self.handle)

    def get_agent_metadata(self):
        # A packed EngineDesc: field 0 is the per-process engine key.
        return msgpack.packb(
            [b"atom:" + self.key + b"+uuid", b"node", b"host", b"ip", 0, 1, {}]
        )

    def get_unpack_memory_metadata(self, packed):
        return packed

    def build_session(self, local, remote):
        self.sessions.append((local, remote))
        return ("session", len(self.sessions) - 1)

    def write_remote_data_status(self, sizes, local_offsets, remote_offsets, session):
        if self.fail_write_at is not None and len(self.writes) == self.fail_write_at:
            raise RuntimeError("post failed")
        self.writes.append(
            (list(sizes), list(local_offsets), list(remote_offsets), session)
        )
        return FakeStatus(len(self.writes))


def make_connector(
    *,
    producer: bool = True,
    mode: str = "write",
    key: bytes = b"P",
    verify: bool = False,
    pp: int = 1,
    dcp: int = 1,
    transfer_slots: int = 0,
):
    """A fabric connector without `__init__`: only what these paths read."""
    conn = object.__new__(mc.MoRIIOConnector)
    conn.is_producer = producer
    conn.transfer_mode = mode
    conn.pp_size, conn.pp_rank = pp, 0
    conn.dcp_size, conn.dcp_rank = dcp, 0
    conn.tp_size, conn.tp_rank, conn.dp_rank = 1, 0, 0
    conn.engine_id = f"{P_HOST}:6301"
    conn.kv_cache_block_size = 256
    conn.use_fabric = True
    conn._config = types.SimpleNamespace(state_transfer_slots=transfer_slots)
    conn._verify_kv = verify
    conn.moriio_wrapper = FakeWrapper(key)
    conn._page_desc = None
    conn._page_regions = []
    conn._page_consumer_indices = None
    conn._page_views = None
    conn._page_descs = []
    conn._page_region_buffers = None
    conn._slot_layout = None
    conn._slot_views = ()
    conn._state_tensors = {}
    conn._num_state_slots = 0
    conn._first_transfer_slot = 0
    conn._has_transfer_slots = False
    conn._staged_sources = {}
    conn._built_sessions = {}
    conn._retired_identities = {}
    conn._handshake_identities = {}
    conn._handshake_requesters = {}
    conn.remote_moriio_metadata = {}
    conn._started = []
    conn._start_handshake_listener = conn._started.append
    return conn


def registered(tt, **kw):
    conn = make_connector(**kw)
    conn.register_kv_caches({}, tt, num_blocks=NUM_BLOCKS)
    return conn


def handshake(producer, consumer, engine="D:6301_dp0"):
    """The producer's view of the consumer after GET_META_MSG, over the wire."""
    meta = consumer._started[0]
    wire = msgspec.msgpack.Encoder().encode(meta)
    producer.remote_moriio_metadata[engine] = msgspec.msgpack.Decoder(
        MoRIIOAgentMetadata
    ).decode(wire)
    return engine


def pair(**consumer_kw):
    """A registered producer and consumer, the producer holding the consumer's
    metadata. The consumer has 480 state slots to the producer's 512 unless
    told otherwise, so reverse-indexed slots sit at different offsets."""
    consumer_kw.setdefault("num_slots", 480)
    tt_p, _ = dsv4_tensors()
    tt_d, _ = dsv4_tensors(base=0x7E00_0000_0000, **consumer_kw)
    p = registered(tt_p, key=b"P")
    d = registered(tt_d, producer=False, key=b"D")
    return p, d, handshake(p, d)


def push(**kw):
    """A WRITE_REQ as the producer's write path reads it."""
    r = {
        "transfer_id": 9,
        "src_block_ids": [10],
        "dst_block_ids": [100],
        "src_slot_index": 3,
        "dst_slot_index": 7,
        "decode_tp_size": 1,
    }
    r.update(kw)
    return r


# ------------------------------------------------------------------ tests --
class RegistrationTest(unittest.TestCase):
    def test_three_buffers_once_each_and_the_published_layout(self):
        tt, storages = dsv4_tensors()
        conn = registered(tt)
        self.assertEqual(
            conn.moriio_wrapper.registered, [(b, n, 0) for b, n in storages]
        )
        meta = conn._started[0]
        self.assertEqual(len(meta.page_buffer_descs), 3)
        self.assertEqual(meta.page_desc, meta.page_buffer_descs[0])
        self.assertEqual(meta.page_region_buffers, [0, 0] + [1] * N_CSA + [2] * N_CSA)
        self.assertEqual(len(meta.page_regions), 62)
        self.assertEqual(sum(u for _, u, _ in meta.page_regions), PAGE_UNIT)
        # Offsets are relative to the region's buffer.
        self.assertEqual(meta.page_regions[0][0], 0)
        self.assertEqual(meta.page_regions[2][0], 0)
        self.assertEqual(meta.page_regions[3][0], NUM_BLOCKS * IDX_DATA_UNIT)
        nope_bytes = PLANE_ROWS * ROW_NOPE
        rope_end = nope_bytes + PLANE_ROWS * ROW_ROPE
        self.assertEqual(
            meta.slot_layout,
            [
                [
                    0,
                    nope_bytes - NUM_SLOTS * UNIT_NOPE,
                    UNIT_NOPE,
                    NUM_SLOTS * UNIT_NOPE,
                    True,
                    "dsv4.kv_nope",
                    LAYOUT_ID,
                ],
                [
                    0,
                    rope_end - NUM_SLOTS * UNIT_ROPE,
                    UNIT_ROPE,
                    NUM_SLOTS * UNIT_ROPE,
                    True,
                    "dsv4.kv_rope",
                    LAYOUT_ID,
                ],
            ],
        )
        self.assertEqual(meta.num_state_slots, NUM_SLOTS)
        self.assertIsNone(meta.state_descs)
        # Without transfer slots every slot is a live one: a push never waits
        # for a staging copy.
        self.assertEqual(conn._first_transfer_slot, NUM_SLOTS)
        self.assertTrue(
            conn._state_source_ready({"src_slot_index": 511, "transfer_id": 1})
        )

    def test_transfer_slots_keep_the_staged_path(self):
        conn = registered(dsv4_tensors()[0], transfer_slots=8)
        self.assertEqual(conn._first_transfer_slot, NUM_SLOTS - 8)
        self.assertFalse(
            conn._state_source_ready({"src_slot_index": 505, "transfer_id": 1})
        )

    def test_a_buffer_without_a_fabric_handle_is_refused(self):
        conn = make_connector()
        conn.moriio_wrapper = FakeWrapper(b"P", handle=False)
        with self.assertRaisesRegex(RuntimeError, "has no fabric handle"):
            conn.register_kv_caches({}, dsv4_tensors()[0], num_blocks=NUM_BLOCKS)

    def test_unsupported_combinations_fail_loudly(self):
        tt = dsv4_tensors()[0]
        cases = [
            ({"pp": 2}, "PP 1 only"),
            ({"dcp": 2}, "without DCP"),
            ({"producer": False, "mode": "read"}, "write mode only"),
            ({"mode": "read"}, "on both the producer and the consumer"),
        ]
        for kw, msg in cases:
            with self.subTest(kw=kw), self.assertRaisesRegex(NotImplementedError, msg):
                registered(tt, **kw)
        conn = make_connector()
        with self.assertRaisesRegex(NotImplementedError, "publishes both"):
            conn.register_kv_caches(
                {"layer_0": types.SimpleNamespace(per_request_state=True)},
                tt,
                NUM_BLOCKS,
            )

    def test_a_missing_slot_plane_is_refused(self):
        tt = dsv4_tensors()[0]
        tt.swa_block_regions = tt.swa_block_regions[:1]
        with self.assertRaisesRegex(ValueError, "declares 2 full SLOT regions"):
            registered(tt)

    def test_slot_regions_beside_full_slots_are_refused(self):
        tt = dsv4_tensors()[0]
        tt.slot_regions = [KVTransferRegion(0, 10, 10)]
        with self.assertRaisesRegex(NotImplementedError, "no separate slot_regions"):
            registered(tt)

    def test_a_slot_region_of_the_wrong_size_is_refused(self):
        tt = dsv4_tensors()[0]
        tt.num_slots = 500
        with self.assertRaisesRegex(ValueError, "not 500 slots"):
            registered(tt)

    def test_a_consumer_index_map_is_refused(self):
        tt, _ = dsv4_tensors()
        tt.block_region_consumer_indices = list(range(len(tt.pages)))
        with self.assertRaisesRegex(
            NotImplementedError, "block_region_consumer_indices"
        ):
            registered(tt)

    def test_registration_without_a_layout_id_is_refused_before_registering(self):
        conn = make_connector()
        with self.assertRaisesRegex(ValueError, "versioned layout id"):
            conn.register_kv_caches({}, dsv4_tensors(layout_id=None)[0], NUM_BLOCKS)
        self.assertEqual(conn.moriio_wrapper.registered, [])

    def test_a_layout_without_slots_keeps_the_single_pool_path(self):
        """No SLOT regions: one registration, no new handshake fields."""
        tt, _ = dsv4_tensors()
        tt.swa_block_regions = []
        pool = (0x7F00_0000_0000, 1 << 44)
        with mock.patch.object(fabric, "_pool_range", pool):
            conn = registered(tt)
        self.assertEqual(conn.moriio_wrapper.registered, [(pool[0], pool[1], 0)])
        meta = conn._started[0]
        self.assertIsNone(meta.page_buffer_descs)
        self.assertIsNone(meta.slot_layout)
        self.assertIsNone(conn._slot_layout)

    def test_an_empty_pool_is_not_allocated(self):
        cfg = types.SimpleNamespace(kv_transfer_config={"moriio_backend": "fabric"})
        with mock.patch.object(mc, "allocate_fabric_pool") as alloc:
            self.assertIsNone(mc.MoRIIOConnector.allocate_kv_pool(cfg, 0, "cuda:0"))
            alloc.assert_not_called()
            mc.MoRIIOConnector.allocate_kv_pool(cfg, 4096, "cuda:0")
            alloc.assert_called_once_with(4096, "cuda:0")


class HandshakeTest(unittest.TestCase):
    def test_sessions_one_per_buffer(self):
        producer, consumer, engine = pair()
        sessions, pages, slots = producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(len(sessions), 3)
        self.assertEqual(
            producer.moriio_wrapper.sessions,
            list(zip(producer._page_descs, consumer._page_descs)),
        )
        self.assertEqual(len(pages), 62)
        self.assertEqual([s[3] // s[2] for s in slots], [480, 480])
        # Cached: a second request builds nothing.
        producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(len(producer.moriio_wrapper.sessions), 3)

    def test_slot_geometry_mismatch_is_refused_before_any_session(self):
        producer, _, engine = pair(unit_rope=UNIT_ROPE + 128)
        with self.assertRaisesRegex(ValueError, "SLOT region 1 differs"):
            producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(producer.moriio_wrapper.sessions, [])

    def test_a_role_mismatch_is_refused(self):
        producer, _, engine = pair(roles=("dsv4.kv_nope", "dsv4.kv_rope_v2"))
        with self.assertRaisesRegex(ValueError, "first difference at region 1"):
            producer._get_or_build_buffer_sessions(engine)

    def test_a_peer_without_slot_support_is_refused(self):
        producer, _, engine = pair()
        producer.remote_moriio_metadata[engine].slot_layout = None
        with self.assertRaisesRegex(ValueError, "advertised no PAGE \\+ SLOT layout"):
            producer._get_or_build_buffer_sessions(engine)

    def test_our_own_descriptor_back_is_refused(self):
        producer, _, engine = pair()
        meta = producer.remote_moriio_metadata[engine]
        meta.page_buffer_descs[1] = producer._page_descs[1]
        with self.assertRaisesRegex(ValueError, "our own KV buffer descriptor"):
            producer._get_or_build_buffer_sessions(engine)

    def test_other_buffer_grouping_is_refused(self):
        producer, _, engine = pair()
        bufs = producer.remote_moriio_metadata[engine].page_region_buffers
        bufs[5], bufs[40] = bufs[40], bufs[5]
        # The peer-layout check sees the moved region past its buffer first.
        with self.assertRaisesRegex(ValueError, "groups its PAGE regions|past its"):
            producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(producer.moriio_wrapper.sessions, [])

    def test_a_layout_id_mismatch_is_refused_before_any_session(self):
        producer, _, engine = pair(layout_id=LAYOUT_ID.replace("natural", "shuffled"))
        with self.assertRaisesRegex(ValueError, "layout"):
            producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(producer.moriio_wrapper.sessions, [])

    def test_a_peer_without_a_layout_id_is_refused(self):
        producer, consumer, engine = pair()
        self.assertEqual(
            [row[6] for row in consumer._started[0].slot_layout], [LAYOUT_ID] * 2
        )
        meta = producer.remote_moriio_metadata[engine]
        meta.slot_layout = [row[:6] for row in meta.slot_layout]
        with self.assertRaisesRegex(ValueError, "layout"):
            producer._get_or_build_buffer_sessions(engine)

    def test_a_ragged_peer_slot_total_is_refused_before_any_session(self):
        producer, _, engine = pair()
        producer.remote_moriio_metadata[engine].slot_layout[0][3] += 5
        with self.assertRaisesRegex(ValueError, "not 480 whole slots"):
            producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(producer.moriio_wrapper.sessions, [])

    def test_a_peer_slot_count_unlike_its_published_count_is_refused(self):
        producer, _, engine = pair()
        producer.remote_moriio_metadata[engine].num_state_slots = 512
        with self.assertRaisesRegex(ValueError, "not 512 whole slots"):
            producer._get_or_build_buffer_sessions(engine)

    def test_a_peer_registration_too_small_is_refused_before_any_session(self):
        producer, _, engine = pair()
        meta = producer.remote_moriio_metadata[engine]
        fields = msgpack.unpackb(meta.page_buffer_descs[2], raw=True)
        fields[5] = 1024  # the peer registered only 1 KiB of its scale pool
        meta.page_buffer_descs[2] = msgpack.packb(fields)
        with self.assertRaisesRegex(ValueError, "past its 1024-byte buffer 2"):
            producer._write_blocks(push(), engine)
        self.assertEqual(producer.moriio_wrapper.sessions, [])
        self.assertEqual(producer.moriio_wrapper.writes, [])

    def test_the_wire_format_without_slots_is_unchanged(self):
        """A layout without SLOTs encodes exactly as before the new fields."""

        class Old(msgspec.Struct, omit_defaults=True, dict=True, kw_only=True):
            engine_id: str
            agent_metadata: bytes
            kv_caches_base_addr: list[int] | None = None
            num_blocks: int = 0
            block_len: int = 0
            attn_backend_name: str = "aiter"
            state_descs: dict[str, bytes] | None = None
            state_slot_bytes: dict[str, int] | None = None
            num_state_slots: int = 0
            region_layout: str | None = None
            page_desc: bytes | None = None
            page_regions: list[list] | None = None

        kw = {
            "engine_id": "e",
            "agent_metadata": b"a",
            "num_blocks": 7,
            "block_len": 256,
            "page_desc": b"d",
            "page_regions": [[0, 16, "r"]],
            "state_descs": {"k": b"x"},
            "state_slot_bytes": {"k": 8},
            "num_state_slots": 4,
        }
        enc = msgspec.msgpack.Encoder()
        self.assertEqual(enc.encode(MoRIIOAgentMetadata(**kw)), enc.encode(Old(**kw)))
        # And a peer without the new fields decodes a SLOT layout's metadata.
        new = registered(dsv4_tensors()[0])._started[0]
        old = msgspec.msgpack.Decoder(Old).decode(enc.encode(new))
        self.assertEqual(old.page_regions, new.page_regions)


class WriteTest(unittest.TestCase):
    def setUp(self):
        self.p, self.d, self.engine = pair()

    def request(self, **kw):
        return push(
            **{
                "src_block_ids": [10, 11, 12, 40, 41],
                "dst_block_ids": [100, 101, 102, 7],
                "dst_slot_index": 479,
                **kw,
            }
        )

    def test_one_batch_per_buffer_with_the_slot_in_the_plane_batch(self):
        req = self.request()
        statuses = self.p._write_blocks(req, self.engine)
        writes = self.p.moriio_wrapper.writes
        self.assertEqual(len(statuses), 3)
        self.assertEqual(
            [w[3] for w in writes], [("session", 0), ("session", 1), ("session", 2)]
        )
        runs = [(10, 100, 3), (40, 7, 1)]
        sizes0, l0, r0, _ = writes[0]
        # Buffer 0: 2 planes x 2 runs of PAGE blocks, then the 2 slot units.
        self.assertEqual(len(sizes0), 2 * 2 + 2)
        un, ur = ENVELOPE_ROWS * ROW_NOPE, ENVELOPE_ROWS * ROW_ROPE
        p_rope = self.p._page_regions[1][0]
        d_rope = self.d._page_regions[1][0]
        self.assertEqual(sizes0[:4], [3 * un, 1 * un, 3 * ur, 1 * ur])
        self.assertEqual(l0[:4], [10 * un, 40 * un, p_rope + 10 * ur, p_rope + 40 * ur])
        self.assertEqual(r0[:4], [100 * un, 7 * un, d_rope + 100 * ur, d_rope + 7 * ur])
        _, po, pu, pt, _, _ = self.p._slot_layout[0]
        _, do, du, dt, _, _ = self.d._slot_layout[0]
        self.assertEqual(sizes0[4:], [UNIT_NOPE, UNIT_ROPE])
        self.assertEqual(l0[4], po + pt - (3 + 1) * pu)
        self.assertEqual(r0[4], do + dt - (479 + 1) * du)
        self.assertEqual(r0[4], do)  # the consumer's last slot sits at its base
        # Buffers 1 and 2: 30 regions x 2 runs each, offsets in their buffer.
        for w, unit in ((writes[1], IDX_DATA_UNIT), (writes[2], IDX_SCALE_UNIT)):
            self.assertEqual(len(w[0]), N_CSA * len(runs))
            self.assertEqual(w[1][2], NUM_BLOCKS * unit + 10 * unit)
            self.assertEqual(w[2][2], NUM_BLOCKS * unit + 100 * unit)
        total = sum(sum(w[0]) for w in writes)
        self.assertEqual(total, 4 * PAGE_UNIT + UNIT_NOPE + UNIT_ROPE)
        self.assertEqual(req["_page_stats"][1], total)

    def test_no_write_is_posted_when_the_slot_cannot_move(self):
        for kw, msg in (
            ({"dst_slot_index": 480}, "destination slot 480"),
            ({"src_slot_index": 512}, "source slot 512"),
            ({"src_slot_index": -1}, "names slot -1"),
            ({"decode_tp_size": 2}, "equal TP only"),
            ({"dst_block_ids": [100, 101, 100]}, "appear more than once"),
        ):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, msg):
                self.p._write_blocks(self.request(**kw), self.engine)
        self.assertEqual(self.p.moriio_wrapper.writes, [])

    def test_out_of_range_blocks_are_refused_before_any_post(self):
        for kw in (
            {"dst_block_ids": [NUM_BLOCKS]},
            {"src_block_ids": [NUM_BLOCKS + 3]},
            {"dst_block_ids": [-1]},
            # Past the PAGE region but inside the registered plane allocation:
            # it would land in the SLOT rows; only the block range sees it.
            {"dst_block_ids": [NUM_BLOCKS + 500]},
        ):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "outside"):
                self.p._write_blocks(push(**kw), self.engine)
        self.assertEqual(self.p.moriio_wrapper.writes, [])
        self.assertEqual(len(self.p._write_blocks(push(), self.engine)), 3)

    def test_a_failed_post_after_the_first_settles_as_failed(self):
        self.p.moriio_wrapper.fail_write_at = 1
        statuses = self.p._write_blocks(self.request(), self.engine)
        self.assertEqual(len(statuses), 2)
        self.assertIs(statuses[-1], mc._POST_FAILED)

    def test_a_failed_first_post_raises(self):
        self.p.moriio_wrapper.fail_write_at = 0
        with self.assertRaisesRegex(RuntimeError, "post failed"):
            self.p._write_blocks(self.request(), self.engine)


class ConsumerAskTest(unittest.TestCase):
    """`_request_write` refuses a receive that cannot carry its slot."""

    def consumer(self):
        conn = registered(dsv4_tensors()[0], producer=False, key=b"D")
        conn._regions = None
        conn.dcp_interleave = 1
        conn.request_id_to_transfer_id = {}
        conn.failed = []
        conn._fail_before_transfer = lambda req_id, meta: conn.failed.append(req_id)
        conn.moriio_wrapper.send_message = mock.Mock()
        conn._write_reports_lock = threading.Lock()
        conn._write_reports_expected = {}
        conn._awaiting_write = {}
        conn.local_ip, conn.base_handshake_port = D_HOST, 6301
        conn._write_timeout_s = 30.0
        conn._remote_tp_hosts = {}
        return conn

    def meta(self, **kw):
        m = types.SimpleNamespace(
            remote_block_ids=[1, 2, 3],
            local_block_ids=[4, 5],
            remote_slot_index=3,
            local_slot_index=7,
            tp_size=1,
            num_computed_blocks=0,
            src_block_skip_factor=1,
            remote_dcp_size=0,
            remote_pp_size=1,
            remote_pp_hosts=[],
            chunked_transfer=False,
            transfer_id=11,
            remote_handshake_port=6301,
            remote_dp_rank=2,
            remote_host=P_HOST,
        )
        m.__dict__.update(kw)
        return m

    def sent(self, conn):
        (frames, host, port), _ = conn.moriio_wrapper.send_message.call_args
        return msgpack.loads(frames[1]), host, port

    def test_refusals(self):
        for kw in (
            {"local_slot_index": -1},
            {"remote_slot_index": -1},
            {"tp_size": 2},
            {"chunked_transfer": True},
        ):
            with self.subTest(kw=kw):
                conn = self.consumer()
                conn._request_write("r", self.meta(**kw))
                self.assertEqual(conn.failed, ["r"])
                conn.moriio_wrapper.send_message.assert_not_called()

    def test_a_good_receive_asks_the_producer_dp_rank_with_both_slots(self):
        conn = self.consumer()
        conn._request_write("r", self.meta())
        self.assertEqual(conn.failed, [])
        req, host, port = self.sent(conn)
        self.assertEqual((req["src_slot_index"], req["dst_slot_index"]), (3, 7))
        self.assertEqual((host, port), (P_HOST, 6301 + 2))
        self.assertEqual(req["dst_block_ids"], [4, 5])


class VerifyDigestTest(unittest.TestCase):
    """ATOM_MORIIO_VERIFY digests a slot through views of the real storage."""

    def test_slot_views_and_reverse_order(self):
        unit, slots, blocks, bunit = 16, 4, 3, 8
        pool = torch.zeros(blocks * bunit + 5 + slots * unit, dtype=torch.uint8)
        page = PageRegion(
            KVTransferRegion(pool.data_ptr(), blocks * bunit, bunit, semantic_role="p"),
            view=pool[: blocks * bunit].view(-1, 1, bunit),
        )
        slot_base = pool.data_ptr() + pool.numel() - slots * unit
        tt = KVTransferTensors(
            pages=[page],
            swa_block_regions=[
                KVTransferRegion(slot_base, slots * unit, unit, True, "p")
            ],
            num_slots=slots,
            expected_full_slot_region_count=1,
            paged_state_checkpoint_spec=types.SimpleNamespace(layout_id="t"),
        )
        conn = make_connector(verify=True)
        # CPU views have no device index; the connector then asks torch.cuda.
        with mock.patch.object(torch.cuda, "current_device", return_value=0):
            conn.register_kv_caches({}, tt, num_blocks=blocks)
        self.assertEqual(
            conn.moriio_wrapper.registered, [(pool.data_ptr(), pool.numel(), 0)]
        )
        zero = {name: 0 for name, _, _ in conn._slot_views}
        before = conn._state_digest(1)
        self.assertEqual(list(before), ["slot.0.p"])
        # Slot 1 of a reverse-indexed region is the second unit from the end.
        pool[pool.numel() - 2 * unit] = 7
        self.assertNotEqual(conn._state_digest(1), before)
        self.assertEqual(conn._state_digest(0), zero)
        pool[pool.numel() - unit] = 9  # slot 0
        self.assertNotEqual(conn._state_digest(0), zero)
        # A write into the source slot while the push runs is reported.
        conn._diag_post_ready = False
        req = {"transfer_id": 5, "src_slot_index": 2, "_page_src": [0, 1]}
        req["page_digest"] = conn._page_digests([0, 1])
        req["state_digest"] = conn._state_digest(2)
        pool[pool.numel() - 3 * unit + 4] = 1  # slot 2
        with self.assertLogs("atom", "ERROR") as logs:
            conn._recheck_page_source(req)
        self.assertIn("source slot 2 changed during the push", logs.output[0])


class BlockCountTest(unittest.TestCase):
    """The block count keeps PAGE blocks out of the SLOT rows that follow
    them in the same allocation, on both ends."""

    def test_a_block_count_past_a_page_region_is_refused_at_registration(self):
        conn = make_connector()
        with self.assertRaisesRegex(ValueError, "less than 4097 blocks"):
            conn.register_kv_caches({}, dsv4_tensors()[0], num_blocks=NUM_BLOCKS + 1)
        self.assertEqual(conn.moriio_wrapper.registered, [])

    def test_a_peer_whose_blocks_run_into_its_slots_is_refused(self):
        producer, _, engine = pair()
        producer.remote_moriio_metadata[engine].num_blocks = NUM_BLOCKS + 1
        with self.assertRaisesRegex(ValueError, "overlaps SLOT region|past its"):
            producer._get_or_build_buffer_sessions(engine)
        self.assertEqual(producer.moriio_wrapper.sessions, [])


def serviceable(p, engine):
    """A producer whose write service runs for real, with the consumer's
    handshake, staging and KV-ready gates open and its reports recorded."""
    import collections
    import queue

    p._write_requests = queue.Queue()
    p._pending_writes = []
    p._write_ids = {}
    p._finished_writes = collections.deque()
    p._sending_writes = {}
    p._pushes_done = {}
    p._done_sending_lock = threading.Lock()
    p.done_sending = set()
    p._handshake_timeout_s = 300.0
    p._write_timeout_s = 600.0
    p._transfer_stats = False
    p._remote_agents = {engine: {"agent"}}
    p._handshake_lock = threading.Lock()
    p._write_handshakes = {}
    p._region_sessions = {}
    p._built_state_sessions = {}
    p.layer_name_to_remote_kv_cache_metadata = {}
    p._retired_sessions = []
    p._recving_transfers = {}
    p._write_engine_id = lambda r: engine
    p._state_source_ready = lambda r: True
    p._source_ready = lambda transfer_id: True
    p.reports = []
    p.moriio_wrapper.send_message = lambda frames, host, port: p.reports.append(
        msgpack.loads(frames[1])
    )
    return p


def ask_push(**kw):
    """A WRITE_REQ as the consumer sends it."""
    return push(
        decode_req_id="r",
        decode_host=D_HOST,
        decode_handshake_port=6301,
        decode_dp_rank=0,
        decode_tp_rank=0,
        **kw,
    )


class WriteServiceTest(unittest.TestCase):
    def test_a_push_refused_before_any_post_keeps_the_peers_handshake(self):
        p, _, e = pair()
        serviceable(p, e)
        p._write_requests.put(ask_push(dst_block_ids=[NUM_BLOCKS + 7]))
        p._service_write_requests()
        self.assertEqual(p.moriio_wrapper.writes, [])
        self.assertIn(e, p._remote_agents)  # not forgotten
        self.assertEqual([r["ok"] for r in p.reports], [False])
        # This rank's own request: its source is released.
        self.assertEqual(p.done_sending, {9})

    def test_a_good_push_is_posted(self):
        p, _, e = pair()
        serviceable(p, e)
        p._write_requests.put(ask_push())
        p._service_write_requests()
        self.assertEqual(len(p.moriio_wrapper.writes), 3)


class _Executor:
    """A handshake executor whose futures complete when the test says so."""

    def __init__(self):
        self.pending = []

    def submit(self, fn, *args):
        future = Future()
        self.pending.append((future, fn, args))
        return future

    def run(self):
        for future, fn, args in self.pending:
            future.set_result(fn(*args))
        self.pending = []


class PeerIdentityTest(unittest.TestCase):
    """A restarted consumer, with the real `_forget_peer` and a handshake that
    meets whichever consumer process listens at the host and port now."""

    def ready_pair(self):
        p, d, e = pair()
        serviceable(p, e)
        p._handshake_executor = _Executor()
        p._handshake_identities = {e: identity(d)}  # our first handshake's
        p.listening = d

        def handshake_now(host, port, tp_size, engine_id, dp_rank, tp_rank):
            handshake(p, p.listening, engine_id)
            return {"agent"}

        p._execute_handshake = handshake_now
        return p, d, e

    def ask(self, conn=None, **kw):
        r = {
            "transfer_id": 9,
            "decode_host": "D",
            "decode_handshake_port": 6301,
            "decode_dp_rank": 0,
            "decode_tp_rank": 0,
        }
        if conn is not None:
            r["decode_agent_crc"] = identity(conn)
        r.update(kw)
        return r

    def ready(self, p, request):
        """`_write_target_ready`, letting a handshake it starts complete."""
        ready = p._write_target_ready(request)
        if ready is None:
            p._handshake_executor.run()
            ready = p._write_target_ready(request)
        return ready

    def test_the_same_process_or_no_identity_changes_nothing(self):
        p, d, e = self.ready_pair()
        self.assertTrue(p._write_target_ready(self.ask(d)))
        self.assertTrue(p._write_target_ready(self.ask()))
        self.assertIn(e, p._remote_agents)
        self.assertEqual(p._handshake_executor.pending, [])

    def test_a_restarted_consumer_is_handshaken_again(self):
        p, d, e = self.ready_pair()
        p.listening = d2 = restarted(d)
        self.assertIsNone(p._write_target_ready(self.ask(d2)))  # forgot, handshaking
        self.assertNotIn(e, p._remote_agents)
        p._handshake_executor.run()
        self.assertTrue(p._write_target_ready(self.ask(d2)))
        # The process our first handshake met is gone.
        self.assertEqual(p._retired_identities[e], {identity(d)})

    def test_a_dead_processs_push_is_refused_after_a_failure_forget(self):
        """The consumer dies, a write to it fails and the peer is forgotten;
        a push it had queued must not be written into its successor."""
        p, d, e = self.ready_pair()
        p._forget_peer(e)
        p.listening = d2 = restarted(d)
        with self.assertLogs("atom", "ERROR"):
            self.assertFalse(self.ready(p, self.ask(d)))
        self.assertTrue(p._write_target_ready(self.ask(d2)))

    def test_a_dead_processs_push_is_refused_on_the_poll_completing_a_handshake(
        self,
    ):
        p, d, _ = self.ready_pair()
        p.listening = d2 = restarted(d)
        self.assertIsNone(p._write_target_ready(self.ask(d2)))  # starts it
        # The dead process's push was queued first, so it is polled first.
        p._handshake_executor.run()
        with self.assertLogs("atom", "ERROR"):
            self.assertFalse(p._write_target_ready(self.ask(d)))
        self.assertTrue(p._write_target_ready(self.ask(d2)))

    def test_a_live_consumer_is_never_locked_out(self):
        """Failure forget, then the new process's push, a stale push, and
        more of the new process's pushes."""
        p, d, e = self.ready_pair()
        p._forget_peer(e)
        p.listening = d2 = restarted(d)
        self.assertTrue(self.ready(p, self.ask(d2)))
        with self.assertLogs("atom", "ERROR"):
            self.assertFalse(self.ready(p, self.ask(d)))
        results = [self.ready(p, self.ask(d2)) for _ in range(3)]
        self.assertEqual(results, [True, True, True])
        self.assertNotIn(identity(d2), p._retired_identities[e])

    def test_a_stale_handshake_result_never_locks_out_the_successor(self):
        """A dead process's ask starts a handshake the dying process still
        answers, then leaves the queue without polling it; the successor's
        first ask completes that result."""
        p, d, e = self.ready_pair()
        p._forget_peer(e)
        self.assertIsNone(p._write_target_ready(self.ask(d)))  # starts it
        p._handshake_executor.run()  # the old process answers
        p.listening = d2 = restarted(d)
        p._write_target_ready(self.ask(d2))
        results = [self.ready(p, self.ask(d2)) for _ in range(3)]
        self.assertEqual(results, [True, True, True])
        self.assertNotIn(identity(d2), p._retired_identities[e])

    def test_a_stale_ask_polling_a_fresh_handshake_is_never_written(self):
        """No earlier handshake identity on record: the successor's ask
        starts the handshake, a stale ask completes it."""
        p, d, e = self.ready_pair()
        p._handshake_identities = {}
        p.listening = d2 = restarted(d)
        self.assertIsNone(p._write_target_ready(self.ask(d2)))
        p._handshake_executor.run()
        stale = [self.ready(p, self.ask(d)) for _ in range(2)]
        self.assertNotIn(True, stale)
        self.assertTrue(self.ready(p, self.ask(d2)))
        self.assertNotIn(identity(d2), p._retired_identities.get(e, set()))

    def test_agent_identity_is_the_engine_key(self):
        a = msgpack.packb([b"atom:k+uuid1", b"n", 1])
        b = msgpack.packb([b"atom:k+uuid1", b"other", 2])
        c = msgpack.packb([b"atom:k+uuid2", b"n", 1])
        self.assertEqual(mc._agent_identity(a), mc._agent_identity(b))
        self.assertNotEqual(mc._agent_identity(a), mc._agent_identity(c))
        self.assertIsNone(mc._agent_identity(None))
        # Not a packed EngineDesc: the whole packing.
        self.assertEqual(mc._agent_identity(b"\xc1"), zlib.crc32(b"\xc1"))

    def test_write_req_fields_are_validated(self):
        base = {
            "transfer_id": 1,
            "decode_handshake_port": 6301,
            "decode_req_id": "r",
            "decode_host": "h",
            "dst_block_ids": [],
            "src_block_ids": [],
        }
        valid = mc.MoRIIOConnector._is_valid_write_request
        self.assertTrue(valid({**base, "decode_agent_crc": 5, "producer_dp_rank": 3}))
        with self.assertLogs("atom", "ERROR"):
            self.assertFalse(valid({**base, "producer_dp_rank": "x"}))


def identity(conn):
    return mc._agent_identity(conn.moriio_wrapper.get_agent_metadata())


def restarted(consumer):
    """A new consumer process at the same host and port."""
    tt, _ = dsv4_tensors(base=0x7E00_0000_0000, num_slots=480)
    return registered(tt, producer=False, key=consumer.moriio_wrapper.key + b"'")


class MisroutedPushTest(unittest.TestCase):
    """A push asked of another producer DP rank is refused without touching
    this rank's own transfer of that id or the consumer's handshake."""

    def test_a_misrouted_push_releases_nothing(self):
        p, _, e = pair()
        serviceable(p, e)
        p.dp_rank = 1
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=2))
        p._service_write_requests()
        self.assertEqual(p.moriio_wrapper.writes, [])
        self.assertNotIn(77, p.done_sending)
        self.assertEqual(p._pushes_done, {})
        self.assertIn(e, p._remote_agents)
        self.assertEqual([r["ok"] for r in p.reports], [False])
        # This rank's real ask for transfer 77 is still accepted and served.
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=1))
        p._service_write_requests()
        self.assertEqual(len(p.moriio_wrapper.writes), 3)

    def test_a_genuine_ask_sharing_the_misrouted_asks_push_key_is_served(self):
        """Both queued before the service runs: the refusal must not drop the
        genuine ask as a duplicate."""
        p, _, e = pair()
        serviceable(p, e)
        p.dp_rank = 1
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=2))
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=1))
        p._service_write_requests()
        p._service_write_requests()
        self.assertEqual(len(p.moriio_wrapper.writes), 3)
        self.assertEqual([r["ok"] for r in p.reports], [False, True])
        self.assertEqual(p.done_sending, {77})

    def test_a_misrouted_ask_queued_behind_the_genuine_one_is_refused(self):
        p, _, e = pair()
        serviceable(p, e)
        p.dp_rank = 1
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=1))
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=2))
        p._service_write_requests()
        p._service_write_requests()
        self.assertEqual(len(p.moriio_wrapper.writes), 3)
        self.assertEqual(sorted(r["ok"] for r in p.reports), [False, True])
        self.assertEqual(p.done_sending, {77})

    def test_accepting_either_order_keeps_the_genuine_ask(self):
        """`_accept_write_request` itself refuses the foreign ask before it
        can occupy the push key."""
        for order in ((2, 1), (1, 2)):
            with self.subTest(order=order):
                p, _, e = pair()
                serviceable(p, e)
                p.dp_rank = 1
                for rank in order:
                    p._accept_write_request(
                        ask_push(transfer_id=9, producer_dp_rank=rank)
                    )
                pending = [r["producer_dp_rank"] for r, _ in p._pending_writes]
                self.assertEqual(pending, [1])
                self.assertEqual([r["ok"] for r in p.reports], [False])

    def test_a_misrouted_ask_after_the_genuine_push_finished_releases_nothing(self):
        p, _, e = pair()
        serviceable(p, e)
        p.dp_rank = 1
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=1))
        p._service_write_requests()
        p._service_write_requests()
        self.assertEqual(p.done_sending, {77})
        p.done_sending.clear()
        finished = dict(p._write_ids)
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=2))
        p._service_write_requests()
        self.assertEqual(p.done_sending, set())  # nothing released again
        self.assertEqual(p._write_ids, finished)
        self.assertEqual([r["ok"] for r in p.reports], [True, False])

    def test_a_misrouted_ask_behind_a_genuine_push_in_flight_is_answered(self):
        p, _, e = pair()
        serviceable(p, e)
        p.dp_rank = 1

        class Pending:
            def Succeeded(self) -> bool:
                return False

            def Failed(self) -> bool:
                return False

        p.moriio_wrapper.write_remote_data_status = lambda *a: Pending()
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=1))
        p._service_write_requests()  # the genuine push is in flight
        p._write_requests.put(ask_push(transfer_id=77, producer_dp_rank=2))
        p._service_write_requests()
        self.assertEqual([r["ok"] for r in p.reports], [False])
        self.assertEqual(len(p._sending_writes), 1)  # the genuine push, untouched

    def test_the_ask_carries_identity_and_producer_rank(self):
        ask = ConsumerAskTest()
        conn = ask.consumer()
        conn._request_write("r", ask.meta())
        req = ask.sent(conn)[0]
        self.assertEqual(req["producer_dp_rank"], 2)
        self.assertEqual(req["decode_agent_crc"], identity(conn))

    def test_a_consumer_without_slots_sends_neither(self):
        ask = ConsumerAskTest()
        conn = ask.consumer()
        conn._slot_layout = None
        conn._request_write("r", ask.meta())
        req = ask.sent(conn)[0]
        self.assertNotIn("decode_agent_crc", req)
        self.assertNotIn("producer_dp_rank", req)


class RetiredSessionsTest(unittest.TestCase):
    def forgotten(self, slots=True):
        p, _, e = pair()
        serviceable(p, e)
        p._get_or_build_buffer_sessions(e)
        p._forget_peer(e)
        if not slots:
            p._slot_layout = None
        return p

    def test_released_once_nothing_is_in_flight(self):
        p = self.forgotten()
        self.assertEqual(len(p._retired_sessions), 1)
        p._sending_writes = {(1, 0, 0): ([("status", 1)], {})}
        p._release_retired_sessions()
        self.assertEqual(len(p._retired_sessions), 1)  # a push may still use them
        p._sending_writes = {}
        p._release_retired_sessions()
        self.assertEqual(p._retired_sessions, [])

    def test_other_layouts_keep_them_as_before(self):
        p = self.forgotten(slots=False)
        p._release_retired_sessions()
        self.assertEqual(len(p._retired_sessions), 1)

    def test_one_retired_during_the_in_flight_check_is_kept(self):
        p = self.forgotten()

        class Racing(dict):
            def __bool__(self):
                p._retired_sessions.append("retired meanwhile")
                return False

        p._sending_writes = Racing()
        p._release_retired_sessions()
        self.assertEqual(p._retired_sessions, ["retired meanwhile"])


class ProducerInstanceTest(unittest.TestCase):
    """A restarted producer refuses a push asked of the instance before it."""

    def test_a_push_for_another_instance_releases_nothing(self):
        p, _, e = pair()
        serviceable(p, e)
        p._instance_nonce = "new"
        p._write_requests.put(ask_push(transfer_id=5, producer_nonce="old"))
        p._service_write_requests()
        self.assertEqual(p.moriio_wrapper.writes, [])
        self.assertNotIn(5, p.done_sending)
        self.assertIn(e, p._remote_agents)
        p._write_requests.put(ask_push(transfer_id=6, producer_nonce="new"))
        p._service_write_requests()
        self.assertEqual(len(p.moriio_wrapper.writes), 3)

    def test_a_full_slot_ask_without_the_id_is_refused(self):
        """It can only come from a consumer without this change or a router
        that dropped the id; an ask from before a restart looks the same."""
        p, _, e = pair()
        serviceable(p, e)
        p._instance_nonce = "new"
        p._write_requests.put(ask_push(transfer_id=6))
        p._service_write_requests()
        self.assertEqual(p.moriio_wrapper.writes, [])
        self.assertNotIn(6, p.done_sending)
        self.assertEqual([r["ok"] for r in p.reports], [False])
        self.assertIn(e, p._remote_agents)

    def test_other_layouts_need_no_id(self):
        """A producer without full SLOT regions (Kimi-K3, RDMA) or without an
        instance id accepts an ask that carries none, as before."""
        p, _, _ = pair()
        ask = ask_push(transfer_id=6)
        p._instance_nonce = "new"
        p._slot_layout = None
        self.assertIsNone(p._foreign_ask_reason(ask))
        p, _, _ = pair()
        p._instance_nonce = None
        self.assertIsNone(p._foreign_ask_reason(ask))

    def test_the_nonce_travels_from_params_to_req_meta_to_the_ask(self):
        from atom.kv_transfer.disaggregation.types import ConnectorMetadata

        meta = ConnectorMetadata._build_req_meta(
            "r", [4, 5], {"remote_block_ids": [1, 2], "producer_nonce": "abc"}
        )
        self.assertEqual(meta.producer_nonce, "abc")
        self.assertIsNone(ConnectorMetadata._build_req_meta("r", [], {}).producer_nonce)
        ask = ConsumerAskTest()
        conn = ask.consumer()
        conn._request_write("r", ask.meta(producer_nonce="abc"))
        self.assertEqual(ask.sent(conn)[0]["producer_nonce"], "abc")
        base = {
            "transfer_id": 1,
            "decode_handshake_port": 6301,
            "decode_req_id": "r",
            "decode_host": "h",
            "dst_block_ids": [],
            "src_block_ids": [],
        }
        with self.assertLogs("atom", "ERROR"):
            self.assertFalse(
                mc.MoRIIOConnector._is_valid_write_request(
                    {**base, "producer_nonce": 5}
                )
            )

    def scheduler(self, kv_transfer_config, nonce="abc", family=Family.V4):
        config = types.SimpleNamespace(
            kv_transfer_config=kv_transfer_config,
            tensor_parallel_size=1,
            parallel_config=types.SimpleNamespace(
                data_parallel_size=4, data_parallel_rank=2
            ),
            kv_cache_block_size=256,
            decode_context_parallel_size=1,
            state_transfer_slots=0,
            kv_transfer_instance_nonce=nonce,
            hf_config=object(),
        )
        with (
            mock.patch.object(mc, "get_open_port", return_value=5555),
            mock.patch.object(mc, "get_ip", return_value=P_HOST),
            mock.patch("atom.utils.get_hf_text_config"),
            mock.patch("atom.utils.selector.attn_family", return_value=family),
        ):
            return mc.MoRIIOConnectorScheduler(config)

    def finished(self, sched):
        seq = types.SimpleNamespace(
            id=41,
            leave_reason=None,
            prefill_completed=True,
            output_tokens=[7],
            spec_token_ids=None,
            block_table=[3, 4],
            state_slot=9,
            prefix_cache_hit_tokens=0,
        )
        sched.request_finished(seq)
        return seq.kv_transfer_params_output

    def test_only_a_full_slot_fabric_producer_stamps_its_instance(self):
        fab = {"kv_role": "kv_producer", "moriio_backend": "fabric"}
        out = self.finished(self.scheduler(fab))
        self.assertEqual(
            (out["producer_nonce"], out["remote_slot_index"], out["dp_rank"]),
            ("abc", 9, 2),
        )
        for kw in (
            {"kv_transfer_config": {"kv_role": "kv_producer"}},  # RDMA
            {"kv_transfer_config": fab, "family": Family.KIMI_MLA},
            {"kv_transfer_config": fab, "nonce": ""},
        ):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertNotIn("producer_nonce", self.finished(self.scheduler(**kw)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
