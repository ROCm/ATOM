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
import contextlib
import importlib
import json
import os
import subprocess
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
    moriio_settings = load("atom.kv_transfer.disaggregation.moriio.settings")
    fabric = load("atom.kv_transfer.disaggregation.moriio.fabric")
    moriio_common = load("atom.kv_transfer.disaggregation.moriio.moriio_common")
    moriio_engine = load("atom.kv_transfer.disaggregation.moriio.moriio_engine")
    moriio_connector = load("atom.kv_transfer.disaggregation.moriio.moriio_connector")
    fabric_connector = load("atom.kv_transfer.disaggregation.moriio.fabric_connector")
    _META_DECODER = msgspec.msgpack.Decoder(moriio_common.MoRIIOAgentMetadata)

MoRIIOAgentMetadata = moriio_common.MoRIIOAgentMetadata
MoRIIOConstants = moriio_common.MoRIIOConstants
MoRIIOConnector = moriio_connector.MoRIIOConnector
MoRIIOConnectorScheduler = moriio_connector.MoRIIOConnectorScheduler
MoRIIOFabricConnector = fabric_connector.MoRIIOFabricConnector
_Region = moriio_connector._Region


def packed_desc(
    handle: bytes, vpod: int = 16, reason: str = "", ppod: str = ""
) -> bytes:
    return msgpack.packb(
        {"handle": handle, "vpod": vpod, "reason": reason, "ppod": ppod}
    )


def unpack_fake_desc(packed: bytes) -> SimpleNamespace:
    data = msgpack.unpackb(packed, raw=False)
    handle = data["handle"]
    return SimpleNamespace(
        fabric_handle=handle if any(handle) else b"",
        vpod_id=data["vpod"],
        vpod_ppod_id=data.get("ppod", ""),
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
            "hf_config": SimpleNamespace(architectures=None),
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
        mock.patch.dict(os.environ, {}, clear=False),
        mock.patch.multiple(
            moriio_connector,
            get_tp_group=lambda: tp_grp,
            get_dp_group=lambda: SimpleNamespace(rank_in_group=0, world_size=1),
            get_ip=lambda: "10.0.0.2",
            MoRIIOWrapper=lambda moriio_engine: wrapper,
        ),
        mock.patch.multiple(
            moriio_connector,
            create=True,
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
        os.environ.pop("ATOM_MORIIO_MODE", None)
        conn = cls(config)
    conn._start_handshake_listener = lambda meta: setattr(conn, "started_meta", meta)
    case.addCleanup(conn.zmq_context.term)
    case.addCleanup(conn._handshake_executor.shutdown, wait=False)
    return conn, wrapper


class FabricPrimitivesAndConfigTest(unittest.TestCase):
    def test_primitives_metadata_and_pool_span(self):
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

    def test_factory_resolution_topology_and_consumer_mode_validation(self):
        # Importing moriio.settings and resolving/validating moriio configs
        # must never attempt to import mori (even behind except ImportError).
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        script = (
            "import sys; from types import SimpleNamespace; "
            "sys.path.insert(0, sys.argv[1]);\n"
            "class _NoMori:\n"
            "  def find_spec(self, n, p=None, t=None):\n"
            "    if n == 'mori' or n.startswith('mori.'):\n"
            "      raise AssertionError(f'forbidden import: {n}')\n"
            "sys.meta_path.insert(0, _NoMori());\n"
            "from atom.kv_transfer.disaggregation.moriio import settings;\n"
            "from atom.kv_transfer.disaggregation.factory import KVConnectorFactory;\n"
            "fab = {'kv_connector': 'moriio', 'moriio_backend': 'fabric'};\n"
            "assert settings.resolve_backend({}) == 'moriio';\n"
            "assert settings.resolve_backend(fab) == 'moriio_fabric';\n"
            "assert KVConnectorFactory.connector_name({'kv_connector': 'moriio'})"
            " == 'moriio';\n"
            "assert KVConnectorFactory.connector_name(fab) == 'moriio_fabric';\n"
            "KVConnectorFactory.validate_config(SimpleNamespace("
            "kv_transfer_config=fab, pipeline_parallel_size=1, "
            "decode_context_parallel_size=1, prefill_context_parallel_size=1, "
            "sequence_parallel_size=1));\n"
            "assert not any(m == 'mori' or m.startswith('mori.') for m in sys.modules)"
        )
        probe = subprocess.run(
            [sys.executable, "-c", script, repo_root],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)

        # resolve_moriio_mode defaults to read and env overrides config.
        for cfg, env_mode, want in (
            ({}, "", "read"),
            ({"moriio_mode": "WRITE"}, "", "write"),
            ({"moriio_mode": "write"}, "read", "read"),
        ):
            self.assertEqual(
                moriio_settings.resolve_moriio_mode(cfg, env_mode=env_mode), want
            )
        with self.assertRaisesRegex(ValueError, "must be 'read' or 'write'"):
            moriio_settings.resolve_moriio_mode({"moriio_mode": "push"}, env_mode="")

        self.assertIn("moriio_fabric", PD_TRANSFER_BACKENDS)
        for cfg, want in (
            ({}, "moriio"),
            ({"moriio_backend": "RDMA"}, "moriio"),
            ({"moriio_backend": "Fabric"}, "moriio_fabric"),
        ):
            self.assertEqual(moriio_settings.resolve_backend(cfg), want)
        with self.assertRaisesRegex(ValueError, "must be 'rdma' or 'fabric'"):
            moriio_settings.resolve_backend({"moriio_backend": "fabirc"})
        with self.assertRaisesRegex(ValueError, "not a KV connector of its own"):
            KVConnectorFactory.canonical_name("moriio_fabric")
        with self.assertRaisesRegex(ValueError, "not a KV connector of its own"):
            KVConnectorFactory.validate_config(
                make_config({"kv_connector": "moriio_fabric"})
            )
        for cfg, want in (
            ({"kv_connector": "moriio", "moriio_backend": "fabric"}, "moriio_fabric"),
            ({"moriio_backend": "fabric"}, "moriio_fabric"),
            ({"kv_connector": "moriio"}, "moriio"),
        ):
            self.assertEqual(KVConnectorFactory.connector_name(cfg), want)

        prod_kv = {"kv_connector": "moriio", "moriio_backend": "fabric"}
        for ok_cfg in (
            {},
            {"kv_connector": "unknown_x"},
            {"kv_connector": 123},
            prod_kv,
        ):
            KVConnectorFactory.validate_config(make_config(ok_cfg))
        for bad_field in (
            "pipeline_parallel_size",
            "decode_context_parallel_size",
            "prefill_context_parallel_size",
            "sequence_parallel_size",
        ):
            with self.assertRaisesRegex(ValueError, bad_field):
                KVConnectorFactory.validate_config(
                    make_config(prod_kv, **{bad_field: 2})
                )

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ATOM_MORIIO_MODE", None)
            for bad_kv in (
                {**prod_kv, "kv_role": "kv_consumer"},
                {**prod_kv, "kv_role": "kv_consumer", "moriio_mode": "read"},
            ):
                with self.assertRaisesRegex(ValueError, "moriio_mode='write'"):
                    moriio_settings.resolve_backend(bad_kv)
            with self.assertRaisesRegex(ValueError, "moriio_mode='write'"):
                KVConnectorFactory.create_connector(
                    make_config({**prod_kv, "kv_role": "kv_consumer"}),
                    role="scheduler",
                )
            with self.assertRaisesRegex(ValueError, "moriio_mode='write'"):
                KVConnectorFactory.validate_config(
                    make_config({"moriio_backend": "fabric", "kv_role": "kv_consumer"})
                )

        stub_mods = {
            "atom.kv_transfer.disaggregation.moriio.moriio_connector": moriio_connector,
            "atom.kv_transfer.disaggregation.moriio.fabric_connector": fabric_connector,
        }
        with (
            mock.patch.dict(sys.modules, stub_mods),
            mock.patch.dict(os.environ, {"ATOM_MORIIO_MODE": "write"}),
        ):
            sched = KVConnectorFactory.create_connector(
                make_config({**prod_kv, "kv_role": "kv_consumer"}), role="scheduler"
            )
            self.assertIs(type(sched), MoRIIOConnectorScheduler)
            self.assertFalse(sched.is_producer)
            self.assertIs(
                KVConnectorFactory._worker_class("moriio_fabric", make_config(prod_kv)),
                MoRIIOFabricConnector,
            )

        multi_cfg = {"kv_connector": "multi", "connectors": [prod_kv]}
        for cfg in (prod_kv, multi_cfg):
            self.assertEqual(
                KVConnectorFactory.topology_mha_page_region_restrictors(
                    make_config(cfg)
                ),
                ("moriio_fabric",),
            )
        with self.assertRaisesRegex(ValueError, "pipeline_parallel_size"):
            KVConnectorFactory.validate_config(
                make_config(multi_cfg, pipeline_parallel_size=2)
            )
        from atom import config as atom_config

        with (
            mock.patch.object(
                atom_config,
                "get_hf_config",
                return_value=SimpleNamespace(num_hidden_layers=4),
            ),
            self.assertRaisesRegex(ValueError, "pipeline_parallel_size"),
        ):
            atom_config.Config(
                model="fake", kv_transfer_config=prod_kv, pipeline_parallel_size=2
            )

    def test_fabric_pool_memory_and_allocate_fabric_pool(self):
        import atom.utils as atom_utils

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
        fake_io = types.ModuleType("mori.io")
        fake_mori = types.ModuleType("mori")
        fake_mori.io = fake_io
        buf = torch.ones(16, dtype=torch.uint8)
        ptr = buf.data_ptr()
        calls, freed_ptrs, seen_iface, active_dev = [], [], [], []
        alloc_devs, wrap_devs = [], []

        @contextlib.contextmanager
        def fake_cuda_dev(idx):
            active_dev.append(idx)
            try:
                yield
            finally:
                active_dev.pop()

        fake_io.fabric_alloc = lambda n, d: (
            calls.append((n, d)) or alloc_devs.append(active_dev[-1]) or ptr
        )
        fake_io.fabric_free = freed_ptrs.append

        def fake_as_tensor(obj, device=None):
            wrap_devs.append(active_dev[-1])
            seen_iface.append((obj.__cuda_array_interface__, str(device), obj))
            return buf

        had_attr = hasattr(atom_utils, "mori_fabric")
        orig_attr = getattr(atom_utils, "mori_fabric", None)

        def restore_pkg():
            if had_attr:
                atom_utils.mori_fabric = orig_attr
            elif hasattr(atom_utils, "mori_fabric"):
                delattr(atom_utils, "mori_fabric")

        self.addCleanup(restore_pkg)
        with (
            mock.patch.dict(sys.modules, {"mori": fake_mori, "mori.io": fake_io}),
            mock.patch.object(torch.cuda, "device", side_effect=fake_cuda_dev),
            mock.patch.object(torch, "as_tensor", side_effect=fake_as_tensor),
        ):
            sys.modules.pop("atom.utils.mori_fabric", None)
            if hasattr(atom_utils, "mori_fabric"):
                delattr(atom_utils, "mori_fabric")
            mori_fabric = importlib.import_module("atom.utils.mori_fabric")

            freed = []
            ok_buf = mori_fabric.ExternalPtrOwner(0x5678, 64, freed.append)
            ok_buf.release()
            ok_buf.release()
            self.assertEqual(freed, [0x5678])
            mori_fabric.ExternalPtrOwner(0x9000, 32).release()
            sentinel = object()
            self.assertIs(
                mori_fabric.wrap_device_ptr(ptr, 16, "cuda:2", keepalive=sentinel),
                buf,
            )
            self.assertEqual(wrap_devs[-1], 2)
            self.assertIs(seen_iface[-1][2]._keepalive, sentinel)
            for bad_dev in ("cuda", "cpu:0"):
                with self.assertRaisesRegex(ValueError, "indexed CUDA device"):
                    mori_fabric.wrap_device_ptr(ptr, 16, bad_dev)

            with self.assertLogs("atom", "ERROR") as logs:
                bad_owner = mori_fabric.ExternalPtrOwner(
                    0x1234, 64, mock.Mock(side_effect=RuntimeError("free failed"))
                )
                del bad_owner
            self.assertIn("Failed to free external buffer at 0x1234", logs.output[0])

            with mock.patch.object(
                fabric,
                "allocate_fabric_buffer",
                mori_fabric.allocate_fabric_buffer,
                create=True,
            ):
                self.assertIs(memory.allocate(16, "cuda:2"), buf)
                self.assertEqual(
                    (
                        int(buf.sum()),
                        calls,
                        alloc_devs,
                        wrap_devs[-1],
                        memory.pool_range,
                    ),
                    (0, [(16, 2)], [2], 2, (ptr, 16)),
                )
                iface, dev_str, _ = seen_iface[-1]
                self.assertEqual(
                    (iface, dev_str),
                    (
                        {
                            "shape": (16,),
                            "typestr": "|u1",
                            "data": (ptr, False),
                            "version": 3,
                            "strides": None,
                        },
                        "cuda:2",
                    ),
                )
                with self.assertRaisesRegex(RuntimeError, "single allocation"):
                    memory.allocate(16, "cuda:2")
                for bad_n in (0, -4):
                    with self.assertRaisesRegex(ValueError, "positive size"):
                        fabric.FabricPoolMemory().allocate(bad_n, "cuda:2")
                for bad_dev in ("cuda", "cpu:0"):
                    with self.assertRaisesRegex(ValueError, "indexed CUDA device"):
                        fabric.FabricPoolMemory().allocate(16, bad_dev)
                # Wrap failure, zero_() failure, and non-aliasing copy all release ptr.
                for patch_target, exc_msg, want_ptr in (
                    (
                        mock.patch.object(
                            torch, "as_tensor", side_effect=RuntimeError("wrap fail")
                        ),
                        "wrap fail",
                        ptr,
                    ),
                    (
                        mock.patch.object(
                            torch,
                            "as_tensor",
                            return_value=SimpleNamespace(
                                data_ptr=lambda: ptr,
                                zero_=mock.Mock(side_effect=RuntimeError("zero fail")),
                            ),
                        ),
                        "zero fail",
                        ptr,
                    ),
                    (
                        mock.patch.object(
                            mori_fabric, "fabric_alloc", lambda n, d: ptr + 64
                        ),
                        "copied instead of aliasing",
                        ptr + 64,
                    ),
                ):
                    fail_mem = fabric.FabricPoolMemory()
                    freed_ptrs.clear()
                    with (
                        patch_target,
                        self.assertRaisesRegex(RuntimeError, exc_msg),
                    ):
                        fail_mem.allocate(16, "cuda:2")
                    self.assertEqual(
                        (freed_ptrs, fail_mem.pool_range), ([want_ptr], None)
                    )
                with (
                    mock.patch.object(mori_fabric, "fabric_alloc", lambda n, d: 0),
                    self.assertRaisesRegex(RuntimeError, "fabric_alloc failed"),
                ):
                    fabric.FabricPoolMemory().allocate(16, "cuda:2")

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
            lambda szs, lo, ro, s: conn.writes.append(
                (s, *(c.tolist() for c in (lo, ro, szs) if c.format == "l"))
            )
            or ok_status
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
    def page_batch(*args, **kwargs):
        return tuple(c.tolist() for c in fabric.build_page_batch(*args, **kwargs))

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
        call = lambda lb, rb, **kw: self.page_batch(
            conn._page_regions, remote, conn._page_offsets, offsets, lb, rb, **kw
        )
        self.assertEqual(
            call([2, 3, 7], [3, 4, 12]),
            ([32, 112, 1008, 1028], [112, 256, 5012, 5048], [32, 16, 8, 4]),
        )
        self.assertEqual(
            call([2, 3, 2], [4, 5, 6]),
            ([32, 32, 1008, 1008], [128, 160, 5016, 5024], [32, 16, 8, 4]),
        )
        self.assertEqual(call([], []), ([], [], []))
        # Slotless producer returns [] without posting a 0-segment write.
        self.assertEqual(
            conn._write_blocks(
                {
                    "transfer_id": 9,
                    "decode_tp_size": 8,
                    "dst_block_ids": [],
                    "src_block_ids": [],
                },
                "engine",
            ),
            [],
        )
        self.assertEqual(conn.writes, [])
        # Slotless consumer admits requests with src_slot=dst_slot=-1.
        slotless_cons, _, _ = self.make_conn(producer=False, with_slot=False)
        slotless_cons._request_write("s-ok", self.recv_meta([1], [2]))
        self.assertEqual(len(slotless_cons.sent), 1)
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

    def test_state_slot_batch_push_scalar_oracle_and_refusals(self):
        conn, remote, offsets = self.make_conn(producer=True, with_slot=True)
        self.assertEqual(
            self.page_batch(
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

        # Vectorized batch matches scalar reference across 2 slots and empty blocks.
        conn._page_regions.append(
            _Region("slot.1.cursor", "slot", 0, 128, 32, False, 128)
        )
        remote.append(_Region("slot.1.cursor", "slot", 0, 256, 32, False, 128))
        conn._page_offsets.append(2400)
        offsets2 = [*offsets, 9400]
        for lb_ids, rb_ids in (([2, 3, 4, 7, 0, 1], [5, 6, 7, 0, 12, 13]), ([], [])):
            got = self.page_batch(
                conn._page_regions,
                remote,
                conn._page_offsets,
                offsets2,
                lb_ids,
                rb_ids,
                local_slot=2,
                remote_slot=1,
            )
            rl, rr, rs = [], [], []
            for lr, pr, lb, rb in zip(
                conn._page_regions, remote, conn._page_offsets, offsets2, strict=True
            ):
                pairs = [(2, 1)] if lr.kind == "slot" else list(zip(lb_ids, rb_ids))
                for l_id, r_id in pairs:
                    lo, ro = lb + lr.offset(l_id), rb + pr.offset(r_id)
                    if rl and lo == rl[-1] + rs[-1] and ro == rr[-1] + rs[-1]:
                        rs[-1] += lr.unit
                    else:
                        rl.append(lo)
                        rr.append(ro)
                        rs.append(lr.unit)
            self.assertEqual(got, (rl, rr, rs))

        # Consumer destination block 11 (>= producer's 8) and slot 5 (>= 4)
        # catch any swap of self._page_regions and remote regions in _write_blocks.
        consumer, _, _ = self.make_conn(producer=False, with_slot=True)
        consumer._request_write(
            "d1", self.recv_meta([11], [2], local_slot_index=5, remote_slot_index=3)
        )
        request = msgpack.loads(consumer.sent[0][0][1])
        self.assertEqual((request["src_slot_index"], request["dst_slot_index"]), (3, 5))
        producer, _, _ = self.make_conn(producer=True, with_slot=True)
        # Extra source block is truncated to len(dst); short source is refused.
        producer._write_blocks({**request, "src_block_ids": [2, 99]}, "engine")
        self.assertEqual(
            producer.writes,
            [("pool", [32, 1008, 2300], [240, 5044, 9500], [16, 4, 100])],
        )
        with self.assertRaisesRegex(ValueError, "only 0 source blocks"):
            producer._write_blocks({**request, "src_block_ids": []}, "engine")

        # Consumer refuses missing local/remote slots and TP mismatches.
        ready_fence = SimpleNamespace(query=lambda: True)
        for meta_kw, msg, expect_notify in (
            ({"local_slot_index": 1, "remote_slot_index": -1}, "without it", True),
            ({"local_slot_index": -1, "remote_slot_index": 3}, "without it", True),
            (
                {"tp_size": 4, "local_slot_index": 1, "remote_slot_index": 3},
                "equal TP",
                False,
            ),
            (
                {"tp_size": 0, "local_slot_index": 1, "remote_slot_index": 3},
                "equal TP",
                False,
            ),
        ):
            c, _, _ = self.make_conn(producer=False, with_slot=True)
            step = SimpleNamespace(
                reqs_to_recv={"r": self.recv_meta([3], [2], **meta_kw)},
                request_id_to_transfer_id={"r": 77},
            )
            with (
                mock.patch.object(
                    fabric_connector, "record_stream_fence", return_value=ready_fence
                ),
                self.assertLogs("atom", "ERROR") as logs,
            ):
                c.start_load_kv(step)
            self.assertIn(msg, logs.output[0])
            self.assertEqual((c.sent, c._failed_before_read), ([], {"r"}))
            if expect_notify:
                self.assertEqual(c.notified, [(77, "10.0.0.1", 7302)])
            out = c.get_finished()
            self.assertEqual(out.failed_recving, {"r"})
            self.assertNotIn("r", c.request_id_to_transfer_id)

        for bad_tp in (4, 0, None):
            with self.assertRaisesRegex(ValueError, "equal TP"):
                producer._write_blocks({**request, "decode_tp_size": bad_tp}, "engine")

    def test_region_digests_sensitivity(self):
        conn, _, _ = self.make_conn(producer=True, with_slot=True)
        p0 = torch.arange(320, dtype=torch.uint8).reshape(10, 32)
        p1 = torch.arange(160, dtype=torch.uint8).reshape(10, 16).view(torch.bfloat16)
        s0 = torch.arange(400, dtype=torch.uint8).reshape(4, 100)
        conn._page_views, conn._slot_views = [p0, p1], [s0]
        blocks, slot_idx = [4, 1, 7, 2], 2
        base = conn._region_digests(blocks, slot_idx)
        self.assertEqual(len(base), 3)
        reordered = conn._region_digests([1, 4, 7, 2], slot_idx)
        self.assertNotEqual(reordered[:2], base[:2])
        self.assertEqual(reordered[2], base[2])
        p0[0, 0] ^= 0xFF
        s0[0, 0] ^= 0xFF
        self.assertEqual(conn._region_digests(blocks, slot_idx), base)
        p0[4, 0] ^= 0xFF
        d_k = conn._region_digests(blocks, slot_idx)
        self.assertNotEqual(d_k[0], base[0])
        self.assertEqual(d_k[1:], base[1:])
        p0[4, 0] ^= 0xFF
        s0[slot_idx, 7] ^= 0xFF
        d_s = conn._region_digests(blocks, slot_idx)
        self.assertEqual(d_s[:2], base[:2])
        self.assertNotEqual(d_s[2], base[2])
        conn._has_fabric_slots = False
        self.assertEqual(conn._region_digests(blocks, -1), base[:2])

    def test_consumer_step_fence_queries_once_per_step_and_drains_from_both_hooks(self):
        writer, _, _ = self.make_conn(producer=False, with_slot=True)
        meta1 = self.recv_meta([3], [2], local_slot_index=1, remote_slot_index=3)
        meta2 = self.recv_meta([4], [5], local_slot_index=2, remote_slot_index=4)

        def make_fence(ready: bool):
            st = {"ready": ready, "queries": 0}
            return (
                SimpleNamespace(
                    query=lambda: (
                        st.__setitem__("queries", st["queries"] + 1) or st["ready"]
                    )
                ),
                st,
            )

        def step(reqs, tids):
            writer.start_load_kv(
                SimpleNamespace(reqs_to_recv=reqs, request_id_to_transfer_id=tids)
            )

        # Case 1: ready fence -> ONE query() for a 2-request step, ignoring
        # already-decoding IDs in metadata.request_id_to_transfer_id.
        f1, s1 = make_fence(True)
        with mock.patch.object(
            fabric_connector, "record_stream_fence", return_value=f1
        ) as rec:
            step(
                {"a": meta1, "b": meta2},
                {"a": 10, "b": 11, "already_decoding": 999},
            )
        rec.assert_called_once_with(1)
        self.assertNotIn("already_decoding", writer.request_id_to_transfer_id)
        self.assertEqual(
            (s1["queries"], len(writer.sent), len(writer._gated_recvs)), (1, 2, 0)
        )

        # Case 2: queued batch drained from start_load_kv (empty step).
        writer.sent.clear()
        f2, s2 = make_fence(False)
        with mock.patch.object(
            fabric_connector, "record_stream_fence", return_value=f2
        ):
            step({"w1": meta1, "w2": meta2}, {"w1": 91, "w2": 92})
            self.assertEqual((len(writer.sent), s2["queries"]), (0, 1))
            step({}, {})
            self.assertEqual((len(writer.sent), s2["queries"]), (0, 2))
            s2["ready"] = True
            step({}, {})
        self.assertEqual((len(writer.sent), s2["queries"]), (2, 3))
        self.assertEqual(
            [msgpack.loads(f[0][1])["transfer_id"] for f in writer.sent], [91, 92]
        )

        # Case 3: queued batch stays FIFO when a ready step arrives behind it,
        # then drains from get_finished and pops transfer IDs.
        writer.sent.clear()
        f3, s3 = make_fence(False)
        f4, s4 = make_fence(True)
        fences = iter([f3, f4])
        with mock.patch.object(
            fabric_connector, "record_stream_fence", side_effect=lambda _d: next(fences)
        ):
            step({"w3": meta1}, {"w3": 93})
            step({"w4": meta2}, {"w4": 94})
        self.assertEqual((writer.sent, s4["queries"]), ([], 0))
        s3["ready"] = True
        writer.get_finished()
        self.assertEqual(
            [msgpack.loads(f[0][1])["transfer_id"] for f in writer.sent], [93, 94]
        )
        with writer._write_reports_lock:
            writer._write_reports.update({"w3": True, "w4": True})
        self.assertEqual(writer.get_finished().finished_recving, {"w3", "w4"})
        for rid in ("w3", "w4"):
            self.assertNotIn(rid, writer.request_id_to_transfer_id)

    def test_v41_backend_publishes_state_slots_for_moriio_fabric_only(self):
        from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
            V41PoolGeometry,
        )

        with atom_without_aiter() as load_mod:
            v41_cache = load_mod("atom.model_ops.attentions.deepseek_v41.cache")
            v41_backend = load_mod("atom.model_ops.attentions.deepseek_v41.backend")
        fab_cfg = {
            "kv_connector": "moriio",
            "moriio_backend": "fabric",
            "kv_role": "kv_consumer",
            "moriio_mode": "write",
        }
        for kv_dtype in ("bf16", "fp4", "fp8"):
            geo = V41PoolGeometry(
                2,
                ((0, 1),),
                32,
                32,
                128,
                32,
                layer_ratios=(1,),
                index_topk=4,
                kv_dtype=kv_dtype,
            )
            cache = v41_cache.PagedAttentionCache(geo, 8, 4, "cpu")
            builder = v41_backend.DeepseekV41MetadataBuilder.__new__(
                v41_backend.DeepseekV41MetadataBuilder
            )
            builder.cache = cache
            builder.model_runner = SimpleNamespace(
                config=SimpleNamespace(
                    kv_transfer_config=fab_cfg, tensor_parallel_size=2
                ),
                state_runtime=SimpleNamespace(checkpoint_spec=None),
            )
            transfer = builder.get_kv_transfer_tensors()
            self.assertEqual(
                (transfer.num_slots, sum(r.unit_bytes for r in transfer.slot_regions)),
                (4, geo.state_bytes),
            )
            for region, (_, state) in zip(transfer.slot_regions, cache.state_regions):
                self.assertFalse(region.reverse_indexed)
                for slot in range(4):
                    self.assertEqual(region.unit_addr(slot), state[slot].data_ptr())

        for cfg in ({"kv_connector": "moriio"}, {"kv_connector": "lmcache_mp"}):
            builder.model_runner.config.kv_transfer_config = cfg
            self.assertEqual(builder.get_kv_transfer_tensors().slot_regions, [])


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
        reg_calls = []
        expected_desc = packed_desc(b"\x05" * 64, 12)
        with mock.patch.dict(os.environ, {"ATOM_MORIIO_TRANSFER_STATS": "1"}):
            conn, wrapper = build_worker(
                self,
                make_config(fab_kv),
                reg_buf=lambda b, sz, d: reg_calls.append((b, sz, d)) or expected_desc,
            )
        self.assertTrue(conn._transfer_stats)
        self.assertEqual(
            wrapper.set_backend_type.call_args_list,
            [mock.call("FABRIC", ("fabric_cfg", 32, 16))],
        )
        self.assertEqual(MoRIIOFabricConnector._write_protocol_name, "FABRIC")
        self.assertIsInstance(conn.kv_pool_memory(None, 0), fabric.FabricPoolMemory)
        self.assertEqual(
            (conn._cuda_device, conn._gated_recvs), (None, collections.deque())
        )
        with self.assertRaisesRegex(RuntimeError, "register_kv_caches must run"):
            conn.start_load_kv(
                SimpleNamespace(
                    reqs_to_recv={"r": FabricBatchAndSlotTest.recv_meta([1], [2])},
                    request_id_to_transfer_id={"r": 1},
                )
            )
        self.assertEqual(conn.request_id_to_transfer_id, {})

        p_view = SimpleNamespace(device=SimpleNamespace(type="cuda", index=2))
        p0 = PageRegion(
            region=KVTransferRegion(0x1040, 128, 16, semantic_role="k"), view=p_view
        )
        s0 = KVTransferRegion(0x1200, 200, 50, semantic_role="state")
        tt = KVTransferTensors(pages=[p0], slot_regions=[s0])
        wrapped_slots = []

        def fake_wrap(ptr, nbytes, dev, *, keepalive=None):
            wrapped_slots.append((ptr, nbytes, dev.index, keepalive))
            return torch.arange(nbytes, dtype=torch.uint8)

        conn._verify_kv = True
        with mock.patch.object(
            fabric_connector, "wrap_device_ptr", side_effect=fake_wrap, create=True
        ):
            conn.register_kv_caches({}, transfer_tensors=tt, num_blocks=8)
        self.assertEqual(
            (conn._cuda_device, reg_calls, conn._page_offsets, conn._has_fabric_slots),
            (2, [(0x1040, 648, 2)], [0, 448], True),
        )
        self.assertEqual(
            (
                [r.kind for r in conn._page_regions],
                conn.started_meta.page_desc,
                conn.started_meta.page_offsets,
                wrapped_slots,
                [tuple(v.shape) for v in conn._slot_views],
            ),
            (
                ["page", "slot"],
                expected_desc,
                [0, 448],
                [(0x1200, 200, 2, p_view)],
                [(4, 50)],
            ),
        )
        # close() order: executor shutdown -> cuda sync -> deregister -> wrapper.
        order = mock.MagicMock()
        conn._handshake_executor = SimpleNamespace(shutdown=order.executor_shutdown)
        wrapper.deregister_local_buffers.side_effect = order.deregister
        wrapper.shutdown.side_effect = order.wrapper_shutdown
        conn._page_sessions["p"] = ("s", [], [])
        conn._retired_sessions.append("old")
        conn._gated_recvs.append(("ev", []))
        with mock.patch.object(torch.cuda, "synchronize", side_effect=order.cuda_sync):
            conn.close()
        self.assertEqual(
            order.mock_calls,
            [
                mock.call.executor_shutdown(wait=True, cancel_futures=True),
                mock.call.cuda_sync(2),
                mock.call.deregister(),
                mock.call.wrapper_shutdown(),
            ],
        )
        self.assertEqual(
            (
                conn._page_sessions,
                conn._retired_sessions,
                conn._slot_views,
                conn._page_views,
                len(conn._gated_recvs),
            ),
            ({}, [], [], [], 0),
        )
        # Real MoRIIOWrapper.deregister_local_buffers logs errors and clears state.
        fake_engine = mock.MagicMock()
        fake_engine.deregister_memory.side_effect = [RuntimeError("boom"), None]
        real_wrap = moriio_engine.MoRIIOWrapper(fake_engine)
        real_wrap.local_memory_descs = ["d0", "d1"]
        real_wrap.local_memory_registered = True
        with self.assertLogs("atom", "ERROR") as dlogs:
            real_wrap.deregister_local_buffers()
        self.assertIn("deregister_memory failed", dlogs.output[0])
        self.assertEqual(
            fake_engine.deregister_memory.call_args_list,
            [mock.call("d0"), mock.call("d1")],
        )
        self.assertEqual(
            (real_wrap.local_memory_descs, real_wrap.local_memory_registered),
            ([], False),
        )
        # Producer start_load_kv is a no-op.
        prod_conn, _ = build_worker(
            self, make_config({**fab_kv, "kv_role": "kv_producer"})
        )
        prod_conn.start_load_kv(
            SimpleNamespace(
                reqs_to_recv={"r": FabricBatchAndSlotTest.recv_meta([1], [2])},
                request_id_to_transfer_id={"r": 1},
            )
        )
        self.assertEqual(prod_conn.request_id_to_transfer_id, {})

        # Verify off skips building slot views.
        conn._verify_kv = False
        conn.register_kv_caches({}, transfer_tensors=tt, num_blocks=8)
        self.assertEqual(conn._slot_views, [])

        # pool_range on _pool_memory is enforced by register_kv_caches.
        conn._pool_memory.pool_range = (0x2000, 0x1000)
        with self.assertRaisesRegex(RuntimeError, "not all inside the fabric KV pool"):
            conn.register_kv_caches({}, tt, 8)
        conn._pool_memory.pool_range = None

        rev_page = PageRegion(
            region=KVTransferRegion(
                0x1040, 128, 16, semantic_role="k", reverse_indexed=True
            ),
            view=p_view,
        )
        rev_slot = KVTransferRegion(
            0x1200, 200, 50, semantic_role="s", reverse_indexed=True
        )
        for bad_kv_caches, bad_tt, pattern in (
            ({}, KVTransferTensors(), "publishes none"),
            ({"l0": SimpleNamespace(per_request_state=True)}, tt, "per-request state"),
            (
                {},
                KVTransferTensors(pages=[p0], swa_block_regions=[s0]),
                "per-request state",
            ),
            ({}, KVTransferTensors(pages=[rev_page]), "forward only"),
            (
                {},
                KVTransferTensors(pages=[p0], slot_regions=[rev_slot]),
                "forward only",
            ),
        ):
            with self.assertRaisesRegex(NotImplementedError, pattern):
                conn.register_kv_caches(bad_kv_caches, bad_tt, 8)
        for bad_handle, reason, expected_substr in (
            (b"\x00" * 64, "vmm export failed", "vmm export failed"),
            (b"", "", "no fabric handle"),
        ):
            wrapper.register_local_buffer.side_effect = (
                lambda b, sz, d, h=bad_handle, r=reason: packed_desc(h, -1, r)
            )
            with self.assertRaisesRegex(RuntimeError, expected_substr):
                conn.register_kv_caches({}, tt, 8)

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
        own_desc, peer_desc = packed_desc(b"\x01" * 64, 10), packed_desc(
            b"\x02" * 64, 10
        )
        conn._page_desc = own_desc
        layout_json = json.dumps([r.layout() for r in remote_regions])
        wrong_layout = json.dumps(
            [
                _Region("page.0.k", "page", 0, 256, 32, False, 128).layout(),
                remote_regions[1].layout(),
                remote_regions[2].layout(),
            ]
        )
        built = []
        build_ok = (
            lambda l_md, r_md: built.append((l_md, r_md)) or f"session-{len(built)}"
        )
        conn.moriio_wrapper.build_session.side_effect = build_ok

        def agent_meta(desc=None, offsets=remote_offsets, layout=layout_json):
            return MoRIIOAgentMetadata(
                engine_id="p",
                agent_metadata=b"a",
                page_desc=desc,
                region_layout=layout,
                page_offsets=list(offsets) if offsets is not None else None,
            )

        bad_cases = (
            (agent_meta(desc=None, offsets=remote_offsets), ValueError, "no PAGE"),
            (agent_meta(desc=peer_desc, offsets=None), ValueError, "no PAGE"),
            (
                agent_meta(desc=peer_desc, layout=wrong_layout),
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
                r"no fabric handle \(no export\)",
            ),
        )
        for bad_meta, exc_type, pattern in bad_cases:
            conn.remote_moriio_metadata = {"p": bad_meta}
            with self.assertRaisesRegex(exc_type, pattern):
                conn._get_or_build_page_session("p")
        self.assertEqual(built, [])

        conn._page_desc = packed_desc(b"\x01" * 64, 0, ppod="ppod-local")
        conn.remote_moriio_metadata = {
            "p": agent_meta(desc=packed_desc(b"\x02" * 64, 7))
        }
        conn.moriio_wrapper.build_session.side_effect = lambda l_md, r_md: None
        with (
            mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
            self.assertRaisesRegex(RuntimeError, "vPOD 7, ours ppod-local/0"),
        ):
            conn._get_or_build_page_session("p")
        conn._page_desc = own_desc

        # _get_or_build_page_session refuses unregistered CUDA device.
        conn.moriio_wrapper.build_session.side_effect = build_ok
        conn.remote_moriio_metadata = {"p": agent_meta(desc=peer_desc)}
        conn._cuda_device = None
        with self.assertRaisesRegex(RuntimeError, "register_kv_caches must run"):
            conn._get_or_build_page_session("p")
        self.assertEqual(built, [])

        conn._cuda_device = 1
        conn._remote_agents = {"p": {"agent"}}
        with mock.patch.object(
            torch.cuda, "device", return_value=mock.MagicMock()
        ) as cuda_dev:
            self.assertEqual(
                conn._get_or_build_page_session("p"),
                conn._get_or_build_page_session("p"),
            )
        cuda_dev.assert_called_once_with(1)
        self.assertEqual(len(built), 1)
        self.assertEqual(
            (built[0][0].fabric_handle, built[0][1].fabric_handle),
            (b"\x01" * 64, b"\x02" * 64),
        )
        conn._forget_peer("p")
        self.assertEqual(
            (conn._retired_sessions, conn._page_sessions), (["session-1"], {})
        )

        # Successful _execute_handshake forwards all 5 args, populates session,
        # and returns agents.
        seen_hs = []

        def ok_super_handshake(_self, host, port, tp, eid, dp=0):
            seen_hs.append((host, port, tp, eid, dp))
            conn.remote_moriio_metadata[eid] = agent_meta(desc=peer_desc)
            return {"ok-agent"}

        with (
            mock.patch.object(
                MoRIIOConnector, "_execute_handshake", ok_super_handshake
            ),
            mock.patch.object(torch.cuda, "device", return_value=mock.MagicMock()),
        ):
            self.assertEqual(
                conn._execute_handshake("10.0.0.8", 7400, 8, "10.0.0.8:7400_dp2", 2),
                {"ok-agent"},
            )
        self.assertEqual(seen_hs, [("10.0.0.8", 7400, 8, "10.0.0.8:7400_dp2", 2)])
        self.assertIn("10.0.0.8:7400_dp2", conn._page_sessions)

        # Async incompatible peer (RuntimeError): pending Future -> background
        # caches incompatibility -> worker reaps Future & refuses thereafter.
        req = {
            "transfer_id": 1,
            "decode_host": "10.0.0.9",
            "decode_handshake_port": 7400,
            "decode_dp_rank": 0,
            "decode_tp_size": 8,
        }
        bad_engine = "10.0.0.9:7400_dp0"

        def bad_super_handshake(_self, _h, _p, _tp, expected_eid, _dp=0):
            conn.remote_moriio_metadata[expected_eid] = agent_meta(
                desc=packed_desc(b"\x00" * 64, -1, "no export")
            )
            conn.layer_name_to_remote_kv_cache_metadata[expected_eid] = {}
            return {"bad-peer"}

        submitted, pending_calls = [], []

        def defer_submit(fn, *args):
            submitted.append(args)
            fut = Future()
            pending_calls.append((fut, fn, args))
            return fut

        conn._handshake_executor = SimpleNamespace(submit=defer_submit)
        with (
            mock.patch.object(
                MoRIIOConnector, "_execute_handshake", bad_super_handshake
            ),
            self.assertLogs("atom", "ERROR") as hlogs,
        ):
            self.assertIsNone(conn._write_target_ready(req))
            self.assertIn(bad_engine, conn._write_handshakes)
            fut, fn, args = pending_calls.pop()
            try:
                fut.set_result(fn(*args))
            except (ValueError, RuntimeError, TimeoutError) as exc:
                fut.set_exception(exc)
            # Reap completed Future even while _incompatible_peers is populated.
            self.assertFalse(conn._write_target_ready(req))
            self.assertIn("no fabric handle", hlogs.output[-1])
            self.assertIn(bad_engine, conn._incompatible_peers)
            self.assertNotIn(bad_engine, conn.remote_moriio_metadata)
            self.assertNotIn(bad_engine, conn.layer_name_to_remote_kv_cache_metadata)
            self.assertNotIn(bad_engine, conn._write_handshakes)
            # Second request refuses immediately with ZERO extra handshakes.
            self.assertFalse(conn._write_target_ready({**req, "transfer_id": 2}))
            self.assertIn("refusing without re-handshaking", hlogs.output[-1])
        self.assertEqual(len(submitted), 1)
        # Expired entries are pruned even when a different peer arrives.
        conn._incompatible_peers["10.0.0.99:7400_dp0"] = ("old", time.monotonic() - 1.0)
        conn._incompatible_peers[bad_engine] = ("stale", time.monotonic() - 1.0)
        self.assertIsNone(conn._write_target_ready({**req, "transfer_id": 3}))
        self.assertEqual(conn._incompatible_peers, {})
        self.assertEqual(len(submitted), 2)
        conn._write_handshakes.pop(bad_engine, None)

        # Non-(ValueError, RuntimeError) from _get_or_build_page_session cleans
        # peer metadata without caching in _incompatible_peers.
        te_eid = "10.0.0.11:7400_dp0"

        def te_super_handshake(_self, _h, _p, _tp, expected_eid, _dp=0):
            conn.remote_moriio_metadata[expected_eid] = agent_meta(desc=peer_desc)
            conn.layer_name_to_remote_kv_cache_metadata[expected_eid] = {}
            return {"peer"}

        with (
            mock.patch.object(
                MoRIIOConnector, "_execute_handshake", te_super_handshake
            ),
            mock.patch.object(
                conn, "_get_or_build_page_session", side_effect=TimeoutError("late")
            ),
            self.assertRaises(TimeoutError),
        ):
            conn._execute_handshake("10.0.0.11", 7400, 8, te_eid, 0)
        self.assertNotIn(te_eid, conn._incompatible_peers)
        self.assertNotIn(te_eid, conn.remote_moriio_metadata)
        self.assertNotIn(te_eid, conn.layer_name_to_remote_kv_cache_metadata)

        # Transient handshake failure is NOT cached as incompatible and retries.
        transient_req = {**req, "decode_host": "10.0.0.10"}

        def sync_submit(fn, *args):
            submitted.append(args)
            fut = Future()
            try:
                fut.set_result(fn(*args))
            except (ValueError, RuntimeError, TimeoutError) as exc:
                fut.set_exception(exc)
            return fut

        conn._handshake_executor = SimpleNamespace(submit=sync_submit)
        submitted.clear()
        with (
            mock.patch.object(
                MoRIIOConnector,
                "_execute_handshake",
                side_effect=TimeoutError("not up yet"),
            ),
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
        for tok in (
            "transfer_id=55",
            "protocol=fabric-write",
            "ok=True",
            "blocks=2",
            "bytes=140",
            "segments=3",
            "tp_rank=1",
        ):
            self.assertIn(tok, stat_logs.output[0])
        # Raising during write_remote_data_status must not attach _page_stats;
        # _finish_write(ok=False) omits page_digests.
        fail_req = dict(write_req)
        fail_req.pop("_page_stats", None)
        producer.moriio_wrapper.write_remote_data_status.side_effect = RuntimeError(
            "submit fail"
        )
        with self.assertRaisesRegex(RuntimeError, "submit fail"):
            producer._write_blocks(fail_req, "engine")
        self.assertNotIn("_page_stats", fail_req)
        # Retired sessions stay alive while another write is in flight, then drain.
        req2 = {**fail_req, "transfer_id": 56}
        producer._sending_writes[55] = ([], fail_req)
        producer._sending_writes[56] = ([], req2)
        producer._retired_sessions.append("retired-s")
        producer._finish_write(fail_req, ok=False)
        self.assertEqual(producer._retired_sessions, ["retired-s"])
        self.assertNotIn("page_digests", msgpack.loads(producer.sent[-1][0][1]))
        producer._finish_write(req2, ok=False)
        self.assertEqual(producer._retired_sessions, [])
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

        # Corrupted PAGE, corrupted SLOT, digest count mismatch, and missing
        # digests all report ERROR.
        good_digests = msgpack.loads(done_payload)["page_digests"]
        for req_id, tid, corrupt, digests, expected in (
            ("req-bad-page", 56, (dst_k, (1, 0)), good_digests, "page.0.k"),
            ("req-bad-slot", 57, (dst_slot, (0, 5)), good_digests, "slot.0.state"),
            (
                "req-bad-len",
                58,
                None,
                good_digests[:-1],
                "sent 2 fabric region digests, expected 3",
            ),
            ("req-no-digests", 60, None, None, "sent no fabric digests"),
        ):
            start_recv(req_id, tid)
            if corrupt is not None:
                corrupt[0][corrupt[1]] ^= 0xFF
            with consumer._write_reports_lock:
                consumer._write_reports[req_id] = True
                if digests is not None:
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

        with self.assertLogs("atom", "ERROR") as mlogs:
            consumer._verify_completed_recv("req-unrecorded")
        self.assertIn("missing recorded fabric destination", mlogs.output[0])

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


class FabricProducerWriteThreadTest(unittest.TestCase):
    """The producer serves WRITE_REQs on its write thread, not in `get_finished`."""

    def make_producer(self):
        kv_cfg = {
            "kv_connector": "moriio",
            "moriio_backend": "fabric",
            "kv_role": "kv_producer",
            "handshake_port": 7400,
        }
        conn, wrapper = build_worker(self, make_config(kv_cfg))
        view = SimpleNamespace(device=SimpleNamespace(type="cuda", index=3))
        page = PageRegion(
            region=KVTransferRegion(0x1040, 128, 16, semantic_role="k"), view=view
        )
        slot = KVTransferRegion(0x1200, 200, 50, semantic_role="state")
        tt = KVTransferTensors(pages=[page], slot_regions=[slot])
        self.bound, self.sent, self.wrote = [], [], []
        self.settled = threading.Event()
        status = SimpleNamespace(Succeeded=self.settled.is_set, Failed=lambda: False)
        wrapper.write_remote_data_status.side_effect = lambda *args: (
            self.wrote.append(threading.current_thread().name) or status
        )
        wrapper.send_message.side_effect = lambda frames, host, port: (
            self.sent.append((threading.current_thread().name, frames))
        )
        set_device = mock.patch.object(
            torch.cuda, "set_device", side_effect=self.bound.append
        )
        set_device.start()
        self.addCleanup(set_device.stop)
        with mock.patch.object(fabric_connector, "wrap_device_ptr", create=True):
            conn.register_kv_caches({}, transfer_tensors=tt, num_blocks=8)
        self.addCleanup(conn._write_thread_stop.set)
        conn._get_or_build_page_session = lambda eid: (
            "pool",
            list(conn._page_regions),
            list(conn._page_offsets),
        )
        return conn

    @staticmethod
    def write_req(transfer_id: int) -> dict:
        return {
            "transfer_id": transfer_id,
            "decode_req_id": f"d{transfer_id}",
            "decode_host": "10.0.0.1",
            "decode_handshake_port": 7300,
            "decode_tp_size": 8,
            "dst_block_ids": [3],
            "src_block_ids": [2],
            "src_slot_index": 1,
            "dst_slot_index": 2,
            "deadline": time.time() + 60,
        }

    def wait_for(self, cond) -> None:
        start = time.monotonic()
        while not cond():
            self.assertLess(time.monotonic() - start, 2.0)
            time.sleep(0.001)

    def test_push_runs_on_the_write_thread_and_get_finished_only_reports(self):
        # Idle waits last 5 s, so a push that starts and settles within 2 s
        # was woken by the WRITE_REQ, then polled (handshake, then the posted
        # push) at the busy interval.
        with mock.patch.object(fabric_connector, "_WRITE_POLL_IDLE_S", 5.0):
            conn = self.make_producer()
            served_on = []
            serve = conn._service_write_requests

            def spy():
                served_on.append(threading.current_thread().name)
                serve()

            conn._service_write_requests = spy
            entered, shaken = threading.Event(), threading.Event()
            conn._execute_handshake = lambda *args: (
                entered.set() or shaken.wait() and set()
            )
            with self.assertLogs("atom", "ERROR") as logs:
                conn._write_requests.put({"transfer_id": 4})
                self.wait_for(lambda: logs.output)
            self.assertIn("malformed WRITE_REQ", logs.output[0])
            conn._write_requests.put(self.write_req(5))
            self.wait_for(entered.is_set)
            time.sleep(0.1)  # the pass ends while the handshake still runs
            shaken.set()
            self.wait_for(lambda: self.wrote)
            self.settled.set()
            self.wait_for(lambda: self.sent)
        self.assertEqual(self.bound, [3])
        self.assertTrue(conn._write_thread.daemon)
        self.assertEqual(self.wrote, ["moriio-write-worker"])
        name, frames = self.sent[0]
        self.assertEqual(
            (name, frames[0]), ("moriio-write-worker", MoRIIOConstants.WRITE_DONE)
        )
        self.assertEqual(conn.get_finished().finished_sending, {5})
        self.assertEqual(conn.get_finished().finished_sending, set())
        self.assertEqual(set(served_on), {"moriio-write-worker"})

    def test_get_finished_raises_once_the_write_thread_failed(self):
        conn = self.make_producer()
        with (
            mock.patch.object(
                conn, "_forget_finished_writes", side_effect=KeyError("boom")
            ),
            self.assertLogs("atom", "ERROR"),
        ):
            conn._write_thread.join(timeout=5)
        self.assertFalse(conn._write_thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, "write thread stopped") as ctx:
            conn.get_finished()
        self.assertIsInstance(ctx.exception.__cause__, KeyError)

    def test_close_stops_the_thread_before_tearing_down_and_consumer_has_none(self):
        conn = self.make_producer()
        thread = conn._write_thread
        alive_at = []
        conn.moriio_wrapper.deregister_local_buffers.side_effect = lambda: (
            alive_at.append(thread.is_alive())
        )
        with mock.patch.object(torch.cuda, "synchronize"):
            closer = threading.Thread(target=conn.close, daemon=True)
            closer.start()
            closer.join(timeout=5)
        self.assertFalse(closer.is_alive())
        self.assertEqual(alive_at, [False])

        kv_cfg = {
            "kv_connector": "moriio",
            "moriio_backend": "fabric",
            "kv_role": "kv_consumer",
            "moriio_mode": "write",
        }
        consumer, _ = build_worker(self, make_config(kv_cfg))
        view = SimpleNamespace(device=SimpleNamespace(type="cuda", index=0))
        page = PageRegion(
            region=KVTransferRegion(0x1040, 128, 16, semantic_role="k"), view=view
        )
        consumer.register_kv_caches(
            {}, transfer_tensors=KVTransferTensors(pages=[page]), num_blocks=8
        )
        self.assertIsNone(consumer._write_thread)


if __name__ == "__main__":
    unittest.main()
