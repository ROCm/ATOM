# SPDX-License-Identifier: MIT
# Copyright (C) 2026-2027, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regressions for PP MoRIIO completion and mixed-TP state writes.

Lift the real methods to avoid importing aiter/ROCm while testing protocol
state transitions and byte-exact transfer plans with ordinary CPU tensors.
Run directly with ``python tests/test_moriio_pp_protocol.py``.
"""

from __future__ import annotations

import ast
import json
import logging
import threading
import time
import unittest
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"
COMMON = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_common.py"
# Exercise payload semantics without requiring the optional serving codec.
PACKER = SimpleNamespace(
    dumps=lambda value: json.dumps(value).encode(), loads=json.loads
)


def load_connector():
    names = {
        "_record_write_report",
        "_merge_stage_digests",
        "_record_release",
        "_finish_write",
        "_consumer_tp_rank",
        "_push_key",
        "_consumers_per_push",
        "_notify_producer",
        "_peer_tp_rank",
        "_state_digest",
        "_state_writes",
        "_get_or_build_state_sessions",
        "_get_or_build_page_session",
        "_remote_regions",
    }
    tree = ast.parse(CONNECTOR.read_text())
    connector = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MoRIIOConnector"
    )
    methods = [
        n for n in connector.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    if {n.name for n in methods} != names:
        raise AssertionError("Missing production methods in CPU regression loader")
    constants = {"_DIGEST_CHUNK", "_DIGEST_WEIGHTS", "_RELEASED_TRANSFERS_KEPT"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            keep = any(
                isinstance(t, ast.Name) and t.id in constants for t in node.targets
            )
        elif isinstance(node, ast.AnnAssign):
            keep = isinstance(node.target, ast.Name) and node.target.id in constants
        else:
            keep = isinstance(node, ast.FunctionDef) and node.name == "_weighted_sum"
        if keep:
            nodes.append(node)
    port = next(
        n
        for n in ast.parse(COMMON.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "get_port_offset"
    )
    region = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Region"
    )
    nodes += [
        port,
        region,
        ast.ClassDef(
            name="Connector", bases=[], keywords=[], body=methods, decorator_list=[]
        ),
    ]
    scope = {
        "time": time,
        "msgpack": PACKER,
        "torch": torch,
        "json": json,
        "dataclass": dataclass,
        "__name__": __name__,
        "logger": logging.getLogger("moriio-pp-regression"),
        "MoRIIOConstants": SimpleNamespace(
            WRITE_DONE=b"write_done", RELEASE=b"release"
        ),
        "desc_fabric_info": lambda desc: (True, 0),
    }
    code = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(code, str(CONNECTOR), "exec"), scope)  # noqa: S102
    return scope["Connector"]


Connector = load_connector()


def producer(stage=0):
    c = Connector()
    c.tp_rank, c.tp_size, c.pp_rank, c.pp_size = 0, 1, stage, 8
    c._done_sending_lock = threading.Lock()
    c.done_sending, c._released_transfers = set(), OrderedDict()
    c._release_ranks, c._pushes_done, c._staged_sources = {}, {}, {41: object()}
    c._sending_writes, c._write_ids, c._finished_writes = {}, {}, deque()
    c._transfer_stats = False
    c.moriio_wrapper = SimpleNamespace(send_message=Mock())
    return c


def write_request(rank=0):
    return {
        "transfer_id": 41,
        "decode_req_id": "request-41",
        "decode_host": "decode",
        "decode_handshake_port": 10000,
        "decode_dp_rank": 0,
        "decode_tp_rank": rank,
        "decode_tp_size": 8,
        "src_slot_index": 2,
        "dst_slot_index": 3,
    }


def receiver(expected=8):
    c = Connector()
    c._write_reports_lock = threading.Lock()
    c._write_reports_expected, c._write_report_counts = {"r": expected}, {}
    c._write_reports, c._stage_digests = {}, {}
    c._write_state_digests, c._write_page_digests = {}, {}
    c._verify_kv = True
    return c


class CompletionTest(unittest.TestCase):
    def test_duplicate_stage_cannot_finish_receive(self):
        c = receiver()
        c._record_write_report("r", False, {"layer0.k": 9}, stage=0)
        c._record_write_report("r", True, {"layer0.k": 99}, stage=0)
        for stage in range(1, 7):
            c._record_write_report("r", True, stage=stage)
        self.assertNotIn("r", c._write_reports)
        c._record_write_report("r", True, stage=7)
        self.assertIs(c._write_reports["r"], False)
        self.assertEqual(c._write_state_digests["r"]["layer0.k"], 9)

    def test_shared_cursor_reports_must_agree(self):
        for second in (11, 22):
            with self.subTest(second=second):
                c = receiver(2)
                c._record_write_report("r", True, {"replayssm.write_pos": 11}, stage=0)
                c._record_write_report(
                    "r", True, {"replayssm.write_pos": second}, stage=1
                )
                self.assertIs(c._write_reports["r"], second == 11)
                self.assertEqual(c._write_state_digests["r"]["replayssm.write_pos"], 11)

    def test_overlapping_page_reports_must_agree(self):
        for second in (17, 29):
            with self.subTest(second=second):
                c = receiver(2)
                c._record_write_report(
                    "r", True, page_digest=[17, 17, [17], [3]], stage=0
                )
                c._record_write_report(
                    "r", True, page_digest=[second, second, [second], [3]], stage=1
                )
                self.assertIs(c._write_reports["r"], second == 17)
                self.assertEqual(c._write_page_digests["r"]["regions"][3], 17)

    def test_terminal_report_and_digests_survive_duplicates(self):
        for initial_ok, duplicate_ok in [(False, True), (True, False), (True, True)]:
            with self.subTest(initial=initial_ok, duplicate=duplicate_ok):
                c = receiver(2)
                c._record_write_report("r", initial_ok, {"layer0.k": 17}, stage=0)
                c._record_write_report("r", True, {"layer1.k": 23}, stage=1)
                c._record_write_report("r", duplicate_ok, {"layer1.k": 999}, stage=1)
                self.assertIs(c._write_reports["r"], initial_ok)
                self.assertEqual(
                    c._write_state_digests["r"], {"layer0.k": 17, "layer1.k": 23}
                )

    def test_release_waits_for_every_rank_and_only_head_frees_scheduler(self):
        for stage in [0, 3, 7]:
            with self.subTest(stage=stage):
                c = producer(stage)
                for rank in range(7):
                    c._finish_write(write_request(rank), True)
                self.assertEqual(c._pushes_done[41], 7)
                for rank in range(7):
                    c._record_release(41, 8, rank)
                    c._record_release(41, 8, rank)
                self.assertFalse(c.done_sending)
                self.assertIn(41, c._staged_sources)
                c._record_release(41, 8, 7)
                self.assertNotIn(41, c._staged_sources)
                self.assertNotIn(41, c._pushes_done)
                self.assertEqual(c.done_sending, {41} if stage == 0 else set())
                c.done_sending.clear()
                c._record_release(41, 8, 7)
                self.assertFalse(c.done_sending)

    def test_late_failed_push_cannot_resurrect_released_source(self):
        c = producer(5)
        for rank in range(8):
            c._record_release(41, 8, rank)
        c._finish_write(write_request(7), False)
        self.assertNotIn(41, c._staged_sources)
        self.assertNotIn(41, c._pushes_done)
        self.assertFalse(c.done_sending)
        self.assertEqual(c.moriio_wrapper.send_message.call_count, 1)

    def test_normal_last_local_push_cleans_without_scheduler_release(self):
        c = producer(2)
        for rank in range(7):
            c._finish_write(write_request(rank), True)
        self.assertIn(41, c._staged_sources)
        c._finish_write(write_request(7), True)
        self.assertNotIn(41, c._staged_sources)
        self.assertNotIn(41, c._pushes_done)
        self.assertFalse(c.done_sending)

    def test_release_fanout_continues_after_a_stage_send_fails(self):
        c = Connector()
        c.tp_rank, c.tp_size = 6, 8
        c.request_id_to_transfer_id = {"r": 41}
        c._producer_stage_address = lambda meta, stage, *args: (
            f"stage-{stage}",
            10000 + stage,
        )
        sent = []

        def send(parts, host, port):
            sent.append((host, port, PACKER.loads(parts[1])))
            if host == "stage-3":
                raise OSError("synthetic send failure")

        c.moriio_wrapper = SimpleNamespace(send_message=send)
        meta = SimpleNamespace(tp_size=1, transfer_id=41, remote_pp_size=8)
        with self.assertLogs("moriio-pp-regression", level="WARNING"):
            c._notify_producer("r", meta)
        self.assertEqual(
            [host for host, _, _ in sent], [f"stage-{i}" for i in range(8)]
        )
        self.assertTrue(
            all(
                body == {"transfer_id": 41, "consumers": 8, "decode_tp_rank": 6}
                for _, _, body in sent
            )
        )


def tensor_bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).tolist()


def byte_digest(values):
    return sum(value * (index % 65521 + 1) for index, value in enumerate(values))


class StateSliceTest(unittest.TestCase):
    def setUp(self):
        self.c = Connector()
        c = self.c
        c.tp_rank, c.tp_size, c.pp_size = 0, 1, 8
        c._num_state_slots, c._verify_kv = 4, True
        # Each q/k/v row has 8 heads with 2 values per head.
        conv = torch.arange(4 * 3 * 3 * 8 * 2, dtype=torch.int16).reshape(4, 3, 3, 8, 2)
        ssm = (torch.arange(4 * 8 * 2 * 2, dtype=torch.int32) + 3001).reshape(
            4, 8, 2, 2
        )
        replay = (torch.arange(4 * 8 * 5 * 2, dtype=torch.int16) + 7001).reshape(
            4, 8, 5, 2
        )
        cursor = torch.tensor([2, 3, 4, 5], dtype=torch.int32)
        self.tensors = {
            "layer.k": conv.reshape(4, 3, 48),
            "layer.v": ssm,
            "layer.replay_k": replay,
            "replayssm.write_pos": cursor,
        }
        self.original_conv = conv
        c._state_tensors = {
            name: (name.encode(), tensor[0].numel() * tensor.element_size(), tensor)
            for name, tensor in self.tensors.items()
        }
        c._state_tp_split = {
            "layer.k": (32,) * 9,
            "layer.v": (128,),
            "layer.replay_k": (160,),
            "replayssm.write_pos": (),
        }
        c._built_state_sessions = {}
        c.remote_moriio_metadata = {
            "peer": SimpleNamespace(
                num_state_slots=4,
                state_slot_bytes={
                    name: size if name == "replayssm.write_pos" else size // 8
                    for name, (_, size, _) in c._state_tensors.items()
                },
                state_descs={
                    name: ("remote-" + name).encode() for name in self.tensors
                },
            )
        }
        c.moriio_wrapper = SimpleNamespace(
            get_unpack_memory_metadata=lambda desc: desc,
            build_session=lambda src, dst: src.decode(),
        )

    def expected(self, part):
        return {
            "layer.k": tensor_bytes(self.original_conv[2, :, :, part, :]),
            "layer.v": tensor_bytes(self.tensors["layer.v"][2, part]),
            "layer.replay_k": tensor_bytes(self.tensors["layer.replay_k"][2, part]),
            "replayssm.write_pos": tensor_bytes(self.tensors["replayssm.write_pos"][2]),
        }

    def test_eight_state_writes_and_source_digests_match_independent_head_slices(self):
        c = self.c
        for part in range(8):
            with self.subTest(part=part):
                expected = self.expected(part)
                request = write_request(part)
                plans = c._state_writes(request, "peer")
                self.assertEqual(
                    request["state_digest"],
                    {name: byte_digest(values) for name, values in expected.items()},
                )
                self.assertEqual(len(plans), len(expected))
                for name, sizes, sources, destinations in plans:
                    raw = tensor_bytes(self.tensors[name])
                    share = len(expected[name])
                    landed = [-1] * (4 * share)
                    for size, src, dst in zip(
                        sizes, sources, destinations, strict=True
                    ):
                        self.assertEqual(landed[dst : dst + size], [-1] * size)
                        landed[dst : dst + size] = raw[src : src + size]
                    self.assertEqual(landed[3 * share : 4 * share], expected[name])
                    self.assertEqual(landed[: 3 * share], [-1] * (3 * share))

    def test_equal_tp_digest_preserves_all_bytes(self):
        actual = self.c._state_digest(2)
        self.assertEqual(
            actual,
            {
                name: byte_digest(tensor_bytes(tensor[2]))
                for name, tensor in self.tensors.items()
            },
        )

    def test_missing_or_nondivisible_split_fails_before_writes(self):
        for split in [None, (31, 257)]:
            with self.subTest(split=split):
                self.c._state_tp_split["layer.k"] = split
                with self.assertRaises(ValueError):
                    self.c._state_writes(write_request(), "peer")


class PageMappingTest(unittest.TestCase):
    def test_stage_regions_follow_consumer_indices_and_semantic_roles(self):
        c = Connector()
        region = c._remote_regions.__globals__["_Region"]
        c._page_desc = b"producer"
        # _register_pages uses each producer row's consumer index in its name.
        c._page_regions = [
            region(f"page.{i}.mla", "page", 0, 64, 16, False, 1024) for i in [4, 1]
        ]
        c._page_consumer_indices = [4, 1]
        c._built_sessions = {}
        layout = [[f"page.{i}.mla", "page", 16, 128, False, 1024] for i in range(6)]
        remote = SimpleNamespace(
            page_desc=b"consumer",
            page_offsets=[100 * i for i in range(6)],
            region_layout=json.dumps(layout),
        )
        c.remote_moriio_metadata = {"peer": remote}
        c.moriio_wrapper = SimpleNamespace(
            get_unpack_memory_metadata=lambda desc: desc,
            build_session=lambda *args: "session",
        )
        session, regions, offsets = c._get_or_build_page_session("peer")
        self.assertEqual(session, "session")
        self.assertEqual([r.name for r in regions], ["page.4.mla", "page.1.mla"])
        self.assertEqual(offsets, [400, 100])
        c._built_sessions.clear()
        layout[1][0] = "page.1.indexer"
        remote.region_layout = json.dumps(layout)
        with self.assertRaises(ValueError):
            c._get_or_build_page_session("peer")
        layout[1][0] = "page.1.mla"
        remote.region_layout = json.dumps(layout)
        for indices in [[4, 6], [4, 4]]:
            with self.subTest(indices=indices):
                c._page_consumer_indices = indices
                with self.assertRaises(ValueError):
                    c._get_or_build_page_session("peer")


class PageDigestBoundTest(unittest.TestCase):
    @staticmethod
    def digest():
        import math

        path = ROOT / "atom/kv_transfer/disaggregation/moriio/fabric.py"
        node = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "page_region_digests"
        )
        scope = {"torch": torch, "math": math, "_PAGE_DIGEST_CHUNK": 512}
        exec(compile(ast.Module([node], []), str(path), "exec"), scope)  # noqa: S102
        return scope["page_region_digests"]

    def test_chunked_page_digest_matches_independent_weighted_byte_oracle(self):
        from unittest.mock import patch

        generator = torch.Generator().manual_seed(42)
        views = [
            torch.randint(0, 256, (23, 1, 97), dtype=torch.uint8, generator=generator)
            for _ in range(2)
        ]
        blocks = [(i * 7) % 23 for i in range(83)]
        regions = [3, 12]
        expected = [
            sum(
                value * ((position + 7919 * region) % 65521 + 1)
                for position, value in enumerate(view[blocks].reshape(-1).tolist())
            )
            for region, view in zip(regions, views, strict=True)
        ]
        selected = []
        original = torch.Tensor.index_select

        def record_selection(view, dim, index):
            selected.append(index.numel())
            return original(view, dim, index)

        with patch.object(torch.Tensor, "index_select", record_selection):
            actual = self.digest()(views, blocks, regions)
        self.assertEqual(actual, expected)
        self.assertLessEqual(max(selected), 512 // 97)
        self.assertEqual(len(selected), 2 * ((len(blocks) + 4) // 5))

    def test_empty_page_selection_and_bad_region_mapping(self):
        digest = self.digest()
        views = [torch.zeros((2, 1, 7), dtype=torch.uint8)]
        self.assertEqual(digest([], []), [])
        self.assertEqual(digest(views, []), [0])
        with self.assertRaises(ValueError):
            digest(views, [0], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
