# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests for MoRIIO over the fabric (`moriio_backend` `fabric`).

`atom.kv_transfer.disaggregation.moriio.fabric` imports only torch and msgpack,
but its package imports the connector; the connector wiring is asserted
against the source.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import msgpack
import pytest
import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    # `importorskip`, as in `test_pd_source_claim.py`: the package reaches
    # triton through `disaggregation.utils`, which a CPU-only runner lacks.
    _SKIP = "P/D backend deps (triton) are absent on a CPU-only runner"
    fabric = pytest.importorskip(
        "atom.kv_transfer.disaggregation.moriio.fabric", reason=_SKIP
    )
    MoRIIOAgentMetadata = pytest.importorskip(
        "atom.kv_transfer.disaggregation.moriio.moriio_common", reason=_SKIP
    ).MoRIIOAgentMetadata

from atom.model_engine.kv_block_pool import KVPoolMemory

ROOT = Path(__file__).resolve().parents[1]
CONNECTOR = ROOT / "atom/kv_transfer/disaggregation/moriio/moriio_connector.py"


def connector_method(name: str, namespace: dict):
    """`MoRIIOConnector.<name>` from the source, which only imports on a GPU host."""
    tree = ast.parse(CONNECTOR.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MoRIIOConnector"
    )
    node = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    scope = dict(namespace)
    exec(compile(ast.Module([node], []), str(CONNECTOR), "exec"), scope)  # noqa: S102
    return scope[name]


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


class PageDigestTest(unittest.TestCase):
    def views(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        return [
            torch.randint(0, 256, (8, 1, unit), dtype=torch.uint8, generator=g)
            for unit in (16, 4, 16)
        ]

    def test_same_bytes_in_other_blocks_digest_equal(self):
        src, dst = self.views(0), self.views(1)
        for s, d in zip(src, dst):
            d[[5, 6]] = s[[1, 2]]
        self.assertEqual(
            fabric.page_digest(src, [1, 2]), fabric.page_digest(dst, [5, 6])
        )

    def test_one_stale_region_changes_the_digest(self):
        src, dst = self.views(0), self.views(1)
        for s, d in zip(src[:2], dst[:2]):
            d[[5, 6]] = s[[1, 2]]
        self.assertNotEqual(
            fabric.page_digest(src, [1, 2]), fabric.page_digest(dst, [5, 6])
        )
        src_terms = fabric.page_region_digests(src, [1, 2])
        dst_terms = fabric.page_region_digests(dst, [5, 6])
        self.assertEqual(sum(src_terms), fabric.page_digest(src, [1, 2]))
        self.assertEqual(
            [s == d for s, d in zip(src_terms, dst_terms)], [True, True, False]
        )

    def test_a_stage_weights_its_regions_as_the_consumer_does(self):
        """A PP stage holds only its own layers' regions: given their index on
        the consumer, its terms equal the consumer's terms for those regions."""
        consumer = self.views(0)
        stage = [consumer[1].clone(), consumer[2].clone()]
        self.assertEqual(
            fabric.page_region_digests(stage, [1, 2], region_ids=[1, 2]),
            fabric.page_region_digests(consumer, [1, 2])[1:],
        )
        # By position they are weighted as the consumer's regions 0 and 1.
        self.assertNotEqual(
            fabric.page_region_digests(stage, [1, 2]),
            fabric.page_region_digests(consumer, [1, 2])[1:],
        )

    def test_swapped_regions_change_the_digest(self):
        a = torch.arange(32, dtype=torch.uint8).view(2, 1, 16)
        b = (torch.arange(32, dtype=torch.uint8) + 1).view(2, 1, 16)
        self.assertNotEqual(
            fabric.page_digest([a, b], [0]), fabric.page_digest([b, a], [0])
        )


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
    import msgspec

    return msgspec.msgpack.Decoder(MoRIIOAgentMetadata).decode(
        msgspec.msgpack.Encoder().encode(meta)
    )


class FabricPoolMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        namespace = {"Any": Any, "FabricPoolMemory": fabric.FabricPoolMemory}
        cls.kv_pool_memory = staticmethod(connector_method("kv_pool_memory", namespace))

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
        memory = self.kv_pool_memory(SimpleNamespace(use_fabric=True), None, 0)
        self.assertIsInstance(memory, fabric.FabricPoolMemory)
        self.assertIsNone(
            self.kv_pool_memory(SimpleNamespace(use_fabric=False), None, 0)
        )

    def multi_pool_memory(self, *others):
        """`multi.kv_pool_memory` over moriio fabric and `others` (pool memories)."""
        from atom.kv_transfer.disaggregation.multi.multi_connector import (
            MultiConnector,
        )

        moriio = SimpleNamespace(
            kv_pool_memory=lambda config, rank: self.kv_pool_memory(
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
        from atom.model_engine.kv_block_pool import KVPoolMemory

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
        self.assertIn('simplefilter("error", RuntimeWarning)', body)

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


class StatePoolTest(unittest.TestCase):
    """Per-request state comes from a fabric MemPool made once per process."""

    def tearDown(self):
        fabric._state_pool = None

    def test_one_pool_serves_every_allocation(self):
        import sys
        import types
        from unittest import mock

        made = []
        mori_io = types.ModuleType("mori.io")
        mori_io.make_fabric_mem_pool = lambda: made.append(object()) or made[-1]
        mori = types.ModuleType("mori")
        mori.io = mori_io
        with (
            mock.patch.dict(sys.modules, {"mori": mori, "mori.io": mori_io}),
            mock.patch.object(torch.cuda, "use_mem_pool", side_effect=lambda p: p),
        ):
            first = fabric.fabric_state_pool()
            second = fabric.fabric_state_pool()
        self.assertEqual(len(made), 1)
        self.assertIs(first, made[0])
        self.assertIs(second, made[0])


class StateWiringTest(unittest.TestCase):
    """A KDA model's per-request state moves over the fabric with its pages."""

    setUpClass = classmethod(ConnectorWiringTest.setUpClass.__func__)
    segment = ConnectorWiringTest.segment

    def test_state_registers_beside_the_pool_and_reaches_the_peer(self):
        body = self.segment("_register_pages")
        self.assertNotIn("also keeps per-request state", body)
        self.assertIn("self._register_state(layer_name, kv_cache)", body)
        self.assertIn("state_descs=", body)
        self.assertIn("num_state_slots=self._num_state_slots", body)

    def test_only_rdma_limits_a_state_registration(self):
        body = self.segment("_register_state")
        self.assertIn(
            "if not self.use_fabric and num_slots * slot_bytes > MAX_RDMA_CHUNK_BYTES",
            body,
        )
        self.assertIn("if self.use_fabric and not desc_fabric_info(desc)[0]:", body)

    def test_the_state_slot_rides_with_the_page_batch(self):
        body = self.segment("_write_blocks")
        fabric_branch = body[body.index("if self.use_fabric:") :]
        fabric_branch = fabric_branch[: fabric_branch.index("return statuses")]
        # Checked before any page is written, posted after the pages.
        self.assertLess(
            fabric_branch.index("self._state_writes(request, engine_id)"),
            fabric_branch.index("self._write_pages("),
        )
        self.assertIn(
            "for session, sizes, local_offsets, remote_offsets in state_writes",
            fabric_branch,
        )

    def test_the_state_pool_hook_reaches_the_model_runner(self):
        runner = (ROOT / "atom/model_engine/model_runner.py").read_text()
        hook = runner.index("KVConnectorFactory.per_request_state_pool(self.config)")
        self.assertLess(hook, runner.index("allocate_per_req_cache(", hook))
        self.assertIn("return fabric_state_pool()", self.source)
