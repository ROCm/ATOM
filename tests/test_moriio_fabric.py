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
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import msgpack
import numpy as np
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


def connector_symbol(name: str, namespace: dict):
    """A module-level function or class of the connector source, by name."""
    tree = ast.parse(CONNECTOR.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
    )
    # A dataclass resolves string annotations through its module.
    scope = {"__name__": __name__, **namespace}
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


class PageBatchTest(unittest.TestCase):
    """`_page_batch` computes each run of same-kind regions' offsets with one
    NumPy expression; the batch must be exactly the per-(region, block) one."""

    @classmethod
    def setUpClass(cls):
        types = pytest.importorskip(
            "atom.kv_transfer.disaggregation.types", reason=_SKIP
        )
        sharded = pytest.importorskip(
            "atom.kv_transfer.disaggregation.sharded_transfer", reason=_SKIP
        )
        cls.coalesce = staticmethod(sharded.coalesce_contiguous)
        base = {
            "Any": Any,
            "np": np,
            "dataclass": dataclass,
            "KVTransferRegion": types.KVTransferRegion,
        }
        cls.Region = connector_symbol("_Region", base)
        unit_offsets = connector_symbol(
            "_unit_offsets", {**base, "_Region": cls.Region}
        )
        helpers = {"_Region": cls.Region, "_unit_offsets": unit_offsets}
        kind_runs = connector_symbol("_kind_runs", {**base, **helpers})
        run_offsets = connector_symbol("_run_offsets", {**base, **helpers})
        cls.page_batch = staticmethod(
            connector_method(
                "_page_batch",
                {
                    **base,
                    **helpers,
                    "_kind_runs": kind_runs,
                    "_run_offsets": run_offsets,
                    "repeated_blocks": fabric.repeated_blocks,
                    "coalesce_contiguous": sharded.coalesce_contiguous,
                },
            )
        )

    def layout(self, reverse: bool):
        """PAGE regions (one reverse-indexed when ``reverse``) and SLOT regions,
        interleaved, laid end to end in one pool of 64 blocks and 4 slots."""
        R = self.Region
        n = 64
        regions = [
            R("page.0.k", "page", 0, 16 * n, 16, False, 16 * n),
            R("page.0.idx", "page", 0, 8 * n, 8, reverse, 8 * n),
            R("page.1.k", "page", 0, 16 * n, 16, False, 16 * n),
            R("slot.0.ring", "slot", 0, 32 * 4, 32, False, 32 * 4),
            R("page.2.v", "page", 0, 24 * n, 24, False, 24 * n),
            R("slot.1.cursor", "slot", 0, 4 * 4, 4, False, 4 * 4),
        ]
        offsets, base = [], 0
        for region in regions:
            offsets.append(base)
            base += region.total
        return regions, offsets

    def per_block(self, conn, local_ids, remote_ids, regions, offsets, slots):
        """The batch built one (region, block) at a time, then coalesced."""
        lo, ro, sz = [], [], []
        for local, peer, l_base, r_base in zip(
            conn._page_regions, regions, conn._page_offsets, offsets
        ):
            pairs = [slots] if local.kind == "slot" else zip(local_ids, remote_ids)
            for lb, rb in pairs:
                lo.append(l_base + local.offset(lb))
                ro.append(r_base + peer.offset(rb))
                sz.append(local.unit)
        merged = self.coalesce(
            np.asarray(lo, dtype=np.int64),
            np.asarray(ro, dtype=np.int64),
            np.asarray(sz, dtype=np.int64),
        )
        return tuple(a.tolist() for a in merged)

    def test_matches_the_per_block_batch(self):
        cases = (
            ([2, 3, 4, 7, 0, 1, 63], [5, 6, 7, 0, 2, 3, 9]),  # runs and gaps
            (list(range(10, 30)), list(range(40, 60))),  # one run per region
            ([9, 8, 7, 6], [1, 2, 3, 4]),  # descending on one end
            ([5, 6, 7, 8, 9], [20, 21, 22]),  # zip stops at the shorter list
            ([], []),  # SLOT units alone
        )
        for reverse in (False, True):
            regions, offsets = self.layout(reverse)
            conn = SimpleNamespace(_page_regions=regions, _page_offsets=offsets)
            # The peer's pool: shifted (regions stay adjacent) or spread out.
            for peer_offsets in (
                [o + 4096 for o in offsets],
                [3 * o + 128 for o in offsets],
            ):
                for local_ids, remote_ids in cases:
                    for into_remote in (True, False):
                        with self.subTest(
                            reverse=reverse,
                            local_ids=local_ids,
                            remote_ids=remote_ids,
                            into_remote=into_remote,
                        ):
                            got = self.page_batch(
                                conn,
                                local_ids,
                                remote_ids,
                                regions,
                                peer_offsets,
                                into_remote,
                                local_slot=1,
                                remote_slot=3,
                            )
                            want = self.per_block(
                                conn,
                                local_ids,
                                remote_ids,
                                regions,
                                peer_offsets,
                                (1, 3),
                            )
                            self.assertEqual(got, want)

    def test_random_layouts_match_the_per_block_batch(self):
        """Runs of PAGE and SLOT regions in any order and length, reverse-indexed
        or not, regions of different sizes, scattered or contiguous blocks; an
        index out of any region's range (a block, or a slot of -1) is refused
        as the per-block batch refuses it."""
        R = self.Region
        rng = np.random.default_rng(4434)
        refused = 0
        for case in range(300):
            regions, offsets, base = [], [], 0
            for i in range(int(rng.integers(1, 12))):
                kind = "slot" if rng.random() < 0.4 else "page"
                unit = int(rng.choice([4, 8, 16, 24]))
                total = unit * int(
                    rng.integers(4, 9) if kind == "slot" else rng.integers(8, 65)
                )
                reverse = bool(rng.random() < 0.3)
                regions.append(R(f"{kind}.{i}", kind, 0, total, unit, reverse, total))
                offsets.append(base)
                base += total
            # Blocks below every PAGE region's count, and a slot below every SLOT's.
            blocks = min(
                [r.total // r.unit for r in regions if r.kind == "page"] or [8]
            )
            slots = min([r.total // r.unit for r in regions if r.kind == "slot"] or [4])
            n = int(rng.integers(0, blocks + 1))
            if rng.random() < 0.5:
                local_ids = rng.permutation(blocks)[:n].tolist()
                remote_ids = rng.permutation(blocks)[:n].tolist()
            else:
                start = int(rng.integers(0, blocks - n + 1))
                local_ids = list(range(start, start + n))
                remote_ids = local_ids[::-1] if rng.random() < 0.3 else local_ids
            local_slot, remote_slot = (int(s) for s in rng.integers(0, slots, 2))
            bad = rng.random()
            if bad < 0.1 and n:
                local_ids[int(rng.integers(0, n))] = blocks + int(rng.integers(0, 64))
            elif bad < 0.2 and n:
                remote_ids[int(rng.integers(0, n))] = -1
            elif bad < 0.3:
                local_slot = -1
            conn = SimpleNamespace(_page_regions=regions, _page_offsets=offsets)
            peer_offsets = [3 * o + 64 for o in offsets]
            args = (conn, local_ids, remote_ids, regions, peer_offsets)
            with self.subTest(case=case):
                try:
                    want = self.per_block(*args, (local_slot, remote_slot))
                except ValueError:
                    refused += 1
                    with self.assertRaisesRegex(ValueError, "out of range"):
                        self.page_batch(*args, False, local_slot, remote_slot)
                    continue
                got = self.page_batch(*args, False, local_slot, remote_slot)
                self.assertEqual(got, want)
        self.assertGreater(refused, 0)

    def test_a_block_out_of_range_is_refused(self):
        regions, offsets = self.layout(True)
        conn = SimpleNamespace(_page_regions=regions, _page_offsets=offsets)
        for local_ids, remote_ids in (([1, 64], [2, 3]), ([1, 2], [2, -1])):
            with self.assertRaisesRegex(ValueError, "out of range"):
                self.page_batch(
                    conn, local_ids, remote_ids, regions, offsets, True, 0, 0
                )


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
