# SPDX-License-Identifier: MIT
# Copyright (C) 2026-2027, Advanced Micro Devices, Inc. All rights reserved.
"""CPU regressions for merging separate drafter pages into a PP producer map."""

from __future__ import annotations

import ast
import math
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TYPES = ROOT / "atom/kv_transfer/disaggregation/types.py"
KIMI = ROOT / "atom/model_ops/attentions/kimi_mla_gdn_attn.py"


def load_transfer(source=None):
    tree = ast.parse(TYPES.read_text() if source is None else source)
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KVTransferTensors"
    )
    scope = {"__name__": __name__, "dataclass": dataclass, "field": field, "math": math}
    exec(  # noqa: S102
        compile(ast.Module(body=[node], type_ignores=[]), str(TYPES), "exec"), scope
    )
    return scope["KVTransferTensors"]


def load_kimi():
    tree = ast.parse(KIMI.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_KimiMLAGDNCommon"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_with_kda_disagg_regions", "_pp_consumer_region_indices"}
    ]
    node = ast.ClassDef(
        name="Builder", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    scope = {
        "MLA_ROWS": "mla",
        "LINEAR_STATE_ROWS": "linear",
        "slot_indexed_caches": lambda runner, replay: [object(), object()],
    }
    exec(  # noqa: S102
        compile(
            ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
            str(KIMI),
            "exec",
        ),
        scope,
    )
    return scope["Builder"]


Transfer = load_transfer()
Builder = load_kimi()


@dataclass(frozen=True)
class Layer:
    layer_num: int


def pages(count, role="mla"):
    return [
        SimpleNamespace(
            region=SimpleNamespace(semantic_role=role, unit_bytes=16, total_bytes=128)
        )
        for _ in range(count)
    ]


def mapped(indices, count):
    result = Transfer(
        pages=pages(len(indices)), block_region_consumer_indices=list(indices)
    )
    # Assignment also permits the original class to serve as the frozen counterexample.
    result.block_region_consumer_count = count
    return result


def published(layers, pp=8):
    builder = Builder()
    builder.replayssm = False
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            kv_transfer_config={"kv_connector": "moriio"},
            pipeline_parallel_size=pp,
            hf_config=SimpleNamespace(model_type="kimi_k3", num_hidden_layers=32),
        ),
        full_attention_layers=list(range(0, 32, 4)),
        has_mla_indexer=False,
    )
    builder.pool_rows = {
        "mla": {Layer(layer): row for row, layer in enumerate(layers)},
        "linear": {},
    }
    builder.state_slot_regions = lambda: ([], 0)
    builder._kda_slot_tp_segments = lambda count: []
    factory = ModuleType("atom.kv_transfer.disaggregation.factory")
    factory.resolve_pd_backend = lambda config: config.get("kv_connector")
    with patch.dict(sys.modules, {factory.__name__: factory}):
        return builder._with_kda_disagg_regions(Transfer(pages=pages(len(layers))))


class DraftMergeTest(unittest.TestCase):
    def test_five_separate_draft_pages_use_whole_consumer_target_span(self):
        target = mapped([6, 7], 8)
        target.merge_pages_and_slot_regions(Transfer(pages=pages(5, "draft")))
        target.set_block_count(8)
        self.assertEqual(len(target.pages), 7)
        self.assertEqual(target.block_region_consumer_indices, [6, 7, 8, 9, 10, 11, 12])
        self.assertEqual(target.block_region_consumer_count, 13)
        self.assertEqual(target.num_blocks, 8)
        self.assertEqual(
            [p.region.semantic_role for p in target.pages],
            ["mla", "mla"] + ["draft"] * 5,
        )

    def test_other_pp_stages_without_draft_pages_keep_their_maps(self):
        target = mapped([0, 1], 8)
        target.merge_pages_and_slot_regions(Transfer())
        self.assertEqual(target.block_region_consumer_indices, [0, 1])
        self.assertEqual(target.block_region_consumer_count, 8)
        self.assertEqual(len(target.pages), 2)

    def test_complete_pp1_without_explicit_map_keeps_positional_contract(self):
        target = Transfer(pages=pages(8))
        target.merge_pages_and_slot_regions(Transfer(pages=pages(5, "draft")))
        target.set_block_count(8)
        self.assertIsNone(target.block_region_consumer_indices)
        self.assertEqual(len(target.pages), 13)

    def test_mapped_target_with_no_whole_consumer_span_is_rejected(self):
        target = Transfer(pages=pages(2), block_region_consumer_indices=[6, 7])
        with self.assertRaises(ValueError):
            target.merge_pages_and_slot_regions(Transfer(pages=pages(5, "draft")))


class KimiPublicationTest(unittest.TestCase):
    def test_actual_target_helper_then_merge_covers_last_stage_draft_tail(self):
        target = published([24, 28])
        self.assertEqual(target.block_region_consumer_indices, [6, 7])
        self.assertEqual(getattr(target, "block_region_consumer_count", None), 8)
        target.merge_pages_and_slot_regions(Transfer(pages=pages(5, "draft")))
        self.assertEqual(target.block_region_consumer_indices, [6, 7, 8, 9, 10, 11, 12])
        self.assertEqual(len(target.pages), len(target.block_region_consumer_indices))

    def test_actual_helper_publishes_nonlast_stage_without_extra_indices(self):
        target = published([0, 4])
        self.assertEqual(target.block_region_consumer_indices, [0, 1])
        self.assertEqual(getattr(target, "block_region_consumer_count", None), 8)

    def test_shared_pool_draft_rows_extend_the_published_consumer_span(self):
        target = published([24, 28, 32, 33])
        self.assertEqual(target.block_region_consumer_indices, [6, 7, 8, 9])
        self.assertEqual(getattr(target, "block_region_consumer_count", None), 10)

    def test_actual_pp1_helper_keeps_unmapped_page_contract(self):
        target = published(list(range(0, 32, 4)), pp=1)
        self.assertIsNone(target.block_region_consumer_indices)
        target.merge_pages_and_slot_regions(Transfer(pages=pages(5, "draft")))
        self.assertIsNone(target.block_region_consumer_indices)
        self.assertEqual(len(target.pages), 13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
