# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Pure-Python/CPU equivalence tests for `prepare_model` fast paths.

Covers:
1. `band_offsets` 1-band fast path & `aligned_spans` bit-exact parity vs the
   multi-band reference (`atom/model_ops/indexer/workspace.py`).
2. `make_compress_plans` power-of-2 / ratio-1 fast paths for masks and
   `key_rope` positions (`atom/model_ops/v4_kernels/compress_plan.py`).
3. `DeepseekV41MetadataBuilder._prepare_step` + `_settle` single-pass deferred
   staging for speculative decode (both `rejected > 0` and `rejected == 0`,
   `lean`, dummy, and non-deferred cases).
4. `PackedCopy` prefix cache sizing / helpers (`atom/utils/packed_h2d.py`) and
   atomic `PublicationGroup.set_counts` (`atom/utils/h2d.py`).
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_compress_plan():
    return _load_module(
        "_compress_plan_fast_test", "atom/model_ops/v4_kernels/compress_plan.py"
    )


def _load_workspace_fns():
    """Extract `ROW_ALIGN`, `aligned_spans`, and `band_offsets` from
    `atom/model_ops/indexer/workspace.py` without pulling GPU/aiter imports."""
    path = ROOT / "atom/model_ops/indexer/workspace.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"ROW_ALIGN", "aligned_spans", "band_offsets"}
    nodes = []
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets)
        ) or (isinstance(node, ast.FunctionDef) and node.name in wanted):
            nodes.append(node)
    scope = {"np": np}
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),
        scope,
    )
    return scope


def _load_packed_h2d_helpers():
    """Extract `_pad16`, `_single_active`, `_PREFIX_CACHE`, `_PLANNED_PREFIX_CACHE`,
    and `PackedCopy` from `atom/utils/packed_h2d.py` without requiring Triton."""
    path = ROOT / "atom/utils/packed_h2d.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {
        "_pad16",
        "_single_active",
        "_PREFIX_CACHE",
        "_PLANNED_DMA_STEP",
        "_PLANNED_PREFIX_CACHE",
        "PackedCopy",
    }
    nodes = []
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets)
        ) or (
            isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
        ):
            nodes.append(node)
    scope = {
        "np": np,
        "torch": torch,
        "gather_rows": lambda dst, src, rows: np.copyto(dst, src[rows]),
        "scatter_packed_words": None,
        "scatter_packed_rows": None,
    }
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"),
        scope,
    )
    return scope


def _load_h2d_set_counts():
    """Extract `PublicationGroup.set_counts` from `atom/utils/h2d.py`."""
    path = ROOT / "atom/utils/h2d.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "PublicationGroup"
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "set_counts"
    )
    scope = {}
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=[fn_node], type_ignores=[]), str(path), "exec"),
        scope,
    )
    return scope["set_counts"]


def _reference_band_offsets(visible, capacity, out, row_align=64):
    spans = (visible.astype(np.int64) + row_align - 1) // row_align * row_align
    if spans.size and int(spans.max()) > capacity:
        raise ValueError(
            f"a {int(spans.max())}-element row exceeds the {capacity}-element "
            "packed logits buffer"
        )
    ends = np.cumsum(spans)
    bands, first, base = [], 0, 0
    while first < len(spans):
        end = int(np.searchsorted(ends, base + capacity, side="right"))
        out[first:end] = ends[first:end] - spans[first:end] - base
        bands.append((first, end))
        base, first = int(ends[end - 1]), end
    return tuple(bands)


def _reference_compress_plans(
    extend_lens,
    context_lens,
    ratios_overlap,
    *,
    running_bs=None,
    max_q_len=None,
    extra_write=0,
    write_from=None,
    key_rope=True,
    full_wcap=512,
):
    """Independent scalar-loop reference for `make_compress_plans`."""
    extend = [int(x) for x in extend_lens]
    ctx = [int(x) for x in context_lens]
    out = {}
    for ratio, is_overlap in ratios_overlap:
        k_pool = ratio * (2 if is_overlap else 1)
        k_write = k_pool + extra_write
        c_rows, w_rows = [], []
        ragged = 0
        for b, (q, c) in enumerate(zip(extend, ctx)):
            start = c - q
            for j in range(q):
                pos = start + j
                wlen = max(k_pool - 1 - j, 0)
                row = [ragged, b, pos, wlen]
                if (pos + 1) % ratio == 0 and (
                    write_from is None or pos >= int(write_from[b])
                ):
                    c_rows.append(row)
                if pos + k_write >= c:
                    w_rows.append(row)
                ragged += 1
        n_c, n_w = len(c_rows), len(w_rows)
        if running_bs is not None:
            c_slice = running_bs * ((max_q_len + ratio - 1) // ratio)
            w_slice = running_bs * min(max_q_len, k_write)
        else:
            c_slice, w_slice = n_c, full_wcap
        c_arr = np.full((c_slice, 4), -1, dtype=np.int32)
        if n_c:
            c_arr[:n_c] = np.asarray(c_rows, dtype=np.int32)
        w_arr = np.full((w_slice, 4), -1, dtype=np.int32)
        if n_w:
            w_arr[:n_w] = np.asarray(w_rows, dtype=np.int32)
        kr = ((c_arr[:, 2].astype(np.int64) // ratio) * ratio) if key_rope else None
        out[ratio] = (c_arr, w_arr, n_c, n_w, kr)
    return out


class _FakeBuf:
    """Minimal CpuGpuBuffer stand-in for CPU equivalence tests."""

    def __init__(self, *shape, dtype=torch.int32, fill=0):
        self.cpu = torch.full(shape, fill, dtype=dtype)
        self.gpu = torch.full(shape, fill, dtype=dtype)
        self.np = self.cpu.numpy()
        self.acquire_calls = 0

    def acquire_write(self):
        self.acquire_calls += 1

    def copy_to_gpu(self, count=None):
        if count is None:
            self.gpu.copy_(self.cpu)
            return self.gpu
        self.gpu[:count].copy_(self.cpu[:count])
        return self.gpu[:count]


class _FakeBinding:
    def __init__(self, buf):
        self.source = buf.cpu
        self.destination = buf.gpu
        self._buf = buf


class _FakeGroup:
    """Minimal PublicationGroup stand-in tracking counts & publish calls."""

    def __init__(self, buffers: dict[str, _FakeBuf]):
        self.name = "step_metadata"
        self.members = tuple(_FakeBinding(b) for b in buffers.values())
        self.indices = {name: i for i, name in enumerate(buffers.keys())}
        self._buffer_indices = {b: i for i, b in enumerate(buffers.values())}
        self.counts = [None] * len(self.members)
        self.publish_calls = 0
        self.last_published_counts = None

    def check_writable(self):
        pass

    def set_count(self, buffer, count):
        self.counts[self._buffer_indices[buffer]] = count

    def set_counts(self, counts):
        unknown = counts.keys() - self.indices.keys()
        if unknown:
            raise KeyError(f"{self.name}: not members: {sorted(unknown)}")
        for name, count in counts.items():
            self.counts[self.indices[name]] = count

    def publish(self):
        self.publish_calls += 1
        self.last_published_counts = {
            name: self.counts[idx] for name, idx in self.indices.items()
        }
        for member, count in zip(self.members, self.counts):
            if count:
                member.destination[:count].copy_(member.source[:count])
        self.counts = [None] * len(self.members)


# ---------------------------------------------------------------------------
# 1. band_offsets & aligned_spans tests
# ---------------------------------------------------------------------------


class TestBandOffsetsFastPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ws = _load_workspace_fns()
        cls.ROW_ALIGN = ws["ROW_ALIGN"]
        cls.aligned_spans = staticmethod(ws["aligned_spans"])
        cls.band_offsets = staticmethod(ws["band_offsets"])

    def _assert_matches_reference(self, visible, capacity, *, out_pad=0):
        n = len(visible)
        sentinel = -777
        out_fast = np.full(n + out_pad, sentinel, dtype=np.int32)
        out_ref = np.full(n + out_pad, sentinel, dtype=np.int32)
        bands_fast = self.band_offsets(visible, capacity, out_fast)
        bands_ref = _reference_band_offsets(visible, capacity, out_ref, self.ROW_ALIGN)
        self.assertEqual(bands_fast, bands_ref)
        np.testing.assert_array_equal(out_fast, out_ref)
        if out_pad:
            np.testing.assert_array_equal(out_fast[n:], sentinel)

    def test_aligned_spans_exact_boundaries(self):
        vals = [0, 1, 2, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 131071, 131072]
        for v in vals:
            expected = (v + 63) // 64 * 64
            self.assertEqual(self.aligned_spans(v), expected)
        for dtype in (np.int32, np.int64):
            arr = np.asarray(vals, dtype=dtype)
            expected = (arr + 63) // 64 * 64
            np.testing.assert_array_equal(self.aligned_spans(arr), expected)

    def test_empty_and_single_row(self):
        self._assert_matches_reference(np.empty(0, dtype=np.int32), 1024)
        self._assert_matches_reference(np.empty(0, dtype=np.int32), 0)
        self._assert_matches_reference(np.array([0], dtype=np.int32), 0)
        self._assert_matches_reference(np.array([1], dtype=np.int32), 64)
        self._assert_matches_reference(np.array([64], dtype=np.int32), 64)
        self._assert_matches_reference(np.array([64], dtype=np.int32), 128, out_pad=16)

    def test_exact_capacity_boundary_one_vs_two_bands(self):
        # 4 rows * 64 aligned = 256 -> exact 1-band at cap=256, 2 bands at cap=255/192.
        vis = np.array([1, 64, 33, 60], dtype=np.int32)
        out = np.empty(4, dtype=np.int32)
        self.assertEqual(self.band_offsets(vis, 256, out), ((0, 4),))
        self._assert_matches_reference(vis, 256, out_pad=8)
        self._assert_matches_reference(vis, 255, out_pad=8)
        self._assert_matches_reference(vis, 192, out_pad=8)
        # sum == capacity + 1 (in aligned units, 256 + 64 = 320 vs 256)
        vis2 = np.array([64, 64, 64, 64, 1], dtype=np.int32)
        self._assert_matches_reference(vis2, 256, out_pad=4)
        self._assert_matches_reference(vis2, 320, out_pad=4)

    def test_zero_and_padding_rows(self):
        self._assert_matches_reference(np.zeros(16, dtype=np.int32), 0)
        self._assert_matches_reference(np.zeros(16, dtype=np.int32), 64)
        # Interleaved zeros (padding rows) across 1-band and multi-band.
        vis = np.array([0, 64, 0, 0, 128, 0, 65, 0, 0], dtype=np.int32)
        for cap in (128, 192, 256, 320, 1024):
            self._assert_matches_reference(vis, cap, out_pad=5)

    def test_random_shapes_and_capacities(self):
        rng = np.random.default_rng(42)
        for _ in range(120):
            n = int(rng.integers(1, 300))
            vis = rng.integers(0, 2048, size=n, dtype=np.int32)
            # Zero out ~20% rows as padding rows.
            vis[rng.random(n) < 0.2] = 0
            spans = (vis.astype(np.int64) + 63) // 64 * 64
            max_span = int(spans.max())
            total = int(spans.sum())
            # Exercise exact 1-band, just-under 1-band, and tight multi-band.
            for cap in (
                total,
                max(total + 64, max_span),
                max(total - 1, max_span),
                max(max_span, total // 3),
                max_span,
            ):
                self._assert_matches_reference(vis, cap, out_pad=7)

    def test_row_exceeding_capacity_raises(self):
        out = np.empty(4, dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "128-element row exceeds the 64"):
            self.band_offsets(np.array([65], dtype=np.int32), 64, out)
        with self.assertRaisesRegex(ValueError, "192-element row exceeds the 128"):
            self.band_offsets(np.array([10, 130, 5], dtype=np.int32), 128, out)


# ---------------------------------------------------------------------------
# 2. make_compress_plans fast-path tests
# ---------------------------------------------------------------------------


class TestCompressPlanFastPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = _load_compress_plan()

    def _make_bufs(self, ratios, cap=512, with_key_rope=True):
        bufs = {}
        for ratio, _ in ratios:
            entry = {
                "compress": _FakeBuf(cap, 4, dtype=torch.int32, fill=99),
                "write": _FakeBuf(cap, 4, dtype=torch.int32, fill=99),
            }
            if with_key_rope:
                entry["key_rope"] = _FakeBuf(cap, dtype=torch.int64, fill=99)
            bufs[ratio] = entry
        return bufs

    def _check_parity(
        self,
        extend,
        context,
        ratios_overlap,
        *,
        running_bs=None,
        max_q_len=None,
        extra_write=0,
        write_from=None,
        with_key_rope=True,
    ):
        cap = 512
        bufs = self._make_bufs(ratios_overlap, cap=cap, with_key_rope=with_key_rope)
        plans = self.cp.make_compress_plans(
            extend,
            context,
            ratios_overlap,
            plan_buffers=bufs,
            running_bs=running_bs,
            max_q_len=max_q_len,
            extra_write=extra_write,
            write_from=write_from,
        )
        ref = _reference_compress_plans(
            extend,
            context,
            ratios_overlap,
            running_bs=running_bs,
            max_q_len=max_q_len,
            extra_write=extra_write,
            write_from=write_from,
            key_rope=with_key_rope,
            full_wcap=cap,
        )
        for ratio, _ in ratios_overlap:
            c_ref, w_ref, nc_ref, nw_ref, kr_ref = ref[ratio]
            p = plans[ratio]
            self.assertEqual(p.num_compress, nc_ref)
            self.assertEqual(p.num_write, nw_ref)
            np.testing.assert_array_equal(p.compress_plan_gpu.numpy(), c_ref)
            np.testing.assert_array_equal(p.write_plan_gpu.numpy(), w_ref)
            if with_key_rope:
                self.assertEqual(p.key_rope_positions_gpu.dtype, torch.int64)
                np.testing.assert_array_equal(p.key_rope_positions_gpu.numpy(), kr_ref)
            else:
                self.assertIsNone(p.key_rope_positions_gpu)

    def test_decode_cg_ratios_1_2_4_and_non_pow2(self):
        ratios = [(1, False), (2, False), (3, False), (4, True)]
        rng = np.random.default_rng(7)
        for running_bs, qlen in [(8, 1), (8, 4), (16, 6)]:
            for bs in (0, 1, running_bs // 2, running_bs):
                extend = np.full(bs, qlen, dtype=np.int32)
                context = rng.integers(qlen, 4096, size=bs, dtype=np.int32)
                self._check_parity(
                    extend,
                    context,
                    ratios,
                    running_bs=running_bs,
                    max_q_len=qlen,
                    extra_write=qlen - 1,
                    with_key_rope=True,
                )

    def test_eager_ragged_with_and_without_write_from(self):
        ratios = [(1, False), (2, False), (4, True), (128, False)]
        extend = np.array([1, 5, 13, 64, 7], dtype=np.int32)
        context = np.array([10, 520, 260, 1024, 15], dtype=np.int32)
        self._check_parity(extend, context, ratios, extra_write=0, with_key_rope=True)
        self._check_parity(extend, context, ratios, extra_write=0, with_key_rope=False)
        write_from = np.array([0, 518, 256, 1000, 0], dtype=np.int32)
        self._check_parity(
            extend,
            context,
            ratios,
            extra_write=0,
            write_from=write_from,
            with_key_rope=True,
        )


# ---------------------------------------------------------------------------
# 3. _prepare_step + _settle single-pass speculative decode tests
# ---------------------------------------------------------------------------


def _build_backend_harness():
    """Load the real `stage_positions`, `prepare_batch_step`, `_Unsettled`,
    `_prepare_step`, `_settle`, and `_settle_heads` directly from source
    without importing GPU/vLLM/aiter dependencies."""
    from enum import IntEnum

    class RoundService(IntEnum):
        NONE = 0
        FORWARD = 1
        LEAN = 2
        DEVICE = 3

    class AttnState(IntEnum):
        DECODE = 0
        PREFILL_PREFIX = 1

    @dataclass
    class AttentionMetaData:
        cu_seqlens_q: object
        max_seqlen_q: int
        max_seqlen_k: int
        state: object

    # 1) Extract metadata.py core pieces.
    meta_path = ROOT / "atom/model_ops/attentions/deepseek_v41/metadata.py"
    meta_tree = ast.parse(meta_path.read_text(encoding="utf-8"))
    meta_wanted = {
        "RequestSpan",
        "BatchStep",
        "StepPlan",
        "visible_buffer_name",
        "stage_positions",
        "prepare_batch_step",
    }
    meta_nodes = [
        n
        for n in meta_tree.body
        if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in meta_wanted
    ]

    def prefill_positions(token_indices, starts, cu, lengths, out):
        pos = 0
        for start, length in zip(starts.tolist(), lengths.tolist()):
            out[pos : pos + length] = np.arange(start, start + length, dtype=out.dtype)
            pos += length
        return out

    def build_query_layout(
        lengths, running_bs, running_tokens, cu_seqlens_q, batch_ids
    ):
        cu_seqlens_q[0] = 0
        np.cumsum(lengths, out=cu_seqlens_q[1 : len(lengths) + 1])
        cu_seqlens_q[len(lengths) + 1 : running_bs + 1] = cu_seqlens_q[len(lengths)]
        batch_ids[:running_tokens] = -1
        pos = 0
        for i, n in enumerate(lengths.tolist()):
            batch_ids[pos : pos + n] = i
            pos += n

    class _FakeBlockTableState:
        def __init__(self, buf):
            self._buf = buf

        def prepare(self, rows, pad_to, page_limit=None):
            self._buf.np[:pad_to] = 0
            for i, row in enumerate(rows):
                self._buf.np[i, : len(row)] = row
            return self

        def stage(self, running_bs, group):
            group.set_count(self._buf, running_bs)

        def publish(self, running_bs):
            return self._buf.copy_to_gpu(running_bs)

    from collections.abc import Mapping
    from dataclasses import field
    from types import MappingProxyType
    from typing import NamedTuple

    meta_scope = {
        "Mapping": Mapping,
        "MappingProxyType": MappingProxyType,
        "NamedTuple": NamedTuple,
        "dataclass": dataclass,
        "field": field,
        "np": np,
        "torch": torch,
        "CpuGpuBuffer": _FakeBuf,
        "TileWorkspace": object,
        "prefill_positions": prefill_positions,
        "build_query_layout": build_query_layout,
        "block_table_state": _FakeBlockTableState,
    }
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(ast.Module(body=meta_nodes, type_ignores=[]), str(meta_path), "exec"),
        meta_scope,
    )

    # 2) Extract _Unsettled and methods of DeepseekV41MetadataBuilder from backend.py.
    backend_path = ROOT / "atom/model_ops/attentions/deepseek_v41/backend.py"
    backend_tree = ast.parse(backend_path.read_text(encoding="utf-8"))
    unsettled_node = next(
        n
        for n in backend_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_Unsettled"
    )
    builder_cls = next(
        n
        for n in backend_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41MetadataBuilder"
    )
    method_names = {
        "_prepare_step",
        "take_spec_status",
        "_settle",
        "_settle_heads",
        "_assemble_metadata",
        "_token_mask",
        "_step_group",
    }
    methods = [
        n
        for n in builder_cls.body
        if isinstance(n, ast.FunctionDef) and n.name in method_names
    ]
    harness_cls = ast.ClassDef(
        name="_BuilderHarness",
        bases=[],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    from collections.abc import Callable

    backend_scope = {
        "Callable": Callable,
        "SimpleNamespace": SimpleNamespace,
        "dataclass": dataclass,
        "replace": replace,
        "np": np,
        "torch": torch,
        "ENGRAM_ROWS": "v41_engram_rows",
        "RoundService": RoundService,
        "AttnState": AttnState,
        "AttentionMetaData": AttentionMetaData,
        "stage_positions": meta_scope["stage_positions"],
    }
    exec(  # noqa: S102 - execute only AST nodes from this repository's source.
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[unsettled_node, harness_cls], type_ignores=[])
            ),
            str(backend_path),
            "exec",
        ),
        backend_scope,
    )
    return meta_scope, backend_scope, RoundService


class _CountingScorePlanner:
    """Minimal ScorePlanner using real `band_offsets` + counting invocations."""

    def __init__(self, ratios, capacity, band_offsets_fn, visible_name_fn):
        self.ratios = tuple(ratios)
        self.capacity = capacity
        self._band_offsets = band_offsets_fn
        self._visible_name = visible_name_fn
        self.names = tuple(
            f"v41_score_{field}_{r}"
            for r in self.ratios
            for field in ("offsets", "block_offsets")
        )
        self.calls = 0

    def __call__(self, buffers, rows):
        self.calls += 1
        bands = {}
        for ratio in self.ratios:
            vis = buffers[self._visible_name(ratio)].np[:rows]
            offs = buffers[f"v41_score_offsets_{ratio}"].np
            boffs = buffers[f"v41_score_block_offsets_{ratio}"].np
            bands[f"v41_score_bands_{ratio}"] = self._band_offsets(
                vis, self.capacity, offs
            )
            np.floor_divide(offs[:rows], 64, out=boffs[:rows])
        return SimpleNamespace(rows=dict.fromkeys(self.names, rows), host=bands)


class TestSinglePassSpeculativeDecode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cp = _load_compress_plan()
        cls.ws = _load_workspace_fns()
        cls.meta_scope, cls.backend_scope, cls.RoundService = _build_backend_harness()

    def _make_builder(self, *, running_bs=4, running_tokens=24, service=None):
        ratios = ((1, False), (2, False))
        cp = self.cp
        meta = self.meta_scope
        backend = self.backend_scope
        RoundService = self.RoundService
        service = RoundService.NONE if service is None else service

        # Allocate fake forward_vars matching DeepseekV41MetadataBuilder.
        max_tokens = 64
        max_bs = 8
        forward_vars = {
            "positions": _FakeBuf(max_tokens, dtype=torch.int64, fill=-9),
            "cu_seqlens_q": _FakeBuf(max_bs + 1, dtype=torch.int32, fill=0),
            "batch_id_per_q_token": _FakeBuf(max_tokens, dtype=torch.int32, fill=-1),
            "block_tables": _FakeBuf(max_bs, 16, dtype=torch.int32, fill=0),
            "state_slot_out": _FakeBuf(max_bs, dtype=torch.int32, fill=0),
            "v41_engram_rows": _FakeBuf(max_tokens + 1, dtype=torch.int32, fill=0),
            "v41_index_visible_1": _FakeBuf(max_tokens, dtype=torch.int32, fill=-9),
            "v41_index_visible_2": _FakeBuf(max_tokens, dtype=torch.int32, fill=-9),
            "v41_score_offsets_1": _FakeBuf(max_tokens, dtype=torch.int32, fill=-9),
            "v41_score_block_offsets_1": _FakeBuf(
                max_tokens, dtype=torch.int32, fill=-9
            ),
            "v41_score_offsets_2": _FakeBuf(max_tokens, dtype=torch.int32, fill=-9),
            "v41_score_block_offsets_2": _FakeBuf(
                max_tokens, dtype=torch.int32, fill=-9
            ),
            "v4_compress_plan_1": _FakeBuf(64, 4, dtype=torch.int32, fill=-1),
            "v4_write_plan_1": _FakeBuf(64, 4, dtype=torch.int32, fill=-1),
            "v41_key_rope_positions_1": _FakeBuf(64, dtype=torch.int64, fill=-1),
            "v4_compress_plan_2": _FakeBuf(64, 4, dtype=torch.int32, fill=-1),
            "v4_write_plan_2": _FakeBuf(64, 4, dtype=torch.int32, fill=-1),
            "v41_key_rope_positions_2": _FakeBuf(64, dtype=torch.int64, fill=-2),
        }
        group = _FakeGroup(forward_vars)
        planner = _CountingScorePlanner(
            (1, 2),
            capacity=1 << 20,
            band_offsets_fn=self.ws["band_offsets"],
            visible_name_fn=meta["visible_buffer_name"],
        )

        # Count stage_positions and compress_plan invocations.
        counts = {"stage_positions": 0, "compress_plans": 0, "prepare_state": 0}
        real_stage_positions = meta["stage_positions"]

        def counting_stage_positions(*args, **kwargs):
            counts["stage_positions"] += 1
            return real_stage_positions(*args, **kwargs)

        meta["stage_positions"] = counting_stage_positions
        backend["stage_positions"] = counting_stage_positions

        builder = backend["_BuilderHarness"]()
        builder.geometry = SimpleNamespace(compress_ratios=ratios, speculative_tokens=5)
        builder.model_runner = SimpleNamespace(
            forward_vars=forward_vars, h2d_groups={"step_metadata": group}
        )
        builder.step_planners = (planner,)
        builder._decoder_replays = False
        builder._unsettled = None
        builder.decode_round = SimpleNamespace(
            service=lambda *a, **kw: service,
            laid_out=lambda md: None,
        )

        def _stage(name, values, pad_to=None, *, publication_group=None):
            buf = forward_vars[name]
            n = len(values) if pad_to is None else pad_to
            buf.np[: len(values)] = values
            if n > len(values):
                buf.np[len(values) : n] = 0
            if publication_group is not None:
                publication_group.set_count(buf, n)
                return buf.gpu[:n]
            return buf.copy_to_gpu(n)

        def _populate_state_slot_mappings(ns, bs, rbs, *, publication_group=None):
            return _stage(
                "state_slot_out",
                np.asarray(ns.state_slots_committed, dtype=np.int32),
                pad_to=rbs,
                publication_group=publication_group,
            )

        def _build_compress_plans(
            extend_lens,
            context_lens,
            *,
            write_from=None,
            running_bs=None,
            max_q_len=None,
            extra_write=0,
            group=None,
        ):
            counts["compress_plans"] += 1
            plan_buffers = {
                r: {
                    "compress": forward_vars[f"v4_compress_plan_{r}"],
                    "write": forward_vars[f"v4_write_plan_{r}"],
                    "key_rope": forward_vars[f"v41_key_rope_positions_{r}"],
                }
                for r, _ in ratios
            }
            return cp.make_compress_plans(
                extend_lens,
                context_lens,
                ratios,
                plan_buffers=plan_buffers,
                group=group,
                running_bs=running_bs,
                max_q_len=max_q_len,
                extra_write=extra_write,
                write_from=write_from,
            )

        builder._stage = _stage
        builder._populate_state_slot_mappings = _populate_state_slot_mappings
        builder._build_compress_plans = _build_compress_plans
        builder._check_metadata_writable = lambda *names: None
        builder._prepare_state = lambda md, on_device=True: counts.__setitem__(
            "prepare_state", counts["prepare_state"] + 1
        )

        # Minimal cache whose `begin_step` delegates to the real `prepare_batch_step`.
        class _FakeCache:
            def begin_step(
                self,
                requests,
                *,
                block_tables,
                tentative=False,
                is_prefill=False,
                buffers=None,
                running_bs=None,
                running_tokens=None,
                max_q_len=None,
                state_slot_out=None,
                plans=None,
                publication_group=None,
                query_prefix_ready=False,
                planners=(),
                floors=None,
                cached_until=None,
                finals=None,
                start_histories=None,
                lean=False,
                defer_positions=False,
            ):
                step = meta["prepare_batch_step"](
                    tuple(requests),
                    torch.device("cpu"),
                    block_tables=block_tables,
                    tentative=tentative,
                    is_prefill=is_prefill,
                    buffers=buffers,
                    running_bs=running_bs,
                    running_tokens=running_tokens,
                    max_q_len=max_q_len,
                    state_slot_out=state_slot_out,
                    ratios=tuple(r for r, _ in ratios),
                    publication_group=publication_group,
                    query_prefix_ready=query_prefix_ready,
                    planners=() if lean else planners,
                    defer_positions=defer_positions,
                )
                step.plans = {} if lean else plans
                return step

        return builder, _FakeCache(), forward_vars, group, planner, counts

    def _run_scenario(
        self,
        initial_positions,
        final_positions,
        *,
        service=None,
        is_dummy=False,
        use_final_heads=True,
    ):
        RequestSpan = self.meta_scope["RequestSpan"]
        running_bs, max_q_len = 4, 6
        running_tokens = running_bs * max_q_len
        builder, cache, fvars, group, planner, counts = self._make_builder(
            running_bs=running_bs, running_tokens=running_tokens, service=service
        )
        # Pre-populate query metadata (as prepare_query_metadata does on serving).
        lengths = np.array([max_q_len] * len(initial_positions), dtype=np.int32)
        fvars["cu_seqlens_q"].np[0] = 0
        np.cumsum(lengths, out=fvars["cu_seqlens_q"].np[1 : len(lengths) + 1])
        fvars["cu_seqlens_q"].np[len(lengths) + 1 : running_bs + 1] = fvars[
            "cu_seqlens_q"
        ].np[len(lengths)]
        fvars["cu_seqlens_q"].copy_to_gpu(running_bs + 1)

        spans = [
            RequestSpan(i, pos, i * max_q_len, max_q_len, i)
            for i, pos in enumerate(initial_positions)
        ]
        rows = [np.arange(8, dtype=np.int32) for _ in spans]
        batch = SimpleNamespace(
            is_dummy_run=is_dummy,
            is_final_chunk=None,
            multimodal_data={},
        )
        final_heads_fn = (
            (lambda: np.asarray(final_positions, dtype=np.int32))
            if use_final_heads
            else None
        )
        md, positions_gpu = builder._prepare_step(
            batch,
            spans,
            rows,
            cache,
            running_bs,
            running_tokens,
            max_q_len=max_q_len,
            tentative=True,
            is_prefill=False,
            final_heads=final_heads_fn,
        )
        pre_settle = dict(counts)
        pre_publish = group.publish_calls
        if use_final_heads:
            builder._unsettled.state_owed = True
            proc = SimpleNamespace(take_deferred_spec_status=lambda: None)
            builder.take_spec_status(proc)
        return md, positions_gpu, fvars, group, planner, counts, pre_settle, pre_publish

    def _assert_step_equal(self, a, b):
        md_a, fvars_a, grp_a = a
        md_b, fvars_b, grp_b = b
        self.assertEqual(md_a.max_seqlen_k, md_b.max_seqlen_k)
        self.assertEqual(md_a.step.requests, md_b.step.requests)
        np.testing.assert_array_equal(
            md_a.step.request_positions, md_b.step.request_positions
        )
        self.assertEqual(md_a.step.planned_host, md_b.step.planned_host)
        self.assertEqual(set(md_a.step.planned.keys()), set(md_b.step.planned.keys()))
        for name in md_a.step.planned:
            self.assertTrue(
                torch.equal(md_a.step.planned[name], md_b.step.planned[name]),
                f"mismatch in planned[{name}]",
            )
        self.assertEqual(set(md_a.step.plans.keys()), set(md_b.step.plans.keys()))
        for ratio in md_a.step.plans:
            pa, pb = md_a.step.plans[ratio], md_b.step.plans[ratio]
            self.assertEqual(pa.num_compress, pb.num_compress)
            self.assertEqual(pa.num_write, pb.num_write)
            self.assertTrue(torch.equal(pa.compress_plan_gpu, pb.compress_plan_gpu))
            self.assertTrue(torch.equal(pa.write_plan_gpu, pb.write_plan_gpu))
            self.assertTrue(
                torch.equal(pa.key_rope_positions_gpu, pb.key_rope_positions_gpu)
            )
        for name in (
            "positions",
            "v41_index_visible_1",
            "v41_index_visible_2",
            "v41_score_offsets_1",
            "v41_score_block_offsets_1",
            "v41_score_offsets_2",
            "v41_score_block_offsets_2",
            "v4_compress_plan_1",
            "v4_write_plan_1",
            "v41_key_rope_positions_1",
            "v4_compress_plan_2",
            "v4_write_plan_2",
            "v41_key_rope_positions_2",
        ):
            self.assertTrue(
                torch.equal(fvars_a[name].gpu, fvars_b[name].gpu),
                f"GPU buffer mismatch for {name}",
            )
        self.assertEqual(grp_a.last_published_counts, grp_b.last_published_counts)

    def test_rejected_gt_zero_runs_single_pass_and_matches_direct_build(self):
        # Speculative decode where requests rejected 3, 1, 5 tokens.
        initial = [120, 240, 360]
        final = [117, 239, 355]
        md, _, fvars, grp, planner, counts, pre_settle, pre_pub = self._run_scenario(
            initial, final, use_final_heads=True
        )
        # Pass #1 skipped completely before settle!
        self.assertEqual(pre_settle["stage_positions"], 0)
        self.assertEqual(pre_settle["compress_plans"], 0)
        self.assertEqual(pre_pub, 0)
        # Settle ran everything EXACTLY ONCE!
        self.assertEqual(counts["stage_positions"], 1)
        self.assertEqual(counts["compress_plans"], 1)
        self.assertEqual(planner.calls, 1)
        self.assertEqual(grp.publish_calls, 1)
        self.assertEqual(counts["prepare_state"], 1)

        # Bit-exact parity against non-deferred build already at `final` heads.
        ref_md, _, ref_fvars, ref_grp, *_ = self._run_scenario(
            final, final, use_final_heads=False
        )
        self._assert_step_equal((md, fvars, grp), (ref_md, ref_fvars, ref_grp))

    def test_rejected_eq_zero_still_runs_single_pass_and_matches_direct_build(self):
        # CRITICAL edge case: zero rejections (`final == initial`, moved == False).
        # Because Pass #1 was deferred, `_settle` MUST still run Pass #2 once!
        heads = [120, 241, 362]
        md, _, fvars, grp, planner, counts, pre_settle, pre_pub = self._run_scenario(
            heads, heads, use_final_heads=True
        )
        self.assertEqual(pre_settle["stage_positions"], 0)
        self.assertEqual(pre_settle["compress_plans"], 0)
        self.assertEqual(pre_pub, 0)
        self.assertEqual(counts["stage_positions"], 1)
        self.assertEqual(counts["compress_plans"], 1)
        self.assertEqual(planner.calls, 1)
        self.assertEqual(grp.publish_calls, 1)
        self.assertEqual(counts["prepare_state"], 1)

        ref_md, _, ref_fvars, ref_grp, *_ = self._run_scenario(
            heads, heads, use_final_heads=False
        )
        self._assert_step_equal((md, fvars, grp), (ref_md, ref_fvars, ref_grp))

    def test_lean_step_runs_positions_once_and_skips_plans(self):
        initial = [100, 200]
        final = [98, 200]
        md, _, _fvars, grp, planner, counts, pre_settle, _ = self._run_scenario(
            initial, final, service=self.RoundService.LEAN, use_final_heads=True
        )
        self.assertEqual(pre_settle["stage_positions"], 0)
        self.assertEqual(counts["stage_positions"], 1)
        self.assertEqual(counts["compress_plans"], 0)
        self.assertEqual(planner.calls, 0)
        self.assertEqual(grp.publish_calls, 1)
        self.assertEqual(md.step.plans, {})
        self.assertEqual(md.step.planned, {})
        np.testing.assert_array_equal(md.step.request_positions, np.array(final))

    def test_dummy_run_does_not_defer_pass1(self):
        heads = [64, 128]
        md, _, _fvars, grp, _planner, counts, pre_settle, pre_pub = self._run_scenario(
            heads, [60, 120], is_dummy=True, use_final_heads=True
        )
        # Dummy run stages eagerly in Pass #1 and `_settle_heads` returns False.
        self.assertEqual(pre_settle["stage_positions"], 1)
        self.assertEqual(pre_settle["compress_plans"], 1)
        self.assertEqual(pre_pub, 0)
        self.assertEqual(counts["stage_positions"], 1)
        self.assertEqual(counts["compress_plans"], 1)
        self.assertEqual(grp.publish_calls, 1)
        np.testing.assert_array_equal(md.step.request_positions, np.array(heads))

    def test_defer_positions_requires_publication_group(self):
        RequestSpan = self.meta_scope["RequestSpan"]
        prepare_batch_step = self.meta_scope["prepare_batch_step"]
        spans = (RequestSpan(0, 16, 0, 1, 0),)
        rows = [np.arange(4, dtype=np.int32)]
        with self.assertRaisesRegex(
            ValueError, "defer_positions requires a publication_group"
        ):
            prepare_batch_step(
                spans,
                torch.device("cpu"),
                block_tables=rows,
                publication_group=None,
                defer_positions=True,
            )


# ---------------------------------------------------------------------------
# 4. PackedCopy prefix cache & PublicationGroup.set_counts tests
# ---------------------------------------------------------------------------


class TestPackedCopyAndH2DHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ph = _load_packed_h2d_helpers()
        cls.set_counts = staticmethod(_load_h2d_set_counts())

    def test_pad16_and_single_active(self):
        pad16 = self.ph["_pad16"]
        for n in range(257):
            self.assertEqual(pad16(n), -(-n // 16) * 16)
        single = self.ph["_single_active"]
        self.assertEqual(single([]), -1)
        self.assertEqual(single([None, 0, None]), -1)
        self.assertEqual(single([None, 5, 0]), 1)
        self.assertEqual(single([3, None, None]), 0)
        self.assertEqual(single([3, 4, None]), -1)
        self.assertEqual(single([0, 1, 2]), -1)

    def test_prefix_cache_cap_is_64_and_fifo_evicts(self):
        self.assertEqual(self.ph["_PREFIX_CACHE"], 64)
        PackedCopy = self.ph["PackedCopy"]
        pc = PackedCopy()
        # Wire lightweight CPU mock fields for `submit`.
        cap = 4096
        pc.members = (
            SimpleNamespace(bytes_per_count=4, _copy=lambda c: None),
            SimpleNamespace(bytes_per_count=4, _copy=lambda c: None),
        )
        pc.header_bytes = 32
        pc.host = torch.zeros(cap, dtype=torch.uint8)
        pc.device = torch.zeros(cap, dtype=torch.uint8)
        pc.header = pc.host[:32].view(torch.int64).numpy()
        pc.payload = memoryview(pc.host.numpy())
        pc.sources = (
            memoryview(np.zeros(cap, dtype=np.uint8)),
            memoryview(np.zeros(cap, dtype=np.uint8)),
        )
        pc.destinations = torch.zeros(2, dtype=torch.int64)
        pc.wide = torch.ones(2, dtype=torch.int32)

        class _NoopKernel:
            def __getitem__(self, grid):
                return lambda *a, **kw: None

        pc.prefixes = {}
        pc.kernel = _NoopKernel()
        pc.launch = pc.kernel

        # 64 distinct total sizes should ALL stay cached without eviction.
        offsets = []
        for k in range(1, 65):
            pc.submit([4 * k, 4])
            offsets.append(32 + 16 * k + 16)
        self.assertEqual(len(pc.prefixes), 64)
        self.assertEqual(list(pc.prefixes.keys()), offsets)

        # 65th distinct size evicts only the oldest entry (FIFO).
        pc.submit([4 * 65, 4])
        self.assertEqual(len(pc.prefixes), 64)
        self.assertNotIn(offsets[0], pc.prefixes)
        self.assertIn(offsets[1], pc.prefixes)

    def test_set_counts_valid_and_atomic_key_error(self):
        grp = SimpleNamespace(
            name="test_group",
            indices={"a": 0, "b": 1, "c": 2},
            counts=[None, None, None],
        )
        self.set_counts(grp, {"a": 10, "c": 30})
        self.assertEqual(grp.counts, [10, None, 30])
        with self.assertRaisesRegex(KeyError, "not members: \\['missing'\\]"):
            self.set_counts(grp, {"b": 20, "missing": 5})
        # Must remain atomic: 'b' was NOT partially updated before raising.
        self.assertEqual(grp.counts, [10, None, 30])


if __name__ == "__main__":
    unittest.main()
