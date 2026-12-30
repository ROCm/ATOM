# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 index top-k: which selector (aiter's or the fused Triton one) a
row is dispatched to -- plain Python, so it runs in the CPU lane against the
aiter/triton stand-ins (tests/test_minimax_m3_index_topk.py needs triton)."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.models.minimax_m3.mono.gfx1250 import block_topk


@pytest.fixture(scope="module")
def m():
    """`atom.model_ops.minimax_m3.index_topk`; on a host without a usable AITER
    (the CPU job) against its stand-ins, kept for the module's tests."""
    with atom_without_aiter() as load:
        yield load("atom.model_ops.minimax_m3.index_topk")


class TestSelectorDispatch:
    """`_aiter_selector_wins`: which selector a row width is cheaper on.

    The thresholds come from measured device and host time (the table beside
    them, gfx950); what is asserted is only that they are applied as stated.
    A decode replay (and any arch without its own prefill rule) takes a width
    gate, a higher one when the call also emits. A gfx950 prefill without
    emission takes a width gate (`_AITER_MIN_PREFILL_WIDTH`); with emission it
    takes the work gate (selector rows * width above
    `compute_units * _AITER_MIN_CELLS_PER_CU`) or a row wider than
    `_AITER_MIN_WIDTH_WITH_EMIT`, so emission is not uniformly stricter there:
    a one-row emitting prefill stays on Triton up to W2048, while 16K rows at
    W320 take aiter with emission and Triton without.
    """

    @staticmethod
    def _gfx950_wins(m, width, emit, decode_max_q=0):
        return m._aiter_selector_wins(
            width,
            emit,
            arch="gfx950",
            selector_rows=1,
            compute_units=256,
            num_idx_heads=1,
            decode_max_q=decode_max_q,
        )

    def test_narrow_rows_stay_on_triton(self, m):
        # One-row prefill (decode_max_q == 0): below 512 without emission, and up
        # to W2048 with it, the call stays on Triton.
        for width in (1, 64, m._AITER_MIN_PREFILL_WIDTH - 1):
            assert not self._gfx950_wins(m, width, emit=False)
        for width in (1, 64, 768, 1024, m._AITER_MIN_WIDTH_WITH_EMIT - 1):
            assert not self._gfx950_wins(m, width, emit=True)

    def test_emission_raises_the_bar(self, m):
        # The second launch costs ~9us of host time a short eager prefill pays,
        # so a one-row emitting prefill (far below the work gate) stays on
        # Triton at every width up to W2048 that takes aiter without emission.
        assert m._AITER_MIN_PREFILL_WIDTH < m._AITER_MIN_WIDTH_WITH_EMIT
        for width in (
            m._AITER_MIN_PREFILL_WIDTH,
            m._AITER_MIN_WIDTH,
            m._AITER_MIN_WIDTH_WITH_EMIT - 1,
        ):
            assert self._gfx950_wins(m, width, emit=False)
            assert not self._gfx950_wins(m, width, emit=True)

    def test_wide_rows_take_aiter(self, m):
        # One row: wide enough takes aiter without emission. With emission one
        # row never passes the work gate, so it stays on Triton at W2048 (where
        # Triton won wall in every small-row cell) and takes aiter only past it
        # (aiter won wall in every cell measured at W4096-W16384).
        assert self._gfx950_wins(m, m._AITER_MIN_WIDTH_WITH_EMIT, emit=False)
        assert not self._gfx950_wins(m, m._AITER_MIN_WIDTH_WITH_EMIT, emit=True)
        for width in (m._AITER_MIN_WIDTH_WITH_EMIT + 1, 4096, 8192, 16384, 65536):
            assert self._gfx950_wins(m, width, emit=False)
            assert self._gfx950_wins(m, width, emit=True)

    def test_decode_keeps_the_wider_gate(self, m):
        # Decode (decode_max_q > 0) keeps the wider _AITER_MIN_WIDTH /
        # _AITER_MIN_WIDTH_WITH_EMIT gate, so the lowered prefill width stays on
        # Triton for decode.
        assert not self._gfx950_wins(
            m, m._AITER_MIN_PREFILL_WIDTH, emit=False, decode_max_q=4
        )
        assert self._gfx950_wins(m, m._AITER_MIN_WIDTH, emit=False, decode_max_q=4)
        assert not self._gfx950_wins(m, m._AITER_MIN_WIDTH, emit=True, decode_max_q=4)
        assert self._gfx950_wins(
            m, m._AITER_MIN_WIDTH_WITH_EMIT, emit=True, decode_max_q=4
        )

    @pytest.mark.parametrize(
        "rows,width,want",
        [
            # Above 256 CUs * 16K cells: aiter wins wall and device (measured).
            (8192, 640, True),
            (8192, 1024, True),
            (16384, 320, True),
            (16384, 512, True),
            (4096, 1536, True),
            # Exactly 256 * 16K cells: Triton won wall in every such cell.
            (4096, 1024, False),
            (8192, 512, False),
            (16384, 256, False),
            # Below it: Triton wins wall.
            (128, 768, False),
            (4096, 768, False),
            (16384, 192, False),
            (2048, 1536, False),
            # At W2048 few rows stay on Triton (Triton wins wall there).
            (16, 2048, False),
            (2048, 2048, False),
            (16384, 2048, True),
            # Past W2048 the width term takes aiter at any row count (aiter
            # won wall in all 24 cells, R 16..2048 x W 4096/8192/16384).
            (16, 4096, True),
            (2048, 4096, True),
            (16, 8192, True),
            (512, 8192, True),
            (16, 16384, True),
            (2048, 16384, True),
        ],
    )
    def test_emitting_prefill_uses_the_work_gate(self, m, rows, width, want):
        # Measured with 256 CUs; the work gate is per CU, so it is passed in.
        assert (
            m._aiter_selector_wins(
                width,
                emit=True,
                arch="gfx950",
                selector_rows=rows,
                compute_units=256,
                num_idx_heads=1,
                decode_max_q=0,
            )
            is want
        )

    def test_the_work_gate_scales_with_compute_units(self, m):
        # 8K rows x W640 is ~5.2M cells: past 256 CUs' bar, short of 512 CUs'.
        kw = {
            "emit": True,
            "arch": "gfx950",
            "selector_rows": 8192,
            "decode_max_q": 0,
            "num_idx_heads": 1,
        }
        assert m._aiter_selector_wins(640, compute_units=256, **kw)
        assert not m._aiter_selector_wins(640, compute_units=512, **kw)

    def test_the_work_gate_is_gfx950_prefill_only(self, m):
        # A large emitting chunk below W2048: aiter on gfx950 prefill only;
        # gfx942 prefill and gfx950 decode keep the width gate.
        kw = {"selector_rows": 16384, "compute_units": 256, "num_idx_heads": 1}
        assert m._aiter_selector_wins(1024, True, arch="gfx950", decode_max_q=0, **kw)
        assert not m._aiter_selector_wins(
            1024, True, arch="gfx942", decode_max_q=0, **kw
        )
        assert not m._aiter_selector_wins(
            1024, True, arch="gfx950", decode_max_q=4, **kw
        )

    def test_prefill_gate_is_gfx950_only(self, m):
        # The 512 prefill gate is measured on gfx950; a non-gfx950, non-gfx1250
        # arch keeps the wider decode gate for prefill.
        assert not m._aiter_selector_wins(
            m._AITER_MIN_PREFILL_WIDTH,
            False,
            arch="gfx942",
            selector_rows=1,
            compute_units=256,
            num_idx_heads=1,
            decode_max_q=0,
        )
        # It still crosses at gfx942's (wider) decode gate.
        assert m._aiter_selector_wins(
            m._AITER_MIN_WIDTH,
            False,
            arch="gfx942",
            selector_rows=1,
            compute_units=256,
            num_idx_heads=1,
            decode_max_q=0,
        )

    @pytest.mark.parametrize(
        "width,selector_rows,want",
        [
            (511, 65536, False),
            (512, 8191, False),
            (512, 8192, True),
            (1895, 4104, True),
        ],
    )
    def test_gfx1250_uses_work_per_cu(self, m, width, selector_rows, want):
        assert (
            m._aiter_selector_wins(
                width,
                emit=True,
                arch="gfx1250",
                selector_rows=selector_rows,
                compute_units=256,
                num_idx_heads=1,
            )
            == want
        )

    @pytest.mark.parametrize(
        "width,emit,want",
        [
            (1023, False, False),
            (1024, False, True),
            (2047, True, False),
            (2048, True, True),
        ],
    )
    def test_gfx1250_decode_uses_width_only_gate(self, m, width, emit, want):
        assert (
            m._aiter_selector_wins(
                width,
                emit=emit,
                arch="gfx1250",
                selector_rows=65536,
                compute_units=256,
                num_idx_heads=1,
                decode_max_q=4,
            )
            is want
        )


class TestHeadCountRouting:
    """gfx950 prefill with 4 index heads per rank (TP1) follows #4100's rule:
    aiter from 160 blocks once the call has >= 4096 rows, else the width-only
    gate. Other head counts (1 per rank at TP4, where this PR measured) follow
    the gate above."""

    @staticmethod
    def _wins(m, width, rows, heads, emit=True, decode_max_q=0):
        return m._aiter_selector_wins(
            width,
            emit,
            arch="gfx950",
            selector_rows=rows,
            compute_units=256,
            num_idx_heads=heads,
            decode_max_q=decode_max_q,
        )

    @pytest.mark.parametrize(
        "width,rows,heads,decode_max_q,want",
        [
            (159, 32768, 4, 0, False),
            (160, 32768, 4, 0, True),
            (160, 4095, 4, 0, False),
            (160, 32768, 4, 4, False),  # decode keeps the width-only gate
            (256, 4096, 4, 0, True),  # TP1: aiter, though the work gate says Triton
        ],
    )
    def test_four_heads_take_the_4100_rule(
        self, m, width, rows, heads, decode_max_q, want
    ):
        assert self._wins(m, width, rows, heads, decode_max_q=decode_max_q) is want

    def test_the_same_call_with_one_head_uses_the_work_gate(self, m):
        # 4096 rows x W256 is ~1M cells, below 256 CUs x 16K: Triton at 1 head
        # per rank, aiter at 4.
        assert not self._wins(m, 256, 4096, 1)
        assert self._wins(m, 256, 4096, 4)

    def test_four_heads_below_the_rule_keep_the_width_gate(self, m):
        # Below 4096 rows the 4-head case keeps main's width-only gate, not this
        # PR's 512 prefill gate or work gate.
        assert not self._wins(m, 512, 4095, 4, emit=False)
        assert self._wins(m, m._AITER_MIN_WIDTH, 4095, 4, emit=False)
        assert not self._wins(m, 2047, 4095, 4, emit=True)
        assert self._wins(m, 2048, 4095, 4, emit=True)


class TestOneWaveSelector:
    """ATOM_MINIMAX_M3_FLY_BLOCK_TOPK: which calls the one-wave-a-row selector takes, and
    whose choice it keeps where equal scores meet at the 16th place. It and the
    selectors it stands in for are stand-ins here; the tensors are the CPU's."""

    HEADS, QUERIES, BLOCKS = 4, 6, 40

    @pytest.fixture
    def fly(self, m, monkeypatch):
        """The selector, switched on: records its calls."""
        calls = []

        def select(*args, by_chunk=False):
            calls.append((args, by_chunk))
            return True

        selector = SimpleNamespace(
            MIN_ROWS=self.HEADS * self.QUERIES,
            MAX_BLOCKS=64,
            BlockTable=lambda *args, **kw: "table",
            writes_table=lambda table, rows, width: True,
            block_topk=select,
            calls=calls,
        )
        monkeypatch.setattr(m, "_fly_block_topk", lambda topk: selector)
        monkeypatch.setattr(m, "get_gfx_runtime", lambda: "gfx1250")
        monkeypatch.setattr(m, "_compute_units", lambda device_index: 256)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        return selector

    def _launch(
        self,
        m,
        monkeypatch,
        *,
        wins=True,
        serves=True,
        queries=QUERIES,
        decode=0,
        asked=None,
        **kw,
    ):
        """One `_launch_select`; how often aiter's per-row selector ran. ``asked``: what `_aiter_selector_wins` got."""
        ran, asked = [], [] if asked is None else asked
        monkeypatch.setattr(
            m, "_aiter_selector_wins", lambda *args, **kw: asked.append(kw) or wins
        )
        monkeypatch.setattr(m, "_aiter_serves", lambda *args: serves)
        monkeypatch.setattr(
            m, "_select_with_aiter", lambda *args: ran.append(1) or True
        )
        monkeypatch.setattr(
            m, "_launch_sparse_block_table_emit", lambda *args, **kw: None
        )
        m._launch_select(
            torch.zeros(self.HEADS, queries, self.BLOCKS),
            torch.zeros(self.HEADS, queries, 16, dtype=torch.int32),
            torch.tensor([0, queries]),
            torch.tensor([0]),
            1,
            16,
            0,
            1,
            torch.zeros(1, self.BLOCKS, dtype=torch.int32),
            (None, None, self.BLOCKS, 16),
            self.HEADS,
            rows_per_req=queries,
            decode_max_q=decode,
            block_size_k=128,
            num_warps=1,
            emit=True,
            block_page_stride=1,
            n_valid_column_per_row=torch.zeros(self.HEADS * queries, dtype=torch.int32),
            pages_per_block=1,
            **kw,
        )
        return len(ran)

    @pytest.mark.parametrize(
        "wins, serves, later_ties, by_chunk",
        [
            (True, True, False, True),  # in place of aiter's per-row selector
            (False, True, False, False),  # of the Triton selector: the later block
            (True, False, False, False),  # aiter declines: the Triton selector again
            (True, True, True, False),  # of aiter's fused op: the later block
        ],
    )
    def test_keeps_the_choice_of_the_selector_it_replaces(
        self, m, monkeypatch, fly, wins, serves, later_ties, by_chunk
    ):
        case = {"wins": wins, "serves": serves, "later_ties": later_ties}
        assert self._launch(m, monkeypatch, **case) == 0
        ((args, chunks),) = fly.calls
        assert chunks is by_chunk
        scores, lens, ids, init, local, table = args
        assert scores.shape == (24, 40) and ids.shape == (24, 16) and len(lens) == 24
        assert (init, local, table) == (0, 1, "table")

    def test_a_short_prefill_and_a_decode_keep_aiters(self, m, monkeypatch, fly):
        assert self._launch(m, monkeypatch, queries=self.QUERIES - 1) == 1
        assert self._launch(m, monkeypatch, decode=1) == 1
        assert not fly.calls

    @pytest.mark.parametrize(
        "queries, step_rows, one_wave",
        [
            (QUERIES - 1, "0", False),  # its own bound: QUERIES
            (QUERIES - 1, str(QUERIES - 1), True),
            (QUERIES - 2, str(QUERIES - 1), False),
            (QUERIES, "100", True),  # never a higher bound than its own
        ],
    )
    def test_the_rows_of_the_step_switch(
        self, m, monkeypatch, fly, queries, step_rows, one_wave
    ):
        monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", step_rows)
        assert self._launch(m, monkeypatch, queries=queries) == (not one_wave)
        assert len(fly.calls) == one_wave
        assert self._launch(m, monkeypatch, queries=queries, decode=1) == 1

    def _stands_in(self, m, monkeypatch, blocks, queries):
        """Whether the scorer + this selector run where aiter prefers its fused op."""
        op = ModuleType("aiter.ops.flydsl.index_score_prefill")
        op.index_topk_prefill_nvfp4 = lambda *args, **kw: None
        op.index_topk_prefill_nvfp4_supported = lambda *args: True
        op.index_topk_prefill_nvfp4_preferred = lambda *args: True
        op.index_topk_prefill_chunk_blocks = lambda *args: 32
        monkeypatch.setitem(sys.modules, op.__name__, op)
        monkeypatch.setenv("ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL", "1")
        monkeypatch.setenv("ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL_OPTS", "")
        monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS", "1")
        starts, idx_q = torch.tensor([0, queries]), torch.zeros(queries, self.HEADS, 8)
        fused, chunk = m._flydsl_prefill_topk(
            idx_q,
            None,
            "scale",
            None,
            starts,
            None,
            None,
            1.0,
            queries,
            16,
            blocks,
            True,
        )
        assert chunk == (0 if fused is None else 32)
        return fused is None

    @pytest.mark.parametrize(
        "blocks, queries, stands_in",
        [(64, QUERIES, True), (65, QUERIES, False), (64, QUERIES - 1, False)],
    )
    def test_stands_in_for_the_fused_op(
        self, m, monkeypatch, fly, blocks, queries, stands_in
    ):
        assert self._stands_in(m, monkeypatch, blocks, queries) is stands_in

    @pytest.mark.parametrize(
        "blocks, queries, stands_in",
        [
            (4097, 2048, True),
            (8192, 32768, True),  # 1M tokens, the model's longest context
            (8193, 32768, False),
            (8192, 2047, False),
        ],
    )
    def test_its_own_bounds(self, m, monkeypatch, fly, blocks, queries, stands_in):
        fly.MAX_BLOCKS, fly.MIN_ROWS = block_topk.MAX_BLOCKS, block_topk.MIN_ROWS
        assert self._stands_in(m, monkeypatch, blocks, queries) is stands_in

    def test_some_rows_of_a_step_are_selected_as_all_of_them(self, m, monkeypatch, fly):
        """`step_rows`: both launches that settle ties are picked for the whole step."""
        op, asked, idx_q = ModuleType("aiter.ops.flydsl.index_score_prefill"), [], None
        op.index_topk_prefill_nvfp4 = op.index_topk_prefill_chunk_blocks = None
        op.index_topk_prefill_nvfp4_supported = lambda q, *args: q is idx_q
        op.index_topk_prefill_nvfp4_preferred = lambda q, blocks: q.shape[0] >= 100
        monkeypatch.setitem(sys.modules, op.__name__, op)
        monkeypatch.setenv("ATOM_M3_INDEX_TOPK_FLYDSL_PREFILL", "1")
        monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_MIN_ROWS", "1")
        idx_q = torch.zeros(self.QUERIES, self.HEADS, 8)
        args = (idx_q, None, "scale", *[None] * 4, 1.0, self.QUERIES, 16, 64, True)
        assert m._flydsl_prefill_topk(*args) is None
        assert m._flydsl_prefill_topk(*args, 99) is None
        assert m._flydsl_prefill_topk(*args, 100) == (None, 0)

        for step, rows in ((None, self.QUERIES), (100, 100)):
            self._launch(m, monkeypatch, asked=asked, step_rows=step)
            assert asked.pop()["selector_rows"] == self.HEADS * rows

    @pytest.mark.parametrize("fused, later_ties", [((None, 0), True), (None, False)])
    @pytest.mark.parametrize("step_rows", [None, 100])
    def test_the_caller_says_when_it_is_in_the_fused_ops_place(
        self, m, monkeypatch, fly, fused, later_ties, step_rows
    ):
        seen, rows, page = [], self.QUERIES, 128
        monkeypatch.setattr(m.triton, "cdiv", lambda a, b: -(-a // b))
        monkeypatch.setattr(m, "_prefill_topk_block_size_k", lambda *args: 256)
        monkeypatch.setattr(
            m, "_flydsl_prefill_topk", lambda *args: seen.append(args[-1]) or fused
        )
        monkeypatch.setattr(
            m, "_flydsl_prefill_scorer", lambda *args: lambda *args, **kw: None
        )
        monkeypatch.setattr(
            m,
            "_launch_select",
            lambda *args, **kw: seen.extend((kw["later_ties"], kw["step_rows"])),
        )
        m.minimax_m3_index_topk(
            torch.zeros(rows, self.HEADS, 128, dtype=torch.bfloat16),
            torch.zeros(2, page, 64, dtype=torch.uint8),
            torch.arange(2, dtype=torch.int32).view(1, 2),
            torch.tensor([0, rows], dtype=torch.int32),
            torch.tensor([page + rows], dtype=torch.int32),
            torch.tensor([page], dtype=torch.int32),
            rows,
            page + rows,
            16,
            0,
            1,
            self.HEADS,
            1.0,
            emit_sparse_block_table=True,
            index_kv_scale=torch.zeros(2, page, 8, dtype=torch.uint8),
            pages_per_block=1,
            step_rows=step_rows,
        )
        assert seen == [step_rows, later_ties, step_rows]


@pytest.mark.parametrize(
    "longest, rows, step_rows, takes",
    [
        (2048, 2048, None, True),  # the longest request's rows, as before the switch
        (2047, 16376, None, False),
        (2047, 16376, "0", False),
        (2048, 2048, "4096", True),
        (18, 128, "128", True),  # the rows of the whole step
        (127, 127, "128", False),
    ],
)
def test_the_scorer_counts_the_longest_request_or_the_step(
    m, monkeypatch, longest, rows, step_rows, takes
):
    """`ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS`. aiter's fused scorer + top-16 keeps to the
    longest request: it settles equal scores another way than the launches a short
    step has without the switch."""
    op, asked = ModuleType("aiter.ops.flydsl.index_score_prefill"), []
    op.index_score_prefill_nvfp4 = "the scorer"
    op.index_score_prefill_nvfp4_supported = lambda *args: True
    op.index_topk_prefill_nvfp4 = op.index_topk_prefill_chunk_blocks = None
    op.index_topk_prefill_nvfp4_supported = lambda *args: asked.append(1)
    op.index_topk_prefill_nvfp4_preferred = lambda *args: True
    monkeypatch.setitem(sys.modules, op.__name__, op)
    for name in (
        "SCORE_FLYDSL_PREFILL",
        "SCORE_FLYDSL_MIN_ROWS",
        "TOPK_FLYDSL_PREFILL",
    ):
        monkeypatch.delenv(f"ATOM_M3_INDEX_{name}", raising=False)
    if step_rows is None:
        monkeypatch.delenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", raising=False)
    else:
        monkeypatch.setenv("ATOM_M3_INDEX_SCORE_FLYDSL_STEP_ROWS", step_rows)
    idx_q = torch.zeros(rows, 1, 8)
    args = (idx_q, None, "scale", None, None, None, None, None, 1.0, longest)
    assert m._flydsl_prefill_scorer(*args) == ("the scorer" if takes else None)
    fused = (idx_q, None, "scale", None, None, None, None, 1.0, longest, 16, 4000, True)
    assert m._flydsl_prefill_topk(*fused) is None
    assert len(asked) == (longest >= 2048)
