# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 index top-k: which selector (aiter's or the fused Triton one) a
row is dispatched to -- plain Python, so it runs in the CPU lane against the
aiter/triton stand-ins (tests/test_minimax_m3_index_topk.py needs triton)."""

import pytest
from aiter_stub import atom_without_aiter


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
        }
        assert m._aiter_selector_wins(640, compute_units=256, **kw)
        assert not m._aiter_selector_wins(640, compute_units=512, **kw)

    def test_the_work_gate_is_gfx950_prefill_only(self, m):
        # A large emitting chunk below W2048: aiter on gfx950 prefill only;
        # gfx942 prefill and gfx950 decode keep the width gate.
        kw = {"selector_rows": 16384, "compute_units": 256}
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
            decode_max_q=0,
        )
        # It still crosses at gfx942's (wider) decode gate.
        assert m._aiter_selector_wins(
            m._AITER_MIN_WIDTH,
            False,
            arch="gfx942",
            selector_rows=1,
            compute_units=256,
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
                decode_max_q=4,
            )
            is want
        )


class TestOneRuleForEveryHeadCount:
    """gfx950 prefill: one rows * width rule for every TP size. Selector rows
    count every index head of the rank (tokens * heads), so #3788's table
    (1 head per rank) and #4100's 4-head (TP1) cells fall under the same gate,
    and each measured cell goes to its wall-time winner."""

    @staticmethod
    def _wins(m, width, rows, emit=True, decode_max_q=0):
        return m._aiter_selector_wins(
            width,
            emit,
            arch="gfx950",
            selector_rows=rows,
            compute_units=256,
            decode_max_q=decode_max_q,
        )

    @pytest.mark.parametrize(
        "width,rows,emit,want,cell",
        [
            # #3788, emitting, exactly 4.19M cells: Triton won on wall.
            (1024, 4096, True, False, "3788 R=4K W1024 31.5/24.2"),
            (512, 8192, True, False, "3788 R=8K W512 30.7/22.9"),
            # #3788, emitting, above the work: aiter won on wall.
            (640, 8192, True, True, "3788 R=8K W640 30.9/40.2"),
            (512, 16384, True, True, "3788 R=16K W512 30.5/43.4"),
            # #4100, TP1 (4 heads) at 8192 tokens = 32768 selector rows:
            # aiter from 160 blocks, Triton below ~136.
            (160, 32768, True, True, "4100 W160"),
            (128, 32768, True, False, "4100 below ~136"),
            # #3788, few rows: without emission aiter from W512; with it Triton
            # up to W2048 (any head count).
            (512, 2048, False, True, "3788 short W512 no emit"),
            (2048, 2048, True, False, "3788 R=2048 W2048 emit"),
        ],
    )
    def test_measured_cells_take_their_wall_winner(
        self, m, width, rows, emit, want, cell
    ):
        assert self._wins(m, width, rows, emit) is want, cell

    def test_decode_keeps_the_width_gate(self, m):
        assert not self._wins(m, 160, 32768, decode_max_q=4)
        assert self._wins(m, m._AITER_MIN_WIDTH_WITH_EMIT, 32768, decode_max_q=4)

    def test_no_head_count_rule_is_left(self, m):
        assert not hasattr(m, "_GFX950_PREFILL_AITER_IDX_HEADS")
