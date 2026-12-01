# SPDX-License-Identifier: MIT
# ATOM_MIXED_STEP: the scheduler's row accounting for a mixed step's decode half
# must hold the rows `forward_mixed` lays out (the decode batch at its CUDA-graph
# ladder rung x (mtp_k + 1)), or the step passes max_num_batched_tokens.

from types import SimpleNamespace

import numpy as np
import pytest

from atom.model_engine.scheduler import Scheduler
from atom.utils.forward_context import ForwardMode

BUDGET = 16384
MTP_K = 3
# served c1024 / c384 ladders (recipes/mlperf_endpoints_qwen35/README.mlperf-agentic.md)
C1024_CAPS = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    72,
    80,
    88,
    96,
    104,
    112,
    120,
    128,
    136,
    144,
    152,
    160,
    168,
    176,
    184,
    192,
    224,
    256,
    320,
]
C384_CAPS = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    18,
    20,
    22,
    24,
    26,
    28,
    30,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    80,
    96,
    112,
    120,
]


def _round32(n):
    return -(-n // 32) * 32


def _scheduler(caps, max_num_seqs, running_n, enforce_eager=False):
    s = Scheduler.__new__(Scheduler)
    s.config = SimpleNamespace(capture_sizes=list(caps), enforce_eager=enforce_eager)
    s.max_num_batched_tokens = BUDGET
    s.max_num_seqs = max_num_seqs
    s.mtp_k = MTP_K
    s.spec_decode_local = True
    s.kv_connector = None
    s.running = [
        SimpleNamespace(id=1000 + i, is_partial_prefill=False) for i in range(running_n)
    ]
    s._schedule_mixed_decode = lambda exclude: (
        SimpleNamespace(
            total_tokens_num=running_n * (MTP_K + 1), total_seqs_num=running_n
        ),
        {},
    )
    return s


def _runner_decode_rows(caps, max_num_seqs, n):
    """`forward_mixed`'s nDp: the decode half's `ForwardMode.decide` running_tokens
    (independent DP rank), on the ladder `capture_cudagraph` keeps, 32-aligned."""
    max_bs = min(max_num_seqs, BUDGET // (MTP_K + 1))
    ladder = np.asarray(sorted(c for c in caps if c <= max_bs), dtype=np.int32)
    batch = SimpleNamespace(
        total_tokens_num_prefill=0,
        total_tokens_num=n * (MTP_K + 1),
        total_seqs_num=n,
        final_prefill_requests=lambda: 0,
    )
    fm = ForwardMode.decide(
        batch=batch,
        dp_size=1,
        dp_group=None,
        enforce_eager=False,
        step_needs_eager=False,
        capture_sizes=ladder,
        is_block_drafter=False,
        tbo_on=False,
        local_tbo=(False, False, 0, 0),
        max_seqlen_q=MTP_K + 1,
        running_tokens_per_dp_rank=np.zeros(1, dtype=np.int32),
    )
    return _round32(fm.running_tokens)


def test_served_c1024_crash_composition_refused():
    # 11-25 c1024 warm-up, dp3: a 15415-token prefill with 232 decoding seqs.
    # The old check charged 232 x 4 = 928 rows (15424 + 928 + 32 = 16384 <= budget);
    # the runner laid the decode half out at bs 256 -> 15424 + 1024 = 16448 rows.
    assert _runner_decode_rows(C1024_CAPS, 320, 232) == 1024
    s = _scheduler(C1024_CAPS, 320, 232)
    pf = SimpleNamespace(total_tokens_num=15415)
    s._attach_mixed_decode(pf, {})
    assert getattr(pf, "mixed_decode", None) is None
    # and the reserve leaves the prefill half <= 15328 = 16384 - 1056
    assert s._mixed_rows_reserve() == 1024 + 32


@pytest.mark.parametrize("caps,max_num_seqs", [(C1024_CAPS, 320), (C384_CAPS, 120)])
def test_attached_step_fits_budget(caps, max_num_seqs):
    for n in range(1, max_num_seqs + 1):
        runner = _runner_decode_rows(caps, max_num_seqs, n)
        s = _scheduler(caps, max_num_seqs, n)
        assert s._mixed_decode_rows(n) == runner, n
        # the largest prefill the reserve admits still attaches and fits
        p = BUDGET - s._mixed_rows_reserve()
        pf = SimpleNamespace(total_tokens_num=p)
        s._attach_mixed_decode(pf, {})
        assert getattr(pf, "mixed_decode", None) is not None, n
        assert _round32(p) + runner <= BUDGET, n
        # one 32-row tile more and it does not attach
        pf = SimpleNamespace(total_tokens_num=p + 1)
        s._attach_mixed_decode(pf, {})
        if getattr(pf, "mixed_decode", None) is not None:
            assert _round32(p + 1) + runner <= BUDGET, n


def test_eager_runs_at_scheduled_bs():
    s = _scheduler(C1024_CAPS, 320, 230, enforce_eager=True)
    assert s._mixed_decode_rows(230) == 928
