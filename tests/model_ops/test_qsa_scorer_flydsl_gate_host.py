# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU-lane regressions for ATOM's QSA FlyDSL scorer gate and public wiring.

Exercises `qsa_paged_mqa_logits` and `qsa_select_paged_tokens` under
`atom_without_aiter` with real CPU tensors (>256 rows) and recorded native /
AITER call boundaries so removing the capability gate or corrupting forwarded
arguments fails the always-on CPU suite.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def qsa_mod():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.qwen4_exp.ops.qsa")


@pytest.fixture(autouse=True)
def _triton_math(qsa_mod, monkeypatch):
    monkeypatch.setattr(qsa_mod.triton, "cdiv", lambda a, b: (a + b - 1) // b)
    monkeypatch.setattr(
        qsa_mod.triton, "next_power_of_2", lambda n: 1 << max(n - 1, 0).bit_length()
    )


class _KernelSpy:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _inputs(rows=257, heads=4, head_dim=128, page_size=16, *, strided_table=False):
    q = torch.empty(rows, heads, head_dim, dtype=torch.bfloat16)
    cache = torch.empty(8, page_size, 1, head_dim, dtype=torch.bfloat16)
    table = torch.zeros(2, 4, dtype=torch.int32)
    if strided_table:
        table = torch.zeros(2, 8, dtype=torch.int32)[:, ::2]
    requests = torch.zeros(rows, dtype=torch.int32)
    positions = torch.arange(rows, dtype=torch.int32)
    contexts = torch.full((2,), rows, dtype=torch.int32)
    row_starts = torch.zeros(rows, dtype=torch.int32)
    return q, cache, table, requests, positions, contexts, row_starts


def test_standalone_capability_rejection_stays_in_atom_native_scorer(
    qsa_mod, monkeypatch
):
    q, cache, table, requests, positions, contexts, row_starts = _inputs()
    queries = []
    mfma = _KernelSpy()
    stacked = _KernelSpy()

    def supports_flydsl(*args):
        queries.append(args)
        return False

    def unexpected_aiter(*args, **kwargs):
        raise AssertionError("rejected geometry must not reach AITER's scorer")

    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits_supports_flydsl",
        supports_flydsl,
        raising=False,
    )
    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits",
        unexpected_aiter,
        raising=False,
    )
    monkeypatch.setattr(qsa_mod, "_scorer_mfma", mfma)
    monkeypatch.setattr(qsa_mod, "_scorer_stacked", stacked)

    logits, visible = qsa_mod.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        compress_ratio=4,
        score_divisor=7.5,
        max_columns=53,
        row_starts=row_starts,
        allow_flydsl=True,
    )

    assert len(queries) == 1
    assert queries[0] == (q, cache, table, 4)
    assert stacked.calls == []
    assert len(mfma.calls) == 1
    _, args, kwargs = mfma.calls[0]
    assert args[7] is visible
    assert args[8] is row_starts
    assert args[9] is logits
    assert args[18] == 257 and args[19] == 53
    assert args[22] == pytest.approx(7.5)
    assert kwargs["COMPRESS_RATIO"] == 4
    assert logits.shape == (257, 53) and visible.shape == (257,)


def test_standalone_capability_acceptance_forwards_public_arguments(
    qsa_mod, monkeypatch
):
    q, cache, table, requests, positions, contexts, row_starts = _inputs()
    expected_out = (
        torch.empty(257, 53, dtype=torch.float32),
        torch.empty(257, dtype=torch.int32),
    )
    aiter_calls = []
    mfma = _KernelSpy()
    empty_calls = []
    real_empty = torch.empty

    def track_empty(*args, **kwargs):
        empty_calls.append(args)
        return real_empty(*args, **kwargs)

    def fake_aiter(*args, **kwargs):
        aiter_calls.append((args, kwargs))
        return expected_out

    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits_supports_flydsl",
        lambda *args: True,
        raising=False,
    )
    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits",
        fake_aiter,
        raising=False,
    )
    monkeypatch.setattr(qsa_mod, "_scorer_mfma", mfma)
    monkeypatch.setattr(qsa_mod.torch, "empty", track_empty)

    logits, visible = qsa_mod.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        compress_ratio=4,
        score_divisor=7.5,
        max_columns=53,
        row_starts=row_starts,
        allow_flydsl=True,
    )

    assert logits is expected_out[0] and visible is expected_out[1]
    assert mfma.calls == []
    # Standalone AITER handoff must return before allocating native outputs.
    assert empty_calls == []
    assert len(aiter_calls) == 1
    args, kwargs = aiter_calls[0]
    assert args == (q, cache, table, requests, positions, contexts)
    assert kwargs == {
        "compress_ratio": 4,
        "score_divisor": 7.5,
        "max_columns": 53,
        "row_starts": row_starts,
        "allow_flydsl": True,
    }


def test_bound_scorer_skips_capability_query_and_forwards_exact_outputs(
    qsa_mod, monkeypatch
):
    q, cache, table, requests, positions, contexts, row_starts = _inputs()
    mfma = _KernelSpy()
    bound_calls = []

    class _BoundScorer:
        def __init__(self):
            self.cache = cache
            self.compress_ratio = 4

        def __call__(self, *args):
            bound_calls.append(args)
            return True

    def unexpected(*args, **kwargs):
        raise AssertionError("bound scorer path must not invoke standalone AITER APIs")

    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits_supports_flydsl",
        unexpected,
        raising=False,
    )
    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits",
        unexpected,
        raising=False,
    )
    monkeypatch.setattr(qsa_mod, "_scorer_mfma", mfma)

    logits, visible = qsa_mod.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        compress_ratio=4,
        score_divisor=7.5,
        max_columns=53,
        row_starts=row_starts,
        allow_flydsl=True,
        flydsl_scorer=_BoundScorer(),
    )

    assert mfma.calls == []
    assert len(bound_calls) == 1
    call = bound_calls[0]
    assert call[:5] == (q, table, requests, positions, contexts)
    assert call[5] == pytest.approx(7.5)
    assert call[6] is logits and call[7] is visible and call[8] is row_starts
    assert logits.shape == (257, 53) and visible.shape == (257,)


@pytest.mark.parametrize("reason", ["rejected", "wrong-cache", "wrong-ratio"])
def test_bound_scorer_rejection_or_mismatch_falls_back_to_atom_native(
    qsa_mod, monkeypatch, reason
):
    q, cache, table, requests, positions, contexts, row_starts = _inputs()
    mfma = _KernelSpy()
    bound_calls = []

    class _BoundScorer:
        def __init__(self):
            self.cache = cache.clone() if reason == "wrong-cache" else cache
            self.compress_ratio = 2 if reason == "wrong-ratio" else 4

        def __call__(self, *args):
            bound_calls.append(args)
            return False

    def unexpected(*args, **kwargs):
        raise AssertionError("bound fallback must stay in ATOM native scorer")

    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits_supports_flydsl",
        unexpected,
        raising=False,
    )
    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits",
        unexpected,
        raising=False,
    )
    monkeypatch.setattr(qsa_mod, "_scorer_mfma", mfma)

    qsa_mod.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        compress_ratio=4,
        score_divisor=7.5,
        max_columns=53,
        row_starts=row_starts,
        allow_flydsl=True,
        flydsl_scorer=_BoundScorer(),
    )

    assert len(bound_calls) == (1 if reason == "rejected" else 0)
    assert len(mfma.calls) == 1


@pytest.mark.parametrize(
    "case", ["allow-false", "rows-256", "fp8-cache", "strided-table"]
)
def test_non_eligible_calls_never_touch_aiter_or_bound_scorer(
    qsa_mod, monkeypatch, case
):
    rows = 256 if case == "rows-256" else 257
    q, cache, table, requests, positions, contexts, row_starts = _inputs(
        rows=rows, strided_table=(case == "strided-table")
    )
    k_scale = None
    if case == "fp8-cache":
        cache = torch.empty(cache.shape, dtype=qsa_mod.FP8_DTYPE)
        k_scale = torch.ones(cache.shape[:3], dtype=torch.float32)

    class _ForbiddenBound:
        def __init__(self):
            self.cache = cache
            self.compress_ratio = 4

        def __call__(self, *args):
            raise AssertionError("ineligible call must not invoke bound scorer")

    def unexpected(*args, **kwargs):
        raise AssertionError("ineligible call must not touch AITER scorer APIs")

    mfma = _KernelSpy()
    stacked = _KernelSpy()
    generic = _KernelSpy()
    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits_supports_flydsl",
        unexpected,
        raising=False,
    )
    monkeypatch.setattr(
        qsa_mod.aiter_qsa,
        "qsa_paged_mqa_logits",
        unexpected,
        raising=False,
    )
    monkeypatch.setattr(qsa_mod, "_scorer_mfma", mfma)
    monkeypatch.setattr(qsa_mod, "_scorer_stacked", stacked)
    monkeypatch.setattr(qsa_mod, "_qsa_paged_mqa_logits_kernel", generic)
    monkeypatch.setattr(qsa_mod, "get_cu_num", lambda: 80)

    qsa_mod.qsa_paged_mqa_logits(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        compress_ratio=4,
        score_divisor=7.5,
        max_columns=53,
        row_starts=row_starts,
        allow_flydsl=(case != "allow-false"),
        compressed_k_scale=k_scale,
        flydsl_scorer=_ForbiddenBound(),
    )

    if case == "rows-256":
        assert len(stacked.calls) == 1
    elif case == "strided-table":
        assert len(generic.calls) == 1
    else:
        assert len(mfma.calls) == 1


def test_select_paged_tokens_forwards_bound_scorer_to_logits(qsa_mod, monkeypatch):
    q, cache, table, requests, positions, contexts, _ = _inputs()
    sentinel = SimpleNamespace(cache=cache, compress_ratio=4)
    seen = []

    def fake_logits(*args, **kwargs):
        seen.append(kwargs)
        rows = args[0].shape[0]
        cols = kwargs["max_columns"]
        return (
            torch.zeros(rows, cols, dtype=torch.float32),
            torch.full((rows,), cols, dtype=torch.int32),
        )

    monkeypatch.setattr(qsa_mod, "qsa_paged_mqa_logits", fake_logits)
    monkeypatch.setattr(qsa_mod, "top_k_per_row_prefill", lambda *a, **kw: None)
    monkeypatch.setattr(
        qsa_mod,
        "qsa_expand_block_indices",
        lambda groups, *a, **kw: torch.zeros(
            groups.shape[0], kw["output_width"], dtype=torch.int32
        ),
    )

    qsa_mod.qsa_select_paged_tokens(
        q,
        cache,
        table,
        requests,
        positions,
        contexts,
        token_topk=64,
        compress_ratio=4,
        allow_flydsl=True,
        flydsl_scorer=sentinel,
    )

    assert len(seen) == 1
    assert seen[0]["allow_flydsl"] is True
    assert seen[0]["flydsl_scorer"] is sentinel
