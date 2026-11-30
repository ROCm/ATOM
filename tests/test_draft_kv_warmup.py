# SPDX-License-Identifier: MIT
"""The decode-graph capture warms the drafter's target-context KV write at every captured size.

Served D (DP attention, DSpark): the write runs after each graph replay, and its first call at a new row count stalled
every DP rank for 74-280 ms (one stall per first-seen batch size). The capture now calls it at each size: once when
the write is recorded in the decode graph, twice when it runs after the replay -- the drafter records its own context
graph at a row count's second call, so a served step of that size only replays. CPU only: the runner's helpers and the
drafter's context-graph path on stand-ins.
"""

import types

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def mr():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


@pytest.fixture(scope="module")
def dspark():
    with atom_under_stubs() as load:
        yield load("atom.spec_decode.dspark_proposer")


class _Drafter:
    def __init__(self, captures_aux=True, duplicates=False):
        self._captures_aux = captures_aux
        self.draft_kv_duplicates_propose = duplicates
        self.calls = []

    def compute_draft_kv(self, positions, hidden_states, next_token_ids):
        self.calls.append((positions, hidden_states, next_token_ids))


def _runner(drafter, producer=False):
    return types.SimpleNamespace(
        drafter=drafter,
        tokenID_processor=types.SimpleNamespace(is_pd_producer=producer),
    )


def _stage(monkeypatch, mr, world_size=1, last=True):
    monkeypatch.setattr(mr, "get_pp_group", lambda: types.SimpleNamespace(world_size=world_size, is_last_rank=last))


def test_dspark_consumer_warms(mr, monkeypatch):
    _stage(monkeypatch, mr)
    assert mr.ModelRunner._draft_kv_warm_supported(_runner(_Drafter()), False)


@pytest.mark.parametrize(
    "drafter, producer, tr_hybrid",
    [
        (None, False, False),  # no drafter
        (_Drafter(captures_aux=False), False, False),  # no aux taps: compute_draft_kv returns at once
        (_Drafter(duplicates=True), False, False),  # EAGLE: the write is propose's own first step
        (_Drafter(), True, False),  # a PD producer: no decode graphs to serve
        (_Drafter(), False, True),  # TR hybrid: no whole-forward decode graph
    ],
)
def test_no_warm_where_no_decode_write(mr, monkeypatch, drafter, producer, tr_hybrid):
    _stage(monkeypatch, mr)
    assert not mr.ModelRunner._draft_kv_warm_supported(_runner(drafter, producer), tr_hybrid)


def test_no_warm_on_a_non_last_pp_stage(mr, monkeypatch):
    _stage(monkeypatch, mr, world_size=2, last=False)
    assert not mr.ModelRunner._draft_kv_warm_supported(_runner(_Drafter()), False)


@pytest.mark.parametrize("in_graph, calls", [(True, 1), (False, 2)])
def test_passes_a_size(mr, in_graph, calls):
    drafter = _Drafter()
    pos, hidden = object(), object()
    mr.ModelRunner._warm_draft_kv(_runner(drafter), pos, hidden, in_graph)
    assert drafter.calls == [(pos, hidden, None)] * calls


def test_second_pass_records_the_context_graph(dspark, monkeypatch):
    """What the warm-up's second pass relies on: at a row count's second call the drafter records the context
    graph (its first call writes eagerly through the static buffers), and the next call replays it."""
    writes = []

    class Model:
        context_kv_graphable = True

        def write_context_kv(self, aux, positions, slot_mapping=None):
            writes.append(aux.shape[0])

    class Graph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    class Capture:
        def __init__(self, graph, pool=None, capture_error_mode=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    cuda = dspark.torch.cuda
    monkeypatch.setattr(cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(cuda, "graph", Capture)
    monkeypatch.setattr(cuda, "graph_pool_handle", lambda: object())
    monkeypatch.setattr(cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("ATOM_DRAFT_CUDAGRAPH", "1")
    proposer = object.__new__(dspark.DSparkProposer)
    proposer.model = Model()
    rows = 16
    fc = types.SimpleNamespace(
        context=types.SimpleNamespace(is_prefill=False, is_dummy_run=False),
        attn_metadata=types.SimpleNamespace(slot_mapping=torch.full((64,), -1, dtype=torch.int64)),
    )
    aux = [torch.zeros(rows, 4) for _ in range(5)]
    pos = torch.zeros(rows, dtype=torch.int64)
    run = dspark.DSparkProposer._context_graph_run
    assert run(proposer, fc, aux, pos)  # the warm-up's first pass: eager, through the static buffers
    assert rows not in proposer._ctx_static["graphs"] and writes == [rows]
    assert run(proposer, fc, aux, pos)  # its second pass: records (the capture body traces the write)
    graph = proposer._ctx_static["graphs"][rows]
    assert writes == [rows, rows]
    assert run(proposer, fc, aux, pos)  # a served step of this size: a replay only, no new write
    assert writes == [rows, rows] and graph.replays == 2
