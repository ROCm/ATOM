# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_M3_QKV_SCORE: which decode steps run their QKV chain and index scores as the
extension's one launch, with which arguments, and that every other step's launches stay
(CPU; the stand-ins of test_minimax_m3_aq_local_rows.py)."""

import types

import pytest
import torch
from test_minimax_m3_aq_local_reqs import hook4  # noqa: F401
from test_minimax_m3_aq_local_rows import (
    HD,
    MAX_SEQ,
    NIQ,
    NQ,
    QL,
    RANK,
    _impl,
    _pinned_positional,
    _shape,
    _step,
    am,
)

from atom.model_ops.minimax_m3 import indexer_cp_qkv_score as cqs

ARMED = (
    "ATOM_M3_QKV_SCORE armed: decode graphs run the QKV chain and the index scores in "
    "one launch (first: %d rows)"
)
DECLINED = "ATOM_M3_QKV_SCORE declined, the chain and the scorer stay: "
LEAST, MOST = 8, 128  # the rows the extension takes


class _Extension:
    """The extension's module (``minimax_m3.gfx1250.qkv_score``): it logs what it gets."""

    def __init__(self):
        self.asked, self.launched, self.waits = [], [], 0

    def qkv_score_supported(self, *operands, **step):
        self.asked.append((operands, step))
        rows = operands[0].shape[0]
        if not LEAST <= rows <= MOST:
            return f"{rows} rows, it takes {LEAST} to {MOST}"
        return None

    def qkv_score(self, *operands, **step):
        self.launched.append((operands, step))

    def waits_given_up(self):
        return self.waits


@pytest.fixture
def wide(hook4, monkeypatch):  # noqa: F811
    """``install(...)`` -> (the launch's stand-in, the AQ's, the chain's, the log lines)."""

    def install(on=True, aq=False, there=True, graph=True):
        aq_ext, chain = hook4(local_reqs=0, aq=aq)
        ext, lines = _Extension(), []

        def load(name):
            if name != "minimax_m3.gfx1250.qkv_score":
                return aq_ext
            if not there:
                raise ImportError(f"no extension provides {name!r}")
            return ext

        monkeypatch.setattr(am.ext_kernels, "load", load)
        monkeypatch.setattr(cqs.ext_kernels, "load", load)
        context = types.SimpleNamespace(in_hipgraph=graph)
        monkeypatch.setattr(cqs, "get_forward_context", lambda: context)
        for envs in (am.envs, cqs.envs):
            monkeypatch.setattr(envs, "ATOM_M3_QKV_SCORE", on, raising=False)
            monkeypatch.setattr(envs, "ATOM_M3_CP_SCORE_FLYDSL", True, raising=False)
        monkeypatch.setattr(cqs, "_logged", set())
        monkeypatch.setattr(cqs, "_polled", {"calls": 0, "seen": 0})
        for level in ("info", "error"):
            monkeypatch.setattr(
                cqs.logger, level, lambda msg, *args: lines.append(msg % args)
            )
        return ext, aq_ext, chain, lines

    return install


@pytest.mark.parametrize("batch", range(LEAST // QL, MOST // QL + 1))
def test_a_decode_graph_takes_the_launch(wide, batch):
    ext, _, chain, lines = wide()
    impl, md = _impl(batch=batch, local=False)
    for _ in range(3):  # layers: one log line
        x, out = _step(impl, batch * QL)
    assert chain.launched == [] and len(ext.launched) == 3
    args, kw = ext.launched[-1]
    _pinned_positional(impl, x, out, args)
    # asked about exactly what it launches
    assert ext.asked[-1][0] == args
    scores = kw.pop("scores")
    assert kw.pop("sm_scale") == HD**-0.5
    assert kw == ext.asked[-1][1]
    assert kw == {
        "num_index_heads": NIQ,
        "block_table": md.block_table,
        "seq_lens": md.seq_lens,
        "max_seq_len": MAX_SEQ,
        "rank": RANK,
        "world": NIQ,
        "max_query_len": QL,
    }
    assert _shape(scores) == ((NIQ, batch * QL, MAX_SEQ // 128 // NIQ), torch.float32)
    # what `_cp_index_topk_decode` matches and takes: the scores, no selection
    assert impl._aq1_scores[:3] == (
        out[1].data_ptr(),
        md.block_table.data_ptr(),
        md.seq_lens.data_ptr(),
    )
    assert impl._aq1_scores[3] is scores and impl._aq1_scores[4:] == (None, False)
    assert lines == [ARMED % (batch * QL)]


@pytest.mark.parametrize("batch, local", [(1, False), (8, False), (8, True)])
def test_off_it_is_not_asked(wide, batch, local):
    ext, _, chain, lines = wide(on=False)
    impl, _ = _impl(batch=batch, local=local)
    impl._sparse_metadata = None  # not read with every switch off
    _step(impl, batch * QL)
    assert ext.asked == ext.launched == [] and lines == []
    assert chain.launched == [(batch * QL, NQ * HD)] and impl._aq1_scores is None


def _declines(wide, why, batch=8, local=False, change=None, **install):
    ext, _, chain, lines = wide(**install)
    impl, md = _impl(batch=batch, local=local)
    if change is not None:
        change(impl, md)
    for _ in range(2):
        _step(impl, batch * QL)
    assert ext.launched == [] and chain.launched == [(batch * QL, NQ * HD)] * 2
    assert impl._aq1_scores is None
    assert lines == [DECLINED + why]


def test_every_other_step_keeps_the_chain(wide):
    def mixed(impl, md):
        both = types.SimpleNamespace(decode=md, prefill=object())
        impl._sparse_metadata = lambda ctx: both

    def prefill(impl, md):
        impl._sparse_metadata = lambda ctx: types.SimpleNamespace(decode=None)

    def sharded(impl, md):
        md.index_block_table = torch.zeros(8, 4, dtype=torch.int32)

    own = "a step that scores its own index head only"
    _declines(wide, "an eager step", graph=False)
    _declines(wide, "not a decode step", change=mixed)
    _declines(wide, "not a decode step", change=prefill)
    _declines(wide, own, local=True)
    _declines(wide, own, change=lambda i, md: setattr(i, "indexer_cp_group", None))
    _declines(wide, "a sharded index cache", change=sharded)
    more = MOST // QL + 1
    _declines(wide, f"{more * QL} rows, it takes {LEAST} to {MOST}", batch=more)


@pytest.mark.parametrize("batch", [LEAST // QL, 8])
@pytest.mark.parametrize("error", [ImportError, AttributeError])
def test_what_the_switch_asks_for_must_be_there(wide, error, batch):
    """No extension (ImportError), or one whose check does not find the aiter it is
    written for: the warm-up ends with that error, not with today's launches. A step
    ATOM itself turns away never asks."""
    ext, _, chain, lines = wide(there=error is not ImportError)

    def check(*operands, **step):
        raise error("another aiter")

    ext.qkv_score_supported = check
    local, _ = _impl(batch=8, local=True)
    _step(local, 8 * QL)
    assert len(chain.launched) == len(lines) == 1
    impl, _ = _impl(batch=batch, local=False)
    with pytest.raises(error):
        _step(impl, batch * QL)
    assert len(chain.launched) == len(lines) == 1 and ext.launched == []
    assert impl._aq1_scores is None


def test_it_needs_the_flydsl_scorer(wide):
    ext, _, chain, lines = wide()
    cqs.envs.ATOM_M3_CP_SCORE_FLYDSL = False  # the fixture's monkeypatch restores it
    impl, _ = _impl(batch=8, local=False)
    _step(impl, 8 * QL)
    assert ext.asked == [] and len(chain.launched) == 1
    assert lines == [DECLINED + "it needs ATOM_M3_CP_SCORE_FLYDSL=1"]


def test_a_kind_of_reason_is_logged_once(wide):
    _, _, chain, lines = wide()
    more = MOST // QL + 1
    for batch in (more, more + 1, more + 4, more):
        impl, _ = _impl(batch=batch, local=False)
        _step(impl, batch * QL)
    assert len(chain.launched) == 4 and lines == [
        DECLINED + f"{more * QL} rows, it takes {LEAST} to {MOST}"
    ]


def test_the_aq_is_asked_first(wide):
    """ATOM_M3_AQ and ATOM_M3_QKV_SCORE together: what the AQ takes never gets here."""
    ext, aq_ext, chain, lines = wide(aq=True)
    impl, _ = _impl(batch=1, local=False)
    _step(impl, QL)
    assert len(aq_ext.launched) == 1 and ext.asked == []
    impl, _ = _impl(batch=8, local=False)
    _step(impl, 8 * QL)
    assert len(aq_ext.launched) == 1 and len(ext.launched) == 1
    assert chain.launched == []
    # the AQ's hook logs through the same logger
    assert [line for line in lines if "ATOM_M3_QKV_SCORE" in line] == [ARMED % 64]


def test_a_rank_decides_from_the_step_alone(wide):
    ext, _, _, _ = wide()
    for rank in range(NIQ):
        impl, md = _impl(batch=8, local=False)
        impl.indexer_cp_rank = rank
        md.seq_lens.fill_(rank * 100_000)
        _step(impl, 8 * QL)
        assert ext.launched[-1][1]["rank"] == rank
    assert len(ext.launched) == NIQ


def test_the_scores_are_the_decode_steps(wide, monkeypatch):
    """`_cp_index_topk_decode` takes the launch's scores: no scorer runs, and what
    exchanges them is offered them."""
    ext, _, _, _ = wide()
    names = {
        "atom.distributed.indexer_cp": "candidate_mailbox exchange_candidates",
        "atom.model_ops.minimax_m3.indexer_candidate_exchange": (
            "local_candidate_keys merge_candidate_keys select_exchanged_candidates"
        ),
        "atom.model_ops.minimax_m3.indexer_context_parallel": (
            "indexer_context_scores indexer_context_scores_fp4"
        ),
    }
    modules = {
        name: types.SimpleNamespace(**dict.fromkeys(functions.split()))
        for name, functions in names.items()
    }
    box = types.SimpleNamespace(fits=lambda heads, rows, topk: True)
    modules["atom.distributed.indexer_cp"].candidate_mailbox = lambda: box
    for name, module in modules.items():
        monkeypatch.setitem(__import__("sys").modules, name, module)
    impl, md = _impl(batch=8, local=False)
    _, (_, index_q) = _step(impl, 8 * QL)
    offered = []
    selected = am.SparseMHAPagedAttentionImpl._cp_index_topk_decode(
        impl,
        index_q,
        md.block_table,
        md.seq_lens,
        MAX_SEQ,
        QL,
        attend=lambda scores, mailbox: offered.append((scores, mailbox)) or True,
    )
    assert selected is None and impl._aq1_scores is None
    assert offered[0][0] is ext.launched[0][1]["scores"] and offered[0][1] is box


def test_waits_that_gave_up_are_reported(wide):
    ext, _, _, lines = wide()
    for _ in range(4):
        cqs.poll_waits(every=2)  # not armed: nothing is read
    assert cqs._polled["calls"] == 0
    impl, _ = _impl(batch=8, local=False)
    _step(impl, 8 * QL)
    for ext.waits in (0, 3, 3, 4):
        for _ in range(2):
            cqs.poll_waits(every=2)
    gave_up = (
        "ATOM_M3_QKV_SCORE: %d bounded waits gave up (%d since the start): the "
        "selection of those steps may be wrong"
    )
    assert lines == [ARMED % 64, gave_up % (3, 3), gave_up % (1, 4)]
