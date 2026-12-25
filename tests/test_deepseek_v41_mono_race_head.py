# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono draft's fused race head (``DraftHeadBuild.race``) on the
CPU job under the stand-ins: the blocks it takes
(``DraftMonoRunner.race_head``), what refuses it for the loaded draft
(``DraftMonoRunner._head_refusal``), and a sampled block's route to it
(``MonoDraftModel.head_and_sample``). Its ids against race_sample's are the
served ``ATOM_SPEC_LOSSLESS_RACE_CHECK``'s, its builds
tests/gpu/models/deepseek_v41/test_mono_build_plan.py's."""

import dataclasses
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs

WIDTH = 6


@pytest.fixture
def dr():
    with atom_under_stubs() as load:
        yield load("atom.models.deepseek_v41.mono.draft_runner")


@pytest.fixture
def dispatch(monkeypatch):
    """``mono.dispatch`` with its runner modules stood in (as
    test_deepseek_v41_mono_indexer_dispatch.py's ``dispatch_module``)."""
    runners = (
        ("runner", "V41MonoDecodeRunner", "target_plan"),
        ("draft_runner", "DraftMonoRunner", "draft_plan"),
    )
    with atom_under_stubs() as load:
        for mod, cls, plan_name in runners:
            stub = types.ModuleType(f"atom.models.deepseek_v41.mono.{mod}")
            setattr(stub, cls, object)
            setattr(stub, plan_name, lambda *args: None)
            monkeypatch.setitem(sys.modules, stub.__name__, stub)
        yield load("atom.models.deepseek_v41.mono.dispatch")


def _sampling(race_rows=4, q_rows=24, num_race_rows=12):
    """A `DraftSampling` as the race head reads it."""
    store = SimpleNamespace(
        row_stats=torch.zeros(num_race_rows, 2),
        logits=torch.zeros(num_race_rows, 8),
    )
    return SimpleNamespace(
        race=SimpleNamespace(
            race_rows=race_rows,
            store=store,
            row_base=torch.zeros(8, dtype=torch.int32),
        ),
        q_store=(
            torch.zeros(q_rows, 3, dtype=torch.int32),
            torch.zeros(q_rows, 3),
            torch.zeros(q_rows, 2, dtype=torch.int32),
        ),
        temperatures=torch.ones(8),
        seed=torch.zeros(1, dtype=torch.int32),
        q_row_base=torch.zeros(8, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "case",
    [
        "taken",
        "no race build",
        "no race",
        "past the race",
        "int64 anchors",
        "store past int32 offsets",
    ],
)
def test_the_race_head_takes_a_block_its_build_and_the_race_serve(
    dr, monkeypatch, case
):
    """A block of up to the race's rows whose request count has a race build
    launches it with the race's arguments; any other, or a race store whose
    logits' word offsets pass int32 (``RACE_LOGITS_WORDS``): None, the
    model's sampler."""
    key = SimpleNamespace(vocab_shard_size=64, tp=8)
    keys = {2 * WIDTH: key, 6 * WIDTH: key}
    launched = []
    me = SimpleNamespace(
        width=WIDTH,
        plan=SimpleNamespace(draft_race_key=keys.get),
        _launch_head=lambda anchors, k, extra: launched.append((k, extra)) or "ids",
    )
    sampling = _sampling(race_rows=4)
    anchors = torch.zeros(2, dtype=torch.int32)
    if case == "no race build":
        anchors = torch.zeros(3, dtype=torch.int32)
    elif case == "no race":
        sampling.race = None
    elif case == "past the race":
        anchors = torch.zeros(6, dtype=torch.int32)
    elif case == "int64 anchors":
        anchors = torch.zeros(2, dtype=torch.int64)
    elif case == "store past int32 offsets":
        words = sampling.race.store.logits.numel()
        monkeypatch.setattr(dr, "RACE_LOGITS_WORDS", words - 1)
    got = dr.DraftMonoRunner.race_head(me, anchors, sampling)
    if case != "taken":
        assert got is None and not launched
        return
    assert got == "ids"
    [(k, extra)] = launched
    assert k is key and set(extra) == set(dr.dh.RACE_ARGS)
    q_ids, q_probs, q_meta = sampling.q_store
    assert extra["qids"] == q_ids.data_ptr() and extra["qstride"] == 3
    assert extra["qprobs"] == q_probs.data_ptr()
    assert extra["qmeta"] == q_meta.data_ptr()
    race = sampling.race
    assert extra["race_logits"] == race.store.logits.data_ptr()
    assert extra["row_stats"] == race.store.row_stats.data_ptr()
    # the race rows: the race's own slot map's, not the q rows
    assert extra["race_base"] == race.row_base.data_ptr()
    assert extra["qbase"] == sampling.q_row_base.data_ptr()
    # race_sample's position stride: every q row's whole vocab
    assert extra["nstride"] == 8 * 64 * 8


@pytest.mark.parametrize(
    "race,markov_rows,refused",
    [(True, 64, True), (True, 64 * 2, False), (False, 64, False)],
)
def test_a_race_head_needs_the_markov_table_of_the_whole_vocab(
    dr, race, markov_rows, refused
):
    """The race's noise counter numbers the whole vocab's ids: a race build
    is refused for a Markov table of the shard's rows alone; the greedy head
    is not."""
    vocab, hidden, rank_r, tp = 64, 32, 8, 2
    bf = torch.bfloat16
    norm = SimpleNamespace(
        weight=torch.zeros(hidden, dtype=bf),
        x_pad_to_multiple=0,
        use_fused_quant=False,
        fused_allreduce=False,
        eps=1e-6,
    )
    markov = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=torch.zeros(vocab * tp, rank_r, dtype=bf)),
        markov_w2=SimpleNamespace(weight=torch.zeros(markov_rows, rank_r, dtype=bf)),
    )
    proj = SimpleNamespace(weight=torch.zeros(1, hidden + rank_r, dtype=bf), bias=None)
    draft = SimpleNamespace(
        head=SimpleNamespace(
            weight=torch.zeros(vocab, hidden, dtype=bf), vocab_start_idx=vocab
        ),
        mtp=[
            SimpleNamespace(
                norm=norm,
                markov_head=markov,
                confidence_head=SimpleNamespace(proj=proj),
            )
        ],
        _sharded_markov_sample=lambda: True,
    )
    key = SimpleNamespace(
        vocab_shard_size=vocab, hidden=hidden, rank_r=rank_r, eps=1e-6, confidence=True
    )
    me = SimpleNamespace(
        rank=1, plan=SimpleNamespace(draft_race_keys=(key,) if race else (), tp=tp)
    )
    why = dr.DraftMonoRunner._head_refusal(me, draft, [key])
    if refused:
        assert "Markov table" in why
    else:
        assert why is None


@pytest.mark.parametrize("route", ["race head", "race head refuses", "greedy"])
def test_a_sampled_block_asks_the_race_head_a_greedy_one_the_head(dispatch, route):
    """On a served block a sampled block's ids are the race head's; where it
    refuses the block, the model's sampler's; a greedy block's the head's."""
    calls = []
    got = ("ids", "embeds", "hidden", "conf")

    def race_head(anchors, sampling):
        calls.append("race_head")
        return None if route == "race head refuses" else got

    def head(anchors):
        calls.append("head")
        return got

    runner = SimpleNamespace(
        race_head=race_head, head=head, normed_rows=lambda out, n: "normed"
    )

    def model_sample(out, anchors, num_draft, greedy=False):
        calls.append(("model", out))
        return "model ids", "model conf"

    me = SimpleNamespace(
        _served=True,
        _mono=SimpleNamespace(runner=runner),
        _race_check=None,
        model=SimpleNamespace(draft_sampling=object(), head_and_sample=model_sample),
    )
    out = dispatch.MonoDraftModel.head_and_sample(
        me, "out", torch.zeros(2, dtype=torch.int32), WIDTH, greedy=route == "greedy"
    )
    if route == "race head":
        assert calls == ["race_head"] and out == ("ids", "conf")
    elif route == "race head refuses":
        assert calls == ["race_head", ("model", "normed")]
        assert out == ("model ids", "model conf")
    else:
        assert calls == ["head"] and out == ("ids", "conf")


def test_the_race_check_skips_a_recorded_block(dispatch, monkeypatch):
    """``ATOM_SPEC_LOSSLESS_RACE_CHECK`` checks eager blocks alone: inside a
    recording it touches nothing (no buffers, launches or collective)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    me = SimpleNamespace(_race_checked=0)
    dispatch.MonoDraftModel._check_race(me, None, None, None)
    assert me._race_checked == 0 and not hasattr(me, "_race_check_bufs")


@pytest.mark.parametrize("refused", [False, True])
def test_a_refused_head_takes_its_race_builds_with_it(dr, refused):
    """A head the loaded draft refuses (``_head_refusal``) leaves the plan
    with neither its builds nor their race builds; a kept one keeps both."""

    @dataclasses.dataclass(frozen=True)
    class Plan:
        draft_head_keys: tuple
        draft_race_keys: tuple

    head = SimpleNamespace(requests=2)
    race = SimpleNamespace(requests=2, race=True)
    me = SimpleNamespace(
        plan=Plan((head,), (race,)),
        heads=None,
        _head_refusal=lambda draft, keys: "refused" if refused else None,
    )
    dr.DraftMonoRunner._keep_planned_head(me, object())
    if refused:
        assert me.plan == Plan((), ()) and me.heads is None
    else:
        assert me.plan == Plan((head,), (race,)) and me.heads == {2: head}


@pytest.mark.parametrize("kept", [True, False])
def test_the_agreed_plan_drops_the_race_builds_where_a_rank_lost_the_head(
    dr, monkeypatch, kept
):
    """``_with_optional_keys`` after the ranks' vote: where some rank did not
    keep the draft head (``heads`` None on every rank), the plan carries
    neither the head's builds nor their race builds, so no rank launches a
    race head its peers do not (each waits on the others' records); where
    kept, both stay."""

    @dataclasses.dataclass(frozen=True)
    class Plan:
        draft_head_keys: tuple
        draft_race_keys: tuple

    head = SimpleNamespace(requests=2)
    race = SimpleNamespace(requests=2, race=True)
    base = dr.DraftMonoRunner.__mro__[1]
    monkeypatch.setattr(base, "_with_optional_keys", lambda self, plan: plan)
    me = dr.DraftMonoRunner.__new__(dr.DraftMonoRunner)
    me.heads = {2: head} if kept else None
    got = dr.DraftMonoRunner._with_optional_keys(me, Plan((head,), (race,)))
    if kept:
        assert got == Plan((head,), (race,))
    else:
        assert got == Plan((), ())
