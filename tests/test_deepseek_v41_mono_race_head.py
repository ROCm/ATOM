# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 mono draft's fused race head (``DraftHeadBuild.race``) on the
CPU job under the stand-ins: the blocks it takes
(``DraftMonoRunner.race_head``), what refuses it for the loaded draft
(``DraftMonoRunner._head_refusal``), and a sampled block's route to it
(``MonoDraftModel.head_and_sample``). Its ids against race_sample's are the
``ATOM_MONO_CHECK``'s (``check.race_head_diff``), its builds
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
            if mod == "runner":
                stub.peer_embedding_fits = lambda model, tp, dp: False
            monkeypatch.setitem(sys.modules, stub.__name__, stub)
        yield load("atom.models.deepseek_v41.mono.dispatch")


def _runner(dr, race_keys, launched):
    """A draft runner as ``race_head`` / ``head`` read it: its race builds
    by rows, its bound plain arguments, its launch recorded."""

    def launch(anchors, requests, rows, key, args, abi):
        launched.append((key, args, abi))
        return "ids"

    me = SimpleNamespace(
        width=WIDTH,
        plan=SimpleNamespace(
            draft_head_key=lambda rows, race=False: race_keys.get(rows)
        ),
        head_args={
            name: i + 1
            for i, name in enumerate(dr.dh.ABI.names)
            if name not in ("anchor", "sym", "peers", "rank")
        },
        _race_bound=None,
        _launch_head=launch,
    )
    me._race_head_args = lambda s: dr.DraftMonoRunner._race_head_args(me, s)
    return me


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
        position_stride=8 * 64 * 8,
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
    launches it with the plain head's arguments and the race's
    (``RACE_ABI``); any other, or a race store whose logits' word offsets
    pass int32 (``RACE_LOGITS_WORDS``): None, the model's sampler."""
    key = SimpleNamespace(vocab_shard_size=64, tp=8)
    keys = {2 * WIDTH: key, 6 * WIDTH: key}
    launched = []
    me = _runner(dr, keys, launched)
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
    [(k, args, abi)] = launched
    assert k is key and abi is dr.dh.RACE_ABI
    # every argument but the anchors and the peer buffer's (``_launch_head``)
    assert set(args) == set(abi.names) - {"anchor", "sym", "peers", "rank"}
    assert all(args[name] == value for name, value in me.head_args.items())
    q_ids, q_probs, q_meta = sampling.q_store
    assert args["q_ids"] == q_ids.data_ptr() and args["stride_q"] == 3
    assert args["q_probs"] == q_probs.data_ptr()
    assert args["q_meta"] == q_meta.data_ptr()
    race = sampling.race
    assert args["race_logits"] == race.store.logits.data_ptr()
    assert args["row_stats"] == race.store.row_stats.data_ptr()
    # the race rows: the race's own slot map's, not the q rows
    assert args["race_row_base"] == race.row_base.data_ptr()
    assert args["q_row_base"] == sampling.q_row_base.data_ptr()
    # the race's temperatures and seed, the sampling's own
    assert args["temps"] == sampling.temperatures.data_ptr()
    assert args["seed"] == sampling.seed.data_ptr()
    # the noise counter's stride, the sampling's own (``position_stride``)
    assert args["position_stride"] == sampling.position_stride


def test_a_dropped_head_races_no_block_and_binds_nothing(dr):
    """A runner whose draft head was dropped (``_keep_planned_head``: no
    ``head_args`` bound, its plan without race builds) hands a sampled block
    back to the model's sampler: None, nothing bound or launched."""
    launched = []
    me = _runner(dr, {}, launched)
    del me.head_args
    got = dr.DraftMonoRunner.race_head(
        me, torch.zeros(2, dtype=torch.int32), _sampling()
    )
    assert got is None and not launched and me._race_bound is None


def test_the_race_heads_arguments_are_bound_once_a_sampling(dr):
    """The race head's pointers are bound once a ``DraftSampling`` (its
    buffers are bound once and baked into the recording) and a launch
    takes a copy of them; another sampling binds its own."""
    key = SimpleNamespace(vocab_shard_size=64, tp=8)
    launched = []
    me = _runner(dr, {2 * WIDTH: key}, launched)
    bound = []
    me._race_head_args = lambda s: bound.append(s) or {"of": id(s)}
    sampling, other = _sampling(), _sampling()
    anchors = torch.zeros(2, dtype=torch.int32)
    for s in (sampling, sampling, other, other):
        dr.DraftMonoRunner.race_head(me, anchors, s)
    assert bound == [sampling, other]
    copies = [args for _, args, _ in launched]
    assert copies[0] == copies[1] == {"of": id(sampling)}
    assert copies[0] is not copies[1] and copies[0] is not me._race_bound[1]


def test_the_plain_head_launches_its_own_arguments(dr):
    """A greedy block's head launches the plain ABI (``draft_head.ABI``, no
    race argument) on a copy of its bound arguments."""
    key = SimpleNamespace()
    launched = []
    me = _runner(dr, {}, launched)
    me.plan.draft_head_key = {2 * WIDTH: key}.get
    assert dr.DraftMonoRunner.head(me, torch.zeros(2, dtype=torch.int32)) == "ids"
    [(k, args, abi)] = launched
    assert k is key and abi is dr.dh.ABI
    assert args == me.head_args and args is not me.head_args
    assert not set(dr.dh.RACE_ARGS) & set(abi.names)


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


def _draft_model(route, check=None):
    """A ``MonoDraftModel`` as ``head_and_sample`` reads it, on a served
    block: its runner's race head (refusing the block on ``route`` "race
    head refuses") and plain head, the model's own sampler, every call
    recorded; ``check`` its ``ATOM_MONO_CHECK`` race check."""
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
        _check_race=check,
        model=SimpleNamespace(draft_sampling=object(), head_and_sample=model_sample),
    )
    return me, calls


@pytest.mark.parametrize("route", ["race head", "race head refuses", "greedy"])
def test_a_sampled_block_asks_the_race_head_a_greedy_one_the_head(dispatch, route):
    """On a served block a sampled block's ids are the race head's; where it
    refuses the block, the model's sampler's; a greedy block's the head's."""
    me, calls = _draft_model(route)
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


@pytest.mark.parametrize(
    "route, recording, checked",
    [
        ("race head", False, True),
        ("race head", True, False),
        ("race head refuses", False, False),
        ("greedy", False, False),
    ],
)
def test_the_mono_check_checks_each_eager_race_head_block(
    dispatch, monkeypatch, route, recording, checked
):
    """``ATOM_MONO_CHECK`` (``check.check_race_head``) checks a block the
    race head drafted, eager only: not one inside a recording (nothing of
    the check recorded), one the head refused (the model's sampler drew it)
    nor a greedy block (the plain head: no race store)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: recording)
    seen = []
    me, _ = _draft_model(route, check=lambda *args: seen.append(args))
    anchors = torch.zeros(2, dtype=torch.int32)
    dispatch.MonoDraftModel.head_and_sample(
        me, "out", anchors, WIDTH, greedy=route == "greedy"
    )
    if checked:
        [(model, ids, got_anchors, sampling)] = seen
        assert model is me.model and ids == "ids" and got_anchors is anchors
        assert sampling is me.model.draft_sampling
    else:
        assert not seen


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


@pytest.mark.parametrize("mono_check", [True, False])
def test_the_draft_model_binds_the_race_check_under_the_mono_check(
    dispatch, monkeypatch, mono_check
):
    """``MonoDraftModel.__init__`` reads ``ATOM_MONO_CHECK``: set, its race
    head check is ``check.check_race_head``; unset, None. ``check`` stood in
    (its import loads the original modules' kernels)."""
    package = "atom.models.deepseek_v41.mono"
    check = types.ModuleType(f"{package}.check")
    check.check_race_head = lambda *args: None
    monkeypatch.setitem(sys.modules, check.__name__, check)
    # the package's namespace is put back by ``atom_under_stubs``
    sys.modules[package].check = check
    if mono_check:
        monkeypatch.setenv("ATOM_MONO_CHECK", "1")
    else:
        monkeypatch.delenv("ATOM_MONO_CHECK", raising=False)
    # the draft's plan: only its request count is read at construction
    plan = SimpleNamespace(max_rows=6, block_rows=6)
    me = dispatch.MonoDraftModel(torch.nn.Module(), plan)
    if mono_check:
        assert me._check_race is check.check_race_head
    else:
        assert me._check_race is None
