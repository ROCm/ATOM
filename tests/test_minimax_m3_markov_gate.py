# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which op the sharded greedy Markov block runs, in the CPU lane (aiter and
Triton stubbed; the kernels are spied on, never launched):

- `dspark_markov_block_argmax_tp` takes the atomic fold up to
  `MARKOV_ATOMIC_MAX_ROWS` rows and `dspark_markov_argmax_tp` per position
  above it, chained from the anchors;
- `MiniMaxM3DSpark._sharded_markov_sample`'s truth table;
- `MiniMaxM3DSpark.head_and_sample` calls that one op when sharded, and returns
  a confidence only when the confidence schedule is on.

The ids themselves are checked on a GPU (`test_minimax_m3_markov_atomic.py`)."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

T = 7


@pytest.fixture(scope="module")
def m():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            ops=load("atom.model_ops.dspark_markov_argmax"),
            dspark=load("atom.models.minimax_m3.dspark"),
        )


@pytest.fixture
def spies(monkeypatch, m):
    calls = SimpleNamespace(atomic=[], tp=[])
    monkeypatch.setattr(
        m.ops, "_markov_block_atomic", lambda *a, **kw: calls.atomic.append((a, kw))
    )
    monkeypatch.setattr(
        m.ops, "dspark_markov_argmax_tp", lambda *a, **kw: calls.tp.append((a, kw))
    )
    return calls


def _block_inputs(bs):
    base = torch.zeros(bs, T, 8)
    anchors = torch.zeros(bs, dtype=torch.int64)
    w = torch.zeros(8, 4)
    out = torch.empty(bs, T, dtype=torch.int64)
    return base, anchors, w, out


@pytest.mark.parametrize("bs", [1, 128, 512])
def test_block_op_takes_the_atomic_fold_up_to_the_gate(m, spies, bs):
    base, anchors, w, out = _block_inputs(bs)
    group, packed = object(), object()
    m.ops.dspark_markov_block_argmax_tp(
        base, anchors, w, w, out, 3, group, packed, use_custom=False
    )
    assert spies.tp == []
    assert len(spies.atomic) == 1
    args, _ = spies.atomic[0]
    assert args[0] is base and args[1] is anchors and args[4] is out
    assert args[5:] == (3, group, packed, False)


@pytest.mark.parametrize("bs", [513, 2048])
def test_block_op_falls_back_per_position_above_the_gate(m, spies, bs):
    base, anchors, w, out = _block_inputs(bs)
    group = object()
    m.ops.dspark_markov_block_argmax_tp(
        base, anchors, w, w, out, 3, group, object(), use_custom=False
    )
    assert spies.atomic == []
    assert len(spies.tp) == T
    for k, (args, kw) in enumerate(spies.tp):
        # position k's logits, chained from the previous position's ids
        assert args[0].data_ptr() == base[:, k].data_ptr()
        prev = anchors if k == 0 else out[:, k - 1]
        assert args[1].data_ptr() == prev.data_ptr()
        assert args[4].data_ptr() == out[:, k].data_ptr()
        assert args[4].stride() == out[:, k].stride()
        assert args[5:] == (3, group) and kw == {"use_custom": False}


def test_block_op_launches_nothing_for_no_rows(m, spies):
    base, anchors, w, out = _block_inputs(0)
    m.ops.dspark_markov_block_argmax_tp(base, anchors, w, w, out, 3, object(), None)
    assert spies.atomic == [] and spies.tp == []


def test_the_gate_and_its_bounded_buffer(m):
    assert m.ops.MARKOV_ATOMIC_MAX_ROWS == 512
    assert m.ops.markov_atomic_fits(512) and not m.ops.markov_atomic_fits(513)
    # Rows past the gate never take the fold, so the buffer stops at it.
    packed = m.ops.markov_block_packed(T, 1024, "cpu")
    assert packed.shape == (T, 512) and packed.dtype == torch.int64
    assert bool((packed == m.ops.EMPTY).all())
    assert m.ops.markov_block_packed(T, 64, "cpu").shape == (T, 64)


def _model(m, *, emit_confidence=False, tp_size=4, bias=None, fused=True):
    model = object.__new__(m.dspark.MiniMaxM3DSpark)
    torch.nn.Module.__init__(model)
    model.emit_confidence = emit_confidence
    model.lm_head = SimpleNamespace(
        tp_size=tp_size, bias=bias, weight=torch.zeros(4, 8), vocab_start_idx=8
    )
    model.markov_head = SimpleNamespace(
        fused_sample=fused,
        markov_w1=SimpleNamespace(weight=torch.zeros(8, 4)),
        markov_w2=SimpleNamespace(weight=torch.zeros(8, 4)),
    )
    model._mk_packed = torch.zeros(T, 4, dtype=torch.int64)
    return model


@pytest.mark.parametrize(
    "change, want",
    [
        ({}, True),
        ({"emit_confidence": True}, False),  # the head reads each W1[prev] row
        ({"tp_size": 1}, False),
        ({"bias": torch.zeros(8)}, False),
        ({"sp": True}, False),
        ({"fused": False}, False),
        ({"unsupported": "markov weights are float32"}, False),
        ({"no_head": True}, False),
        ({"env_off": True}, False),  # ATOM_DSPARK_SHARDED_MARKOV=0
    ],
)
def test_sharded_markov_sample_truth_table(monkeypatch, m, change, want):
    change = dict(change)
    if change.pop("env_off", False):
        monkeypatch.setenv("ATOM_DSPARK_SHARDED_MARKOV", "0")
    sp = change.pop("sp", False)
    unsupported = change.pop("unsupported", None)
    no_head = change.pop("no_head", False)
    monkeypatch.setattr(m.dspark, "sp_is_enabled", lambda: sp)
    monkeypatch.setattr(
        m.dspark, "markov_weights_unsupported", lambda w1, w2: unsupported
    )
    model = _model(m, **change)
    if no_head:
        model.lm_head = None
    assert model._sharded_markov_sample() is want


@pytest.mark.parametrize(
    "head, schedule, want",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
def test_the_confidence_flag_follows_the_schedule(monkeypatch, m, head, schedule, want):
    """`emit_confidence` comes from `atom_config.dspark.confidence_schedule`
    (`MiniMaxM3DSpark.emits_confidence`, the constructor's own call): a draft
    that ships a confidence head keeps the sharded greedy path unless the
    verify is confidence-scheduled."""
    flag = m.dspark.MiniMaxM3DSpark.emits_confidence(
        object() if head else None, SimpleNamespace(confidence_schedule=schedule)
    )
    assert flag is want
    monkeypatch.setattr(m.dspark, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(m.dspark, "markov_weights_unsupported", lambda w1, w2: None)
    assert _model(m, emit_confidence=flag)._sharded_markov_sample() is not want


def _stub_dense_path(model, bs, seen):
    """The all-gathered path: a head returning [bs * T, V] logits, a Markov
    head writing ids and returning its W1 rows, a confidence head."""

    class DenseHead:  # TP 1: `_sharded_markov_sample` is False
        tp_size, bias = 1, None

        def __call__(self, hidden):
            return torch.zeros(bs * T, 8)

    model.lm_head = DenseHead()

    def sample_next(prev, logits, out):
        out.copy_(prev + 1)
        return torch.zeros(bs, 4)

    model.markov_head = SimpleNamespace(sample_next=sample_next)
    model.confidence_head = lambda h, embeds: seen.append(embeds.shape) or "conf"


@pytest.mark.parametrize("emit", [True, False])
def test_head_and_sample_returns_confidence_only_when_scheduled(monkeypatch, m, emit):
    bs, seen = 3, []
    model = _model(m, emit_confidence=emit, tp_size=1)
    _stub_dense_path(model, bs, seen)
    ids, confidence = model.head_and_sample(
        torch.zeros(bs * T, 2), torch.zeros(bs, dtype=torch.int64), T
    )
    assert ids.tolist() == [list(range(1, T + 1))] * bs
    if emit:
        assert confidence == "conf" and seen == [(bs, T, 4)]
    else:
        assert confidence is None and seen == []


def test_head_and_sample_sharded_calls_the_one_block_op(monkeypatch, m):
    bs, calls = 3, []
    group = object()
    monkeypatch.setattr(m.dspark, "sp_is_enabled", lambda: False)
    monkeypatch.setattr(m.dspark, "markov_weights_unsupported", lambda w1, w2: None)
    monkeypatch.setattr(m.dspark, "get_tp_group", lambda: group)
    monkeypatch.setattr(
        m.dspark, "tgemm", SimpleNamespace(mm=lambda x, w: torch.zeros(bs * T, 8))
    )
    monkeypatch.setattr(
        m.dspark,
        "dspark_markov_block_argmax_tp",
        lambda *a, **kw: calls.append((a, kw)),
    )
    model = _model(m)
    model.confidence_head = lambda *a: pytest.fail("no confidence on this path")
    anchors = torch.zeros(bs, dtype=torch.int64)
    ids, confidence = model.head_and_sample(torch.zeros(bs * T, 2), anchors, T)
    assert confidence is None
    assert len(calls) == 1
    args, kw = calls[0]
    assert args[0].shape == (bs, T, 8) and args[1] is anchors
    assert args[2] is model.markov_head.markov_w1.weight
    assert args[3] is model.markov_head.markov_w2.weight
    assert args[4] is ids and ids.shape == (bs, T)
    assert args[5:] == (8, group, model._mk_packed)
    assert set(kw) == {"use_custom", "persistent"}
    # the persistent launch's state of this block length, or None (none built)
    assert kw["persistent"] is getattr(model, "_mk_persistent", None)


@pytest.mark.parametrize("world, T_", [(8, 7), (2, 7), (1, 7), (4, 9)])
def test_the_persistent_block_is_built_only_at_tp4(world, T_):
    """Outside TP4 (e.g. MiniMax-M3 TP8) or past 8 positions nothing is built,
    no collective runs, and the per-position path stays."""
    with atom_without_aiter() as load:
        mp = load("atom.model_ops.dspark_markov_persistent")
    group = SimpleNamespace(world_size=world, rank_in_group=0, cpu_group=None)
    assert mp.MarkovPersistent.build(T_, group, "cpu") is None


@pytest.mark.parametrize("flag", [True, False])
def test_the_persistent_block_has_an_off_switch(monkeypatch, m, flag):
    """``ATOM_DSPARK_MARKOV_PERSISTENT=0`` builds nothing, so the block op is
    called with ``persistent=None`` and keeps the per-position launches."""
    built = object()
    monkeypatch.setattr(
        m.dspark,
        "envs",
        SimpleNamespace(
            ATOM_DSPARK_MARKOV_PERSISTENT=flag, ATOM_DSPARK_LOCAL_MARKOV_BLOCK=False
        ),
    )
    monkeypatch.setattr(m.dspark, "get_tp_group", lambda: object())
    monkeypatch.setattr(
        m.dspark.MarkovPersistent, "build", staticmethod(lambda *a: built)
    )
    model = _model(m)
    model.max_num_seqs = 4
    monkeypatch.setattr(model, "_sharded_markov_sample", lambda: True)
    model._alloc_markov_block(T, "cpu")
    assert model._mk_persistent is (built if flag else None)


@pytest.mark.parametrize("flag", [True, False])
def test_the_local_block_words_follow_their_switch(monkeypatch, m, flag):
    """``ATOM_DSPARK_LOCAL_MARKOV_BLOCK`` allocates the TP 1 block's words with
    the block buffers (``[T, groups, rows]``, every word EMPTY), and ``=0``
    allocates none, which keeps every block on the per-position path."""
    monkeypatch.setattr(
        m.dspark,
        "envs",
        SimpleNamespace(
            ATOM_DSPARK_MARKOV_PERSISTENT=False, ATOM_DSPARK_LOCAL_MARKOV_BLOCK=flag
        ),
    )
    model = _model(m, tp_size=1)
    model.max_num_seqs = 4
    model._alloc_markov_block(T, "cpu")
    words = model._mk_packed_local
    if not flag:
        assert words is None
        assert not model._local_markov_block(2, T)
        return
    assert words.shape == (T, m.ops.LOCAL_GROUPS, 4)
    assert bool((words == m.ops.EMPTY).all())


@pytest.mark.parametrize(
    "change, bs, want",
    [
        ({}, 2, True),
        ({}, 4, True),
        ({}, 5, False),  # more rows than the words hold
        ({"num_draft": T + 1}, 2, False),  # more positions than the words hold
        ({"words": None}, 2, False),  # switch off: never asks the Markov head
        ({"emit_confidence": True}, 2, False),  # the head reads each W1[prev] row
        ({"tp_size": 4}, 2, False),  # the sharded op's
        ({"fused": False}, 2, False),
        ({"unsupported": "markov weights are float32"}, 2, False),
        ({"no_head": True}, 2, False),
    ],
)
def test_local_markov_block_truth_table(monkeypatch, m, change, bs, want):
    change = dict(change)
    num_draft = change.pop("num_draft", T)
    unsupported = change.pop("unsupported", None)
    no_head = change.pop("no_head", False)
    words = change.pop("words", "alloc")
    monkeypatch.setattr(
        m.dspark, "markov_weights_unsupported", lambda w1, w2: unsupported
    )
    model = _model(m, **{"tp_size": 1, **change})
    model._mk_packed_local = (
        m.ops.markov_block_packed_local(T, 4, "cpu") if words == "alloc" else None
    )
    if no_head:
        model.lm_head = None
    if words is None:
        # a head with nothing but the per-position sampler: not asked at all
        model.markov_head = SimpleNamespace()
    assert model._local_markov_block(bs, num_draft) is want
