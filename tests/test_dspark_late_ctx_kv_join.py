# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_DSPARK_LATE_CTX_KV_JOIN: the draft's block pass waits for the step's
context K/V write itself, in front of its first K/V write (`StreamGate`), instead
of starting behind it.

The block's first positions share their slots with the context's rejected rows, so
the two writes keep their order whatever the two streams do; the writes are the
same launches either way. What the runner does with the gate is in
`test_dspark_ctx_kv_overlap.py`.

- CPU: the numbers a gate issues, the number a pass is told to wait for, where on
  either route of the pass the wait stands, which steps take it, when it is armed,
  what it logs;
- on a GPU, or on the CPU under ``TRITON_INTERPRET=1``: its two kernels.
"""

import itertools
import logging
import os
import types

import pytest
import torch
from aiter_stub import atom_without_aiter
from conftest import gpu_stack_import

SWITCH = "ATOM_DSPARK_LATE_CTX_KV_JOIN"
T, ROWS = 7, 14


@pytest.fixture
def mods():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            gate=load("atom.model_ops.stream_gate"),
            dspark=load("atom.models.minimax_m3.dspark"),
            proposer=load("atom.spec_decode.dspark_proposer"),
        )


class _Kernel:
    """A `@triton.jit` function's launches: (name, grid, arguments, constants)."""

    def __init__(self, log, name):
        self.log, self.name = log, name

    def __getitem__(self, grid):
        return lambda *args, **kw: self.log.append((self.name, grid, args, kw))


@pytest.fixture
def launches(mods, monkeypatch):
    log = []
    for kernel in ("post", "wait"):
        monkeypatch.setattr(mods.gate, f"_{kernel}_kernel", _Kernel(log, kernel))
    return log


# ---- the gate -------------------------------------------------------------------


def test_a_gate_posts_ascending_numbers_and_waits_for_the_expected_one(mods, launches):
    gate = mods.gate.StreamGate("cpu", "gate")
    assert (gate.issued, gate.awaited) == (0, 0) and not gate.expected.any()
    gate.post()
    gate.post()
    gate.wait()
    assert gate.issued == 2 and gate.awaited == 0
    post, again, wait = launches
    assert [e[0] for e in launches] == ["post", "post", "wait"]
    (posted, one), (same, two) = post[2], again[2]
    assert (one, two) == (1, 2) and posted is same
    assert wait[2][:2] == (posted, gate.expected)
    assert wait[2][3] == mods.gate.POLLS
    # written by two streams, read in a loop: each word in a cache line of its own
    words = sorted(t.data_ptr() for t in wait[2][:3])
    assert min(b - a for a, b in itertools.pairwise(words)) >= 128


def test_the_numbers_wrap_as_int32(mods, launches):
    gate = mods.gate.StreamGate("cpu", "gate")
    gate.issued = 2**31 - 2
    for want in (2**31 - 1, -(2**31), -(2**31) + 1):
        gate.post()
        assert gate.issued == want == launches[-1][2][1]


def test_waits_that_gave_up_are_reported(mods, launches, caplog):
    """Read every so many passes; a count is an error once, and again when it
    grows. The first read says so where none gave up."""
    gate = mods.gate.StreamGate("cpu", SWITCH)

    def passes(n):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="atom"):
            for _ in range(n):
                gate.poll_given_up(every=4)
        return [(r.levelname, r.getMessage()) for r in caplog.records]

    assert passes(3) == []
    ((level, line),) = passes(1)
    assert (
        level == "INFO" and line == f"{SWITCH}: no wait gave up in the first 4 passes"
    )
    assert passes(4) == []
    gate._given_up[0] = 3
    ((level, line),) = passes(4)
    assert level == "ERROR" and line.startswith(f"{SWITCH}: 3 bounded waits gave up")
    assert passes(4) == []
    gate._given_up[0] = 5
    assert "2 bounded waits gave up (5 since the start)" in passes(4)[0][1]


# ---- the draft --------------------------------------------------------------------


@pytest.fixture
def draft(mods, monkeypatch):
    """A draft of two layers whose launches only log, its gate armed."""
    ds, log = mods.dspark, []
    q, kv = 8, 4
    metadata = types.SimpleNamespace(slot_mapping=torch.arange(ROWS))
    monkeypatch.setattr(
        ds,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata=metadata),
    )
    monkeypatch.setattr(ds, "_pre_norm", lambda norm, h, r: (h, "x scale", r))
    monkeypatch.setattr(
        ds,
        "StreamGate",
        lambda device, name: types.SimpleNamespace(
            post=lambda: log.append("post"), wait=lambda: log.append("wait")
        ),
    )
    served = types.SimpleNamespace(mono=True, pre_launch=True)
    mono = types.SimpleNamespace(
        usable=lambda layer, rows, cache: served.mono,
        pre_attend_launch=lambda *a: None,
        layer_launch=lambda *a: None,
        pre_launch=lambda *a: (
            log.append("block K/V write") or torch.zeros(ROWS, q)
            if served.pre_launch
            else None
        ),
        mlp_launch=lambda x, *a: None,
    )
    monkeypatch.setattr(ds, "dspark_draft_mono", mono)

    def attention():
        attn = object.__new__(ds.M3DSparkAttention)
        torch.nn.Module.__init__(attn)
        attn.q_size, attn.kv_size, attn.num_heads = q, kv, 2
        attn.context_kv_only = False
        attn.qkv_proj = lambda x, x_scale=None: x.new_zeros(x.shape[0], q + 2 * kv)
        attn.o_proj = lambda x: x
        attn._bound_cache = lambda: "cache"
        attn._norm_rope_write = lambda q, k, v, heads, *a: (
            log.append("block K/V write" if heads else "context K/V write") or (q, k)
        )
        attn._block_attention_paged = lambda q, *a: log.append("attention") or q
        return attn

    def layer():
        layer = object.__new__(ds.M3DSparkDecoderLayer)
        torch.nn.Module.__init__(layer)
        layer.self_attn = attention()
        layer.input_layernorm = layer.post_attention_layernorm = None
        layer.mlp = lambda x, x_scale=None: x
        return layer

    model = object.__new__(ds.MiniMaxM3DSpark)
    torch.nn.Module.__init__(model)
    model.layers = torch.nn.ModuleList([layer(), layer()])
    gate = model.arm_context_gate("cpu", SWITCH)
    assert model.context_gate is gate and log == ["post"]
    log.clear()
    return types.SimpleNamespace(model=model, log=log, served=served)


POSITIONS, HIDDEN = torch.arange(ROWS), torch.zeros(ROWS, 8)


@pytest.mark.parametrize("route", ["launches", "launch declined", "production"])
def test_the_wait_stands_before_the_blocks_first_write_only(draft, route):
    """On every route of a layer; and once a pass, on its first layer: the other
    layers' writes follow that one on the pass's own stream."""
    draft.served.mono = route != "production"
    draft.served.pre_launch = route != "launch declined"
    for layer in draft.model.layers:
        layer.forward_launches(POSITIONS, HIDDEN, None, None, None, None)
    log = draft.log
    first = log.index("block K/V write")
    # a declined launch leaves the wait to stand twice: the second one is open
    waits = 2 if route == "launch declined" else 1
    assert log[:first] == ["wait"] * waits and log.count("wait") == waits
    assert log[first:] == ["block K/V write", "attention"] * 2


def test_the_attention_alone_waits_too(draft):
    for layer in draft.model.layers:
        layer.self_attn(POSITIONS, HIDDEN)
    assert draft.log == ["wait", *["block K/V write", "attention"] * 2]


def test_the_context_write_waits_for_nothing(draft):
    """It is what the pass waits for."""
    for layer in draft.model.layers:
        layer.self_attn.write_context_kv(HIDDEN, POSITIONS, POSITIONS)
    assert draft.log == ["context K/V write"] * 2


def test_not_armed_the_pass_has_no_wait(mods, draft):
    draft.model.layers[0].self_attn.context_gate = None
    for layer in draft.model.layers:
        layer.forward_launches(POSITIONS, HIDDEN, None, None, None, None)
    assert "wait" not in draft.log
    assert mods.dspark.M3DSparkAttention.context_gate is None
    assert mods.dspark.MiniMaxM3DSpark.context_gate is None


@pytest.mark.parametrize("armed", [False, True])
def test_the_metadata_launch_stores_the_number_to_wait_for(mods, monkeypatch, armed):
    """The number issued last, through the word the recorded wait reads; without a
    gate the launch is the one it was."""
    ds, launched, polled = mods.dspark, [], []
    monkeypatch.setattr(ds, "_block_meta_kernel", _Kernel(launched, "meta"))
    for poll in ("poll_waits", "poll_errors"):
        holder = (
            ds.indexer_cp_qkv_score if poll == "poll_waits" else ds.dspark_draft_mono
        )
        monkeypatch.setattr(holder, poll, lambda: None)
    model = types.SimpleNamespace(
        sliding_window=4096,
        max_num_seqs=4,
        vocab_size=1000,
        kv_heads_per_rank=1,
        _meta_key=None,
        _meta_cap=None,
    )
    if armed:
        model.context_gate = types.SimpleNamespace(
            expected=torch.zeros(1, dtype=torch.int32),
            issued=41,
            poll_given_up=lambda: polled.append(True),
        )
    bs, ids = 2, torch.zeros(2, dtype=torch.int32)
    out = (torch.empty(bs, T), torch.empty(bs, T), torch.empty(bs))
    ds.MiniMaxM3DSpark.build_block_metadata(
        model, types.SimpleNamespace(), torch.zeros(bs, 8), ids.long(), *out, ids,
        bs, 128, 1 + T, stage=(ids, ids.long(), ids, ids),
    )  # fmt: skip
    ((_, grid, _, consts),) = launched
    assert grid == (bs,) and polled == [True] * armed
    if armed:
        assert consts["gate_ptr"] is model.context_gate.expected
        assert consts["gate_number"] == 41
    else:
        assert not any(name.startswith("gate") for name in consts)


# ---- the proposer ------------------------------------------------------------------


@pytest.mark.parametrize(
    "why, switch, state",
    [
        (None, "0", {}),
        ("", "1", {}),
        ("this drafter runs no block pass", "1", {"context_kv_only": True}),
        ("the context K/V write stays on the forward's stream", "1", {"overlap": "0"}),
        ("the context K/V write stays on the forward's stream", "1", {"free": False}),
        ("the draft's block pass has no wait of its own", "1", {"fused": False}),
        ("the draft's block pass has no wait of its own", "1", {"arms": False}),
    ],
)
def test_when_the_gate_is_armed(mods, monkeypatch, caplog, why, switch, state):
    monkeypatch.setenv(SWITCH, switch)
    monkeypatch.setenv("ATOM_DSPARK_CTX_KV_OVERLAP", state.get("overlap", "1"))
    gate, model = object(), types.SimpleNamespace()
    if state.get("arms", True):
        model.arm_context_gate = lambda device, name: gate
    proposer = types.SimpleNamespace(
        model=model,
        device="cpu",
        context_kv_only=state.get("context_kv_only", False),
        context_kv_overlappable=lambda: state.get("free", True),
        _fused_meta=state.get("fused", True),
    )
    with caplog.at_level(logging.INFO, logger="atom"):
        got = mods.proposer.DSparkProposer._arm_context_gate(proposer)
    said = [r.getMessage() for r in caplog.records]
    if why is None:
        assert got is None and said == []
    elif why:
        assert got is None
        assert said == [f"{SWITCH} declined: joined ahead of the block pass, {why}"]
    else:
        assert got is gate and len(said) == 1
        assert said[0].startswith(f"{SWITCH} armed: a decode step's block pass waits")
        assert f" {mods.gate.POLLS} reads" in said[0]


@pytest.mark.parametrize(
    "armed, prefill, fused, taken",
    [
        (True, False, True, True),
        (False, False, True, False),
        (True, True, True, False),  # a projection of thousands of rows
        (True, False, False, False),  # its metadata stores no number
    ],
)
def test_the_steps_that_take_it(mods, monkeypatch, armed, prefill, fused, taken):
    context = types.SimpleNamespace(context=types.SimpleNamespace(is_prefill=prefill))
    monkeypatch.setattr(mods.proposer, "get_forward_context", lambda: context)
    gate = object() if armed else None
    proposer = types.SimpleNamespace(
        context_gate=gate, _fused_block=lambda fc: fc is context and fused
    )
    got = mods.proposer.DSparkProposer.late_context_gate(proposer)
    assert got is (gate if taken else None)


def test_a_pass_that_ran_has_waited_for_the_number_issued_last(mods):
    """So the runner knows its stream is behind that write; a pass that did not
    run leaves the last one's."""
    order = []
    gate = types.SimpleNamespace(issued=8, awaited=7)

    def run(running_bs, **staged):
        order.append(gate.awaited)
        if fails:
            raise ValueError
        return torch.zeros(running_bs, T, dtype=torch.int32), None

    batch_info = types.SimpleNamespace(gpu=torch.zeros(4))
    proposer = types.SimpleNamespace(
        draft_tokens_per_seq=T,
        context_gate=gate,
        verify_scheduler=None,
        runner=types.SimpleNamespace(forward_vars={"batch_info": batch_info}),
        _build_paged_block_metadata=lambda *a, **k: None,
        _publish_draft_shape=lambda *a, **k: None,
        join_context=lambda: None,
    )
    pass_ = types.SimpleNamespace(run=run, label=lambda *a: "")
    context = types.SimpleNamespace(
        context=types.SimpleNamespace(running_bs=2, is_prefill=False)
    )
    staged = {"anchor_positions": torch.zeros(2, dtype=torch.int64)}

    def propose():
        return mods.proposer.DSparkProposer._propose_with_draft(
            proposer, pass_, context, types.SimpleNamespace(max_seqlen_k=9), staged, 1
        )

    fails = True
    with pytest.raises(ValueError):
        propose()
    assert gate.awaited == 7
    fails = False
    assert propose().shape == (1, T)
    assert order == [7, 7] and gate.awaited == 8


# ---- the kernels -------------------------------------------------------------------

DEV = "cuda" if torch.cuda.is_available() else "cpu"
kernels = pytest.mark.skipif(
    DEV == "cpu" and os.environ.get("TRITON_INTERPRET") != "1",
    reason="needs a GPU, or TRITON_INTERPRET=1 to run on the CPU",
)


@kernels
@pytest.mark.parametrize(
    "posted, expected, opens",
    [
        (5, 5, True),  # nothing posted since the last pass
        (6, 5, True),
        (4, 5, False),
        (-(2**31), 2**31 - 1, True),  # wrapped
        (2**31 - 1, -(2**31), False),
    ],
)
def test_a_wait_ends_once_the_number_is_posted(monkeypatch, posted, expected, opens):
    """And one whose number never comes gives up after its reads and counts it."""
    sg = gpu_stack_import("atom.model_ops.stream_gate")
    monkeypatch.setattr(sg, "POLLS", 16)
    gate = sg.StreamGate(DEV, "gate")
    gate.issued = (posted - 1 + 2**31) % 2**32 - 2**31
    gate.post()
    assert gate._posted[0].item() == gate.issued == posted
    gate.expected.fill_(expected)
    for waited in (1, 2):
        gate.wait()
        assert gate._given_up[0].item() == (0 if opens else waited)
    assert gate._posted[0].item() == posted and (gate.expected == expected).all()


@pytest.mark.skipif(DEV == "cpu", reason="two streams of a GPU")
def test_a_wait_holds_its_stream_back_until_the_other_stream_has_posted():
    """The writing stream still at work when the wait starts."""
    sg = gpu_stack_import("atom.model_ops.stream_gate")
    gate = sg.StreamGate(DEV, "gate")
    gate.post()
    gate.wait()  # both kernels built
    side = torch.cuda.Stream()
    work = torch.randn(2048, 2048, device=DEV)
    written = torch.zeros(1 << 20, device=DEV)
    torch.cuda.synchronize()
    for step in range(1, 9):
        with torch.cuda.stream(side):
            for _ in range(4):
                work = work @ work
                work = work / work.abs().amax()
            written.fill_(step)
            gate.post()
        gate.expected.fill_(gate.issued)
        gate.wait()
        read = written.clone()  # behind the wait alone: no event joins the streams
        torch.cuda.synchronize()
        assert (read == step).all() and gate._given_up[0].item() == 0
