# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Where a ratio verify reads the TP ranks' logit shards in place
(`peer_logits.PeerVerifyLogits`), on the CPU job under the AITER stand-ins:
the drafter's gate (`DSparkLossless.lm_head_peer_logits`), which every TP
rank must answer alike from the batch; the step's LM head call that asks it
and hands the buffer to the head (`ModelRunner.run_lm_head`); the TP head's branch
(`ParallelLMHead.forward`); the sampler's arming of the peer builds
(`RejectionSampler.arm_ratio`); and the order a pushed verify's plan records
and fires its parts in (`ratio_verify._record_verify`, `VerifyPlan.fire`).
The verify over the peer buffers is tests/gpu/test_peer_verify_logits.py's."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as load:
        yield load


class _Peer:
    """A stand-in `PeerVerifyLogits` of ``max_tokens`` tokens over
    ``tp_size`` ranks."""

    def __init__(self, max_tokens=12, tp_size=8):
        self.max_tokens, self.tp_size = max_tokens, tp_size
        self.calls = []

    def fits(self, num_tokens):
        return 0 < num_tokens <= self.max_tokens

    def logits(self, head, x):
        self.calls.append((head, x))
        return "peer logits"


GATE_CASES = [
    "taken",
    "no peer buffer",
    "all greedy",
    "no spec decode",
    "mixed prefill",
    "logprobs",
    "structured output",
    "required channel",
    "past the buffer",
    "no tokens",
]


@pytest.mark.parametrize("case", GATE_CASES)
def test_the_drafter_hands_the_peer_buffer_only_to_a_verify_that_alone_reads_it(
    load, case
):
    """`DSparkLossless.lm_head_peer_logits`: a drafted, sampled step whose
    logits nothing but the verify reads, within the buffer's tokens, takes
    the peer buffer; each other step keeps the gather."""
    dl = load("atom.spec_decode.dspark_lossless")
    peer = _Peer(max_tokens=12)
    lossless = SimpleNamespace(peer_logits=peer)
    batch = SimpleNamespace(
        is_mixed=False,
        any_logprobs=False,
        structured_requests=[],
        required_channel=None,
    )
    spec = object()
    num_tokens, all_greedy = 12, False
    if case == "no peer buffer":
        lossless.peer_logits = None
    elif case == "all greedy":
        all_greedy = True
    elif case == "no spec decode":
        spec = None
    elif case == "mixed prefill":
        batch.is_mixed = True
    elif case == "logprobs":
        batch.any_logprobs = True
    elif case == "structured output":
        batch.structured_requests = ["req"]
    elif case == "required channel":
        batch.required_channel = object()
    elif case == "past the buffer":
        num_tokens = 13
    elif case == "no tokens":
        num_tokens = 0
    got = dl.DSparkLossless.lm_head_peer_logits(
        lossless, batch, num_tokens, all_greedy, spec
    )
    assert got is (peer if case == "taken" else None)


@pytest.mark.parametrize("raises", [False, True])
def test_the_peer_buffer_is_set_for_the_lm_head_call_alone(load, monkeypatch, raises):
    """`run_lm_head` asks the drafter (`lm_head_peer_logits`, with the step's
    batch, token count, greediness and spec metadata) and sets the buffer
    for its `compute_logits` call only: unset again past it, an exception
    included; no buffer, or no drafter, none set."""
    mr = load("atom.model_engine.model_runner")
    spec = object()
    monkeypatch.setattr(
        mr, "get_forward_context", lambda: SimpleNamespace(spec_decode_metadata=spec)
    )
    peer = _Peer()
    seen, asked = [], []
    batch = object()

    def compute_logits(hidden):
        seen.append(mr.PEER_VERIFY_LOGITS.get())
        if raises:
            raise RuntimeError("lm head")
        return "logits"

    def drafter_of(buffer):
        def ask(*args):
            asked.append(args)
            return buffer

        return SimpleNamespace(lossless=SimpleNamespace(lm_head_peer_logits=ask))

    for drafter in (drafter_of(peer), drafter_of(None), None):
        runner = SimpleNamespace(
            _served=None,
            verify_head=None,
            compute_logits=compute_logits,
            drafter=drafter,
        )
        if raises:
            with pytest.raises(RuntimeError):
                mr.ModelRunner.run_lm_head(runner, batch, torch.empty(3, 4), False)
        else:
            out = mr.ModelRunner.run_lm_head(runner, batch, torch.empty(3, 4), False)
            assert out[1] == "logits"
        assert mr.PEER_VERIFY_LOGITS.get() is None
    assert seen == [peer, None, None]
    assert asked == [(batch, 3, False, spec)] * 2


@pytest.mark.parametrize("tp_size", [1, 8])
def test_the_tp_head_hands_the_peer_shards_instead_of_gathering(
    load, monkeypatch, tp_size
):
    """Under the buffer a TP head's logits are the buffer's (`peer.logits`
    of the head and its rows), no gather; one rank, or no buffer: the
    gathered logits."""
    eh = load("atom.model_ops.embed_head")
    monkeypatch.setattr(eh, "is_plugin_mode", lambda: False)
    monkeypatch.setattr(eh, "sp_is_enabled", lambda: False)
    ctx = SimpleNamespace(is_prefill=False, is_draft=False)
    monkeypatch.setattr(
        eh,
        "get_forward_context",
        lambda: SimpleNamespace(context=ctx, attn_metadata=None),
    )
    head = eh.ParallelLMHead.__new__(eh.ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.tp_size = tp_size
    head._can_use_dp_sharded_head = lambda context: False
    gathered = torch.zeros(3, 16)
    gathers = []
    head.local_logits = lambda x: x
    head.gather_logits = lambda logits: gathers.append(logits) or gathered
    peer = _Peer()
    x = torch.zeros(3, 4)
    token = eh.PEER_VERIFY_LOGITS.set(peer)
    try:
        out = head(x)
    finally:
        eh.PEER_VERIFY_LOGITS.reset(token)
    if tp_size > 1:
        assert out == "peer logits"
        assert peer.calls == [(head, x)] and not gathers
    else:
        assert not peer.calls and out.shape == (3, 1, 16)
    assert head(x).shape == (3, 1, 16)


def test_arming_with_a_peer_buffer_sizes_and_warms_its_builds(load, monkeypatch):
    """`arm_ratio` given the drafter's peer buffer sizes the scratch for its
    ranks' shards too and hands the warmup the buffer; the strided views it
    warms stay the head's counts. Without one, as before."""
    rs = load("atom.model_ops.rejection_sampler")
    sized, warmed = [], []

    def scratch(*args):
        sized.append(args[-1])
        return object()

    monkeypatch.setattr(rs, "ratio_verify_scratch", scratch)
    monkeypatch.setattr(
        rs, "warmup_ratio_verify", lambda *args, **kw: warmed.append((args, kw))
    )
    peer = _Peer(tp_size=8)
    for buffer in (peer, None):
        rs.RejectionSampler(None).arm_ratio(
            4,
            5,
            129280,
            torch.bfloat16,
            "cpu",
            vocab_shard_counts=(1, 4),
            peer_logits=buffer,
        )
    assert sized == [(1, 4, 8), (1, 4)]
    assert [kw for _, kw in warmed] == [{"peer_logits": peer}, {"peer_logits": None}]
    # the strided view of the buffer's shards too (`shard_view`): a gathered
    # verify past the buffer reads it
    assert [args[6] for args, _ in warmed] == [(1, 4, 8), (1, 4)]


@pytest.mark.parametrize(
    "cap,race_tokens,want",
    [
        (None, 96, "default"),  # unset: the module's cap
        ("24", 96, 24),  # the env's cap
        ("200", 96, 96),  # a cap past the race's tokens: the race's
        ("5", 96, 0),  # a cap below one request's tokens: no buffer
        ("6", 96, 6),  # one request exactly
        ("48", 12, 12),
    ],
)
def test_the_peer_buffer_holds_the_race_tokens_up_to_the_cap(
    load, monkeypatch, cap, race_tokens, want
):
    """`peer_verify_max_tokens`: the race's verify tokens, capped by
    ``ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS`` (unset: the module's
    `PEER_VERIFY_MAX_TOKENS`), none where the cap holds no request."""
    pl = load("atom.model_ops.spec_sampling.verify.peer_logits")
    if cap is None:
        monkeypatch.delenv("ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS", raising=False)
        want = min(race_tokens, pl.PEER_VERIFY_MAX_TOKENS)
        want = want if want >= 6 else 0
    else:
        monkeypatch.setenv("ATOM_SPEC_LOSSLESS_PEER_VERIFY_MAX_TOKENS", cap)
    assert pl.peer_verify_max_tokens(race_tokens, 6) == want


def test_the_default_cap_takes_the_races_largest_verify(load):
    """The default cap (measured, module doc): with each rank's statistics
    pushed, the race's largest verify (16 requests, 96 tokens at 5 drafts)
    reads the shards in place."""
    pl = load("atom.model_ops.spec_sampling.verify.peer_logits")
    assert pl.PEER_VERIFY_MAX_TOKENS >= 96


def test_a_gathered_verify_is_viewed_as_the_peer_shards(load):
    """`shard_view`: with a peer buffer, gathered ``(tokens, 1, vocab)``
    logits become the ``(tokens, tp, vocab / tp)`` view of the same memory;
    without one, the buffer's own logits, or a DP head's shards: as given."""
    pl = load("atom.model_ops.spec_sampling.verify.peer_logits")
    peer = _Peer(tp_size=8)
    gathered = torch.arange(3 * 64, dtype=torch.float32).view(3, 1, 64)
    view = pl.shard_view(gathered, peer)
    assert view.shape == (3, 8, 8) and view.stride() == (64, 8, 1)
    assert view.data_ptr() == gathered.data_ptr()
    assert torch.equal(view.reshape(3, 64), gathered.reshape(3, 64))
    assert pl.shard_view(gathered, None) is gathered
    sharded = gathered.view(3, 8, 8)
    assert pl.shard_view(sharded, peer) is sharded
    marker = object()
    assert pl.shard_view(marker, peer) is marker


@pytest.mark.parametrize("armed", [False, True])
def test_the_ratio_verify_takes_the_shard_view(load, monkeypatch, armed):
    """`RejectionSampler._verify_by_ratio` hands the verify the per-shard
    view of gathered logits where the drafter has a peer buffer, the logits
    as they are where it has none; the drafter's pass after it
    (`after_ratio_verify`, the race's) the logits as the head left them."""
    rs = load("atom.model_ops.rejection_sampler")
    seen, after = [], []
    monkeypatch.setattr(rs, "ratio_verify", lambda *args: seen.append(args[4]))

    class _Ratio(SimpleNamespace):
        def _replace(self, **kw):
            return self

    lossless = SimpleNamespace(
        verify_inputs=lambda bs, sampling: _Ratio(),
        after_ratio_verify=lambda *args: after.append(args[1]),
        peer_logits=_Peer(tp_size=8) if armed else None,
    )
    sampler = SimpleNamespace(_ratio_scratch=None, _ratio_synthetic_rates=None)
    metadata = SimpleNamespace(
        cu_num_draft_tokens=torch.zeros(2, dtype=torch.int32),
        num_spec_steps=5,
        input_ids=None,
    )
    logits = torch.zeros(12, 1, 64)
    rs.RejectionSampler._verify_by_ratio(sampler, metadata, logits, None, lossless)
    (got,) = seen
    if armed:
        assert got.shape == (12, 8, 8) and got.data_ptr() == logits.data_ptr()
    else:
        assert got is logits
    (handed,) = after
    assert handed is logits


def test_the_race_warmup_builds_the_peer_layout_too(load, monkeypatch):
    """`race_verify_warmup` given the peer buffer runs the race pass on its
    layout (the rank's own shard, at its row stride) beside the gathered
    one, so neither layout's first verify compiles while the peers wait."""
    rv = load("atom.model_ops.spec_sampling.verify.race_verify")
    seen = []
    monkeypatch.setattr(
        rv, "race_verify_fixup", lambda out, outcome, logits, *rest: seen.append(logits)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    peer_view = object()
    warmed = []

    class _Buffer:
        def warmup_logits(self, num_tokens):
            warmed.append(num_tokens)
            return peer_view

    work = SimpleNamespace(num_spec_steps=5, vocab_shard=16)
    for buffer in (None, _Buffer()):
        seen.clear()
        rv.race_verify_warmup(work, object(), 1, 8, False, "cpu", peer_logits=buffer)
        # with and without forced acceptance, each layout
        assert len(seen) == (2 if buffer is None else 4)
        assert all(logits.shape == (6, 1, 16 * 8) for logits in seen[:2])
        assert seen[2:] == ([] if buffer is None else [peer_view] * 2)
    assert warmed == [6]


def _stub_verify_launches(rv, monkeypatch, push):
    """`ratio_verify`'s launches and recordings stubbed: a recording a list
    of the launches made inside it, its plan's fire their replay; every
    launch, fire and ``push.sync`` noted in the returned events, a launch
    with the statistics regions its work held and whether a recording was
    open. The logits' layout has ``push``."""
    events, open_recordings = [], []

    class _Plan:
        def __init__(self, launches):
            self.launches = launches

        def fire(self, values):
            events.extend(("fire", name, stats) for name, stats in self.launches)

    class _Recording:
        def __init__(self):
            self.launches = []

        def plan(self):
            return _Plan(list(self.launches))

    @contextmanager
    def recording():
        rec = _Recording()
        open_recordings.append(rec)
        try:
            yield rec
        finally:
            open_recordings.pop()

    def launcher(name):
        def launch(layout, batch, values, launch, work):
            assert layout.push is push and values == "values" and launch == "launch"
            assert work.renorm == "renorm" and work.floor == "floor"
            events.append((name, work.stats, bool(open_recordings)))
            open_recordings[-1].launches.append((name, work.stats))

        return launch

    monkeypatch.setattr(rv, "launch_replay", SimpleNamespace(recording=recording))
    monkeypatch.setattr(
        rv, "logit_layout", lambda logits, tile: SimpleNamespace(push=push)
    )
    monkeypatch.setattr(rv, "_launch_stats", launcher("stats"))
    monkeypatch.setattr(rv, "_launch_rest", launcher("rest"))
    if push is not None:
        push.sync = lambda: events.append(("sync", bool(open_recordings)))
    return events


def _verify_batch(rv, scratch_stats):
    """A batch whose scratch's work holds ``scratch_stats``."""
    work = rv.VerifyWork(scratch_stats, "renorm", "floor", "sync words")
    return SimpleNamespace(ratio=SimpleNamespace(scratch=SimpleNamespace(work=work)))


def test_a_pushed_verify_records_its_statistics_then_the_wait_then_the_rest(
    load, monkeypatch
):
    """`_record_verify` over logits with a statistics push: the statistics
    recorded alone, the ranks' flag wait (``push.sync``) outside any
    recording, then the renorm and the chain recorded apart; both parts over
    the push's regions, never the scratch's. The plan holds the two parts
    with the wait between, and `VerifyPlan.fire` replays the statistics,
    waits, then replays the rest: no rank reads a peer's statistics before
    they are in."""
    rv = load("atom.model_ops.spec_sampling.verify.ratio_verify")
    scratch_stats, push_stats = object(), object()
    push = SimpleNamespace(stats=push_stats)
    events = _stub_verify_launches(rv, monkeypatch, push)

    plan = rv._record_verify(
        "logits", _verify_batch(rv, scratch_stats), "values", "launch"
    )
    assert events == [
        ("stats", push_stats, True),
        ("sync", False),
        ("rest", push_stats, True),
    ]
    assert plan.launches.launches == [("stats", push_stats)]
    assert plan.rest.launches == [("rest", push_stats)]
    assert plan.between is push.sync and not plan.checked

    events.clear()
    plan.fire("values")
    assert events == [
        ("fire", "stats", push_stats),
        ("sync", False),
        ("fire", "rest", push_stats),
    ]


def test_a_verify_without_a_push_records_one_part_and_fires_it_once(load, monkeypatch):
    """`_record_verify` without a push: the statistics and the rest in one
    recording over the scratch's regions, no wait, a plan of one part; its
    fire replays them once."""
    rv = load("atom.model_ops.spec_sampling.verify.ratio_verify")
    scratch_stats = object()
    events = _stub_verify_launches(rv, monkeypatch, None)

    plan = rv._record_verify(
        "logits", _verify_batch(rv, scratch_stats), "values", "launch"
    )
    assert events == [("stats", scratch_stats, True), ("rest", scratch_stats, True)]
    assert plan.launches.launches == [("stats", scratch_stats), ("rest", scratch_stats)]
    assert plan.rest is None and plan.between is None and not plan.checked

    events.clear()
    plan.fire("values")
    assert events == [("fire", "stats", scratch_stats), ("fire", "rest", scratch_stats)]
