# SPDX-License-Identifier: MIT
"""Every KV position an MTP step writes is allocated before its forward.

A forward writes the target's tokens and then the draft round's. With
`k = num_speculative_tokens`, `EagleProposer._propose` runs `k - 1` draft
mid-steps after step 0, each bumping `context_lens` and writing one token at
`context_lens - 1`; the builders' slot for it is
`block_tables[row, pos // B] * B + pos % B`. So a forward whose target context
ends at `C` writes up to `C + k - 2`, where

  prefill: `C` is the chunk end (`batch.context_lens`), and
  decode:  `C = batch.context_lens - num_rejected` of the previous verify
           (`AiterAttentionMetadataBuilder.prepare_decode`); the target writes
           `[C - k - 1, C)`.

A position whose block column is past the row's allocated blocks reads 0 from
the zeroed block-table tail, and the write lands in physical block 0.
Checking `append_blocks_needed` against the pool for the step is not the same
as `may_append` allocating it -- the original probe below is that gap.

These drive the real Scheduler / BlockManager through prefill and decode with
deferred output (the default) and check the runner's arithmetic against the
block table each forward sees.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MockConfig

from atom.model_engine import scheduler
from atom.model_engine.block_manager import BlockManager, draft_kv_lookahead
from atom.model_engine.scheduler import ScheduledBatchOutput, Scheduler
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams


def spec(k, dspark=False):
    return SimpleNamespace(num_speculative_tokens=k, use_dspark=lambda: dspark)


def make_scheduler(k, block, dspark=False, **overrides):
    cfg = {
        "speculative_config": spec(k, dspark),
        "kv_cache_block_size": block,
        "num_kvcache_blocks": 256,
        "max_model_len": 8192,
        "max_num_batched_tokens": 8192,
    }
    cfg.update(overrides)
    return Scheduler(MockConfig(**cfg))


def output(seq, tokens, rejected, k):
    return ScheduledBatchOutput(
        [seq.id],
        [tuple(tokens)],
        np.array([rejected]),
        np.array([max(0, len(tokens) - 1)]),
        np.zeros((1, k), dtype=np.int32),
        is_deferred_out=True,
    )


def run(prompt_len, k, block, accepts, dspark=False):
    """Prefill then one decode per entry of `accepts` (tokens emitted, 1..k+1).

    Returns, per forward, the KV positions the runner writes and the number of
    blocks in the row's table when it does. A serial drafter writes
    `[C, C + k - 1)`; DSpark's block pass writes `anchor + 1 .. anchor + k`
    with `anchor = C - 1`, i.e. `[C, C + k)`.
    """
    sched = make_scheduler(k, block, dspark)
    seq = Sequence(
        list(range(10, 10 + prompt_len)),
        block,
        SamplingParams(max_tokens=10_000, ignore_eos=True),
        num_draft_tokens=k,
    )
    sched.add(seq)
    steps = []
    pending = ScheduledBatchOutput([], [], None, None, None, is_deferred_out=True)
    r_prev = 0
    for acc in [None, *accepts]:
        batch, active = sched.schedule()
        ctx = int(batch.context_lens[0])
        if batch.total_seqs_num_prefill:
            target = range(ctx - int(batch.num_scheduled_tokens[0]), ctx)
            end = ctx
        else:
            end = ctx - r_prev
            target = range(end - k - 1, end)
        draft = range(end, end + k) if dspark else range(end, end + k - 1)
        steps.append(
            SimpleNamespace(
                prefill=bool(batch.total_seqs_num_prefill),
                target=target,
                draft=draft,
                blocks=len(seq.block_table),
            )
        )
        # Deferred output: this forward returns the previous one's tokens.
        sched.postprocess(list(active.values()), pending, batch=batch)
        if acc is None:  # the prefill samples one token and verifies nothing
            pending, r_prev = output(seq, [99], 0, k), 0
        else:
            pending = output(seq, range(200, 200 + acc), k + 1 - acc, k)
            r_prev = k + 1 - acc
    return steps


def unallocated(step, block):
    return [p for p in (*step.target, *step.draft) if p // block >= step.blocks]


# ── The reviewer's probe, on the real functions ─────────────────────────────


def test_room_for_the_step_is_not_the_step_allocated():
    """Length 16, one block: the append room check passes, `may_append` keeps
    the one block. The draft round past position 15 needs block 2."""
    bm = BlockManager(MockConfig(kv_cache_block_size=16, num_kvcache_blocks=8))
    seq = Sequence(list(range(16)), 16)
    bm.allocate(seq)
    assert bm._has_page_units(bm.append_blocks_needed(seq, 4))
    bm.may_append(seq, 4)
    assert len(seq.block_table) == 1
    bm.may_append(seq, 4, lookahead=draft_kv_lookahead(3))
    assert len(seq.block_table) == 2


@pytest.mark.parametrize("k, lookahead", [(0, 0), (1, 0), (2, 1), (3, 2), (5, 4)])
def test_lookahead_is_the_draft_mid_steps(k, lookahead):
    assert draft_kv_lookahead(k) == lookahead


@pytest.mark.parametrize("k", [1, 4, 7])
def test_a_block_drafter_reaches_one_position_further(k):
    """DSpark writes `anchor + 1 .. anchor + k` with `anchor <= C - 1`, i.e.
    through `C + k - 1`: `k` positions past `len(seq)`, not the serial `k - 1`.
    The missing one lands in physical block 0 on a fully accepted step."""
    assert draft_kv_lookahead(k, block_drafter=True) == k
    assert draft_kv_lookahead(k, block_drafter=True) == draft_kv_lookahead(k) + 1


# ── The real scheduler path ─────────────────────────────────────────────────

PATTERNS = {
    "full_accept": lambda k: [k + 1] * 12,
    "full_reject": lambda k: [1] * 12,
    "mixed": lambda k: [k + 1, 1, 2, k + 1, k + 1, 1] * 2,
}


@pytest.mark.parametrize("block", [16, 64, 128])
@pytest.mark.parametrize("k", [1, 2, 3, 5])
@pytest.mark.parametrize("pattern", sorted(PATTERNS))
def test_every_write_of_every_forward_is_allocated(block, k, pattern):
    """Every prompt length across two blocks, so each residue mod the block
    size is the prompt end once: prefill -> first draft round, then decode
    steps that fully accept, fully reject, or mix."""
    crossings = 0
    for prompt_len in range(1, 2 * block + 1):
        for i, step in enumerate(run(prompt_len, k, block, PATTERNS[pattern](k))):
            assert not unallocated(step, block), (
                f"prompt {prompt_len}, forward {i}: {step} writes "
                f"{unallocated(step, block)} past {step.blocks} blocks"
            )
            last = max(step.target.stop, step.draft.stop) - 1
            crossings += last // block > (step.target.stop - 1) // block
    if k > 1:
        # The draft round really did cross into a block past the target's.
        assert crossings > 0


@pytest.mark.parametrize("block", [16, 64, 128])
@pytest.mark.parametrize("k", [1, 4, 7])
@pytest.mark.parametrize("pattern", sorted(PATTERNS))
def test_every_dspark_block_write_is_allocated(block, k, pattern):
    """Same sweep for DSpark, whose block reaches one position further than a
    serial round. With the serial `k - 1` lookahead, a fully accepted step
    whose last block position starts a new block wrote physical block 0."""
    for prompt_len in range(1, 2 * block + 1):
        for i, step in enumerate(
            run(prompt_len, k, block, PATTERNS[pattern](k), dspark=True)
        ):
            assert not unallocated(step, block), (
                f"prompt {prompt_len}, forward {i}: {step} writes "
                f"{unallocated(step, block)} past {step.blocks} blocks"
            )


@pytest.mark.parametrize("k", [2, 3, 5])
def test_prefill_ending_on_a_block_boundary_drafts_into_its_own_block(k):
    """The first draft round runs inside the prefill forward, from the prompt
    end -- which, for a prompt that fills its blocks exactly, is the first
    position of a block nobody allocated before."""
    block = 16
    prefill, first_decode = run(block, k, block, [k + 1])
    assert prefill.prefill and prefill.draft.start == block
    assert prefill.blocks == 2
    assert not unallocated(prefill, block)
    assert not unallocated(first_decode, block)


def test_full_reject_still_allocates_for_the_round_after_full_accept():
    """`C` depends on the previous verify; full accept leaves it at `len(seq)`,
    the case with the most draft positions past the scheduler's length."""
    block, k = 16, 3
    steps = run(13, k, block, [k + 1, 1, k + 1, k + 1, 1, 1])
    assert all(not unallocated(s, block) for s in steps)


# ── Admission charges the lookahead; the guard refuses a missing one ───────


@pytest.mark.parametrize("prefix", [False, True])
def test_admission_charges_the_lookahead_block(prefix):
    """A 16-token prompt at block 16 with k=3 takes two blocks: one for the
    prompt, one for the draft round past it. One free block is not enough."""
    for blocks, admitted in ((1, False), (2, True)):
        sched = make_scheduler(
            3, 16, num_kvcache_blocks=blocks, enable_prefix_caching=prefix
        )
        seq = Sequence(list(range(16)), 16, num_draft_tokens=3)
        sched.add(seq)
        out = sched.schedule()
        if admitted:
            assert out is not None and seq.id in out[1]
            assert len(seq.block_table) == 2
        else:
            assert out is None or seq.id not in out[1]
            assert not seq.block_table


def test_no_lookahead_without_drafts():
    sched = Scheduler(MockConfig(kv_cache_block_size=16, num_kvcache_blocks=8))
    seq = Sequence(list(range(16)), 16)
    sched.add(seq)
    sched.schedule()
    assert sched.draft_lookahead == 0
    assert len(seq.block_table) == 1


def test_a_path_that_skips_the_lookahead_fails_loudly(monkeypatch):
    sched = make_scheduler(3, 16)
    seq = Sequence(list(range(16)), 16, num_draft_tokens=3)
    sched.add(seq)
    monkeypatch.setattr(
        sched, "_allocate_prefill_draft_lookahead", lambda seq: None, raising=True
    )
    with pytest.raises(RuntimeError, match="would land in block 0"):
        sched.schedule()


# ── The end of the model length: a forward's block-table row ends there ─────


def serve(sched, seq, accept):
    """Run `seq` to its end over `sched`, `accept(k)` tokens landing for each decode;
    the tokens its longest block table held, how far a forward reached and what it
    emitted. Deferred, a forward returns the tokens of the one before it."""
    k, idle, deferred = sched.mtp_k, 0, sched.is_deferred_out
    pending = nothing = ScheduledBatchOutput([], [], None, None, None, deferred)
    held, reached = 0, 0
    sched.add(seq)
    while idle < 5:
        scheduled = sched.schedule()
        batch, active = scheduled or (None, {})
        ran = seq.id in active
        idle = 0 if ran else idle + 1
        made = nothing
        if ran:
            held = max(held, len(seq.block_table) * sched.block_manager.block_size)
            reached = max(reached, len(seq) + sched.draft_lookahead)
            # The prefill samples one token and verifies nothing.
            landed = 1 if batch.total_seqs_num_prefill else accept(k)
            rejected = 0 if batch.total_seqs_num_prefill else k + 1 - landed
            made = output(seq, range(200, 200 + landed), rejected, k)
            made.is_deferred_out = deferred
        landing, pending = (pending if deferred else made), made
        if sched.postprocess(list(active.values()), landing, batch=batch):
            return held, reached, seq.num_finalized_tokens - seq.num_prompt_tokens
    raise AssertionError("the request did not end")


ACCEPTS = {"full": lambda k: k + 1, "none": lambda k: 1, "half": lambda k: 1 + k // 2}


@pytest.mark.parametrize("deferred", [True, False], ids=["deferred", "at_once"])
@pytest.mark.parametrize("accept", sorted(ACCEPTS))
@pytest.mark.parametrize("k, dspark", [(1, False), (3, False), (1, True), (6, True)])
def test_a_drafted_request_ends_before_its_row_does(
    monkeypatch, k, dspark, accept, deferred
):
    """A table of 256 tokens. Without the cap a forward near its end asks for a block
    the row has no column for, and `BlockTableState.prepare` stops the server."""
    monkeypatch.setattr(scheduler, "defers_output", lambda *a: deferred)
    block, model_len, furthest = 64, 256, -1
    # The verify windows not landed yet, none for the prefill's token, one for the
    # second, two from then on, and the draft round behind them. Output read at once
    # leaves one, with a slot for the token its forward adds.
    round_ = draft_kv_lookahead(k, block_drafter=dspark)
    most_windows, width = (2, k) if deferred else (1, k + 1)
    past = lambda n: min(n - 1, most_windows) * width + round_ - 1
    for room in range(1, 4 * k + 6):
        prompt = model_len - room
        sched = make_scheduler(k, block, dspark, max_model_len=model_len)
        seq = Sequence(
            list(range(10, 10 + prompt)),
            block,
            SamplingParams(max_tokens=room, ignore_eos=True),
            num_draft_tokens=k,
        )
        most = [n for n in range(1, room + 1) if prompt + n + past(n) <= model_len]
        if not most:
            sched.add(seq)
            assert "no room for the drafts" in sched._unschedulable_reason(seq)
            assert not (sched.schedule() or (None, None))[1]
            assert [s.id for s in sched.take_rejected()] == [seq.id]
            continue
        held, reached, emitted = serve(sched, seq, ACCEPTS[accept])
        assert held <= model_len and reached <= prompt + most[-1] + past(most[-1])
        assert emitted == seq.max_tokens == most[-1]
        furthest = max(furthest, reached)
    # The bound is met: a cap a token higher would let a forward past the row.
    assert furthest == model_len or accept == "half"


def test_a_request_that_fits_keeps_its_limit():
    """One token more, and the last one is not emitted."""
    for asked, kept in ((8192 - 100 - 17, 8192 - 100 - 17), (8192 - 100 - 16, 8075)):
        sched = make_scheduler(6, 64, dspark=True)
        params = SamplingParams(max_tokens=asked, ignore_eos=True)
        seq = Sequence(list(range(100)), 64, params, num_draft_tokens=6)
        sched.extend([seq])
        assert seq.max_tokens == kept


def test_without_drafts_a_request_runs_to_the_model_length():
    sched = Scheduler(MockConfig(kv_cache_block_size=16, max_model_len=64))
    seq = Sequence(list(range(60)), 16, SamplingParams(max_tokens=4))
    sched.add(seq)
    assert seq.max_tokens == 4 and sched._unschedulable_reason(seq) is None


@pytest.mark.parametrize("asked", [1, 2, 3, 40])
@pytest.mark.parametrize("room", range(8, 26))
def test_a_received_request_fits_from_its_first_decode_on(room, asked):
    """A P/D consumer's first forward verifies a window behind the producer's token,
    even where that token is all the request asks for."""
    model_len, k = 256, 6
    sched = make_scheduler(k, 64, dspark=True, max_model_len=model_len)
    params = SamplingParams(max_tokens=min(asked, room), ignore_eos=True)
    seq = Sequence(
        list(range(model_len - room)),
        64,
        params,
        num_draft_tokens=k,
        kv_transfer_params={"do_remote_prefill": True, "first_token_id": 7},
    )
    sched.add(seq)
    reach = model_len - room + 1 + k + sched.draft_lookahead
    if reach > model_len:
        assert "no room for the drafts" in sched._unschedulable_reason(seq)
        return
    assert sched._unschedulable_reason(seq) is None
    sched._schedule_first_decode_after_remote_kv(seq)
    # The producer's token and the window: what the first forward runs on.
    assert len(seq) + sched.draft_lookahead == reach <= model_len
    assert sched._drafted_reach(seq, seq.max_tokens) <= model_len


@pytest.mark.parametrize("deferred", [True, False], ids=["deferred", "at_once"])
@pytest.mark.parametrize("dspark", [False, True], ids=["serial", "dspark"])
def test_a_producer_turns_away_what_its_consumer_would(monkeypatch, dspark, deferred):
    """It hands a request off and holds it until it is pulled. A consumer that has no
    room for the first window pulls nothing, and the seat would be lost. The producer
    verifies no draft itself but holds the drafter, so it can tell."""
    monkeypatch.setattr(scheduler, "defers_output", lambda *a: deferred)
    no_connector = lambda *a: None
    monkeypatch.setattr("atom.utils.forward_context.get_kvconnector", no_connector)
    model_len, k = 256, 6
    producer = make_scheduler(
        k,
        64,
        dspark,
        max_model_len=model_len,
        kv_transfer_config={"kv_connector": "mooncake", "kv_role": "kv_producer"},
    )
    consumer = make_scheduler(k, 64, dspark, max_model_len=model_len)
    assert producer.mtp_k == 0 and consumer.mtp_k == k

    def refused(engine, side):
        """The distances from the model length at which it turns a prompt away."""
        rooms = []
        for room in range(1, 30):
            seq = Sequence(
                list(range(model_len - room)),
                64,
                SamplingParams(max_tokens=1),
                num_draft_tokens=k,
                kv_transfer_params={side: True},
            )
            engine.add(seq)
            if engine._unschedulable_reason(seq) is not None:
                rooms.append(room)
        return rooms

    # The token of the producer, the window and the draft round behind it.
    needed = 1 + k + draft_kv_lookahead(k, block_drafter=dspark)
    assert refused(producer, "do_remote_decode") == [*range(1, needed)]
    assert refused(consumer, "do_remote_prefill") == [*range(1, needed)]
    # A prompt it answers itself has no drafts behind it.
    alone = Sequence(list(range(model_len - 1)), 64, SamplingParams(max_tokens=1))
    producer.add(alone)
    assert producer._unschedulable_reason(alone) is None
