# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ATOM Project Contributors
"""A request that asks for all of `max_model_len` stays in its block table.

The builders' tables have `max_model_len / block size` columns, a block fewer
where backend pages are smaller than a block and the context is uneven. A step
runs its whole verify and draft width, so the last ones reach past the last token
the request may emit: past the last column, `BlockTableState.prepare` raises and
the rank ends. Past the context, the sparse indexers' score planes end too, however
wide the table is. These drive the real schedulers and BlockManager to the end of the
request and publish every forward's rows into a table of the builders' width.
"""

import copy
import logging
import pickle
import queue
from types import SimpleNamespace

import numpy as np
import pytest
from aiter_stub import atom_without_aiter
from conftest import MockConfig

from atom.model_engine.scheduler import (
    DecodeScheduler,
    PrefillScheduler,
    ScheduledBatchOutput,
    Scheduler,
)
from atom.model_engine.sequence import Sequence
from atom.sampling_params import SamplingParams
from atom.utils.block_tables import BlockTableState

BLOCK = 16
LIMIT = 6 * BLOCK
# (draft tokens, block drafter's architecture, positions a step reaches past the
# last token under deferred output; without drafts that token is never fed)
DRAFTERS = [
    (0, None, -1),
    (1, None, 1),
    (2, None, 4),
    (3, None, 7),
    (7, "DSparkModel", 20),
    (7, "DFlash2DraftModel", 21),  # its block writes the anchor too
]
# (draft tokens, architecture, positions a draft round writes past its context)
ROUNDS = [
    (0, None, 0),
    (1, None, 0),
    (2, None, 1),
    (3, None, 2),
    (7, "DSparkModel", 7),
    (7, "DFlash2DraftModel", 8),
]

# (scheduler, deferred output: off under pipeline parallelism); RapidServe defers
SCHEDULERS = [(Scheduler, True), (Scheduler, False), (DecodeScheduler, True)]


def make(cls, k, block_arch, limit, deferred=True, columns=None, dcp=1):
    spec = SimpleNamespace(
        num_speculative_tokens=k,
        use_dspark=lambda: block_arch is not None,
        draft_model_hf_config=SimpleNamespace(architectures=[block_arch]),
    )
    sched = cls(
        MockConfig(
            speculative_config=spec if k else None,
            kv_cache_block_size=BLOCK,
            num_kvcache_blocks=64,
            max_model_len=limit,
            max_num_batched_tokens=4 * limit,
            block_table_cols=columns,
            pipeline_parallel_size=1 if deferred else 2,
            decode_context_parallel_size=dcp,
        )
    )
    assert sched.is_deferred_out is deferred
    return sched


def request(prompt_len, max_tokens, k):
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    return Sequence(list(range(prompt_len)), BLOCK, params, num_draft_tokens=k)


def block_table(sched):
    columns = sched.config.block_table_cols or -(-sched.max_model_len // BLOCK)
    buffer = SimpleNamespace(
        np=np.zeros((1, columns), np.int32), gpu=None, acquire_write=lambda: None
    )
    return BlockTableState(buffer)


def serve(sched, seq, k, accept, admit="extend"):
    """Run ``seq`` to its end, the i-th verify emitting ``accept(i)`` tokens."""
    table = block_table(sched)
    deferred = sched.is_deferred_out

    def output(tokens=0, rejected=0):
        return ScheduledBatchOutput(
            [seq.id] if tokens else [],
            [(7,) * tokens] if tokens else [],
            np.array([rejected]),
            np.array([max(0, tokens - 1)]),
            np.zeros((1, k), np.int32) if k else None,
            is_deferred_out=deferred,
        )

    if admit == "add":
        sched.add(seq)
    else:  # what the engines call
        sched.extend([seq])
    if isinstance(sched, DecodeScheduler):  # RapidServe: another process prefills
        assert sched.allocate_waiting() == [seq]
        sched.on_prefill_done(seq.id, seq.num_prompt_tokens, 7)
    owed, verifies = output(), 0
    for _ in range(8 * sched.max_model_len):
        if not sum(sched.get_request_counts()):
            return
        step = sched.schedule()
        if step is None or not step[1]:
            sched.postprocess([], owed, batch=None)
            owed = output()
            continue
        batch, active = step
        table.prepare(batch.block_tables)
        assert len(seq) + sched.draft_lookahead <= sched.max_model_len
        tokens = 1
        if not batch.total_seqs_num_prefill:
            tokens, verifies = accept(verifies), verifies + 1
        now = output(tokens, k + 1 - tokens if batch.total_seqs_num_decode else 0)
        sched.postprocess(list(active.values()), owed if deferred else now, batch=batch)
        owed = now if deferred else output()
    raise AssertionError("the request never ended")


def ends(cls, k, block_arch, reach, deferred=True, limit=LIMIT):
    """`(reach past the last token, longest prompt)` of a scheduler whose steps have
    ``limit`` positions. Undeferred, a step reaches its verify's width and the
    draft round past the last token. RapidServe has no in-flight hold, and its
    prefill's token does not end a request."""
    if not deferred and k:
        reach = k + {(k, arch): room for k, arch, room in ROUNDS}[k, block_arch]
    if cls is DecodeScheduler:
        return reach + 1, limit - (reach + 3)
    return reach, limit - 1


@pytest.mark.parametrize("admit", ["extend", "add"])
@pytest.mark.parametrize("cls, deferred", SCHEDULERS)
@pytest.mark.parametrize("limit", [LIMIT, LIMIT - 1])
@pytest.mark.parametrize("k, block_arch, reach", DRAFTERS)
def test_a_request_for_the_whole_context_ends_inside_the_table(
    admit, cls, deferred, limit, k, block_arch, reach
):
    """Every phase of the last blocks, fully accepted, rejected and mixed. The
    request gives up the reach of a step, also where its last block has spare
    positions past the context, and nothing without drafts."""
    reach, longest = ends(cls, k, block_arch, reach, deferred, limit)
    for accept in (lambda i: k + 1, lambda i: 1, lambda i: 1 + i % (k + 1)):
        for prompt_len in range(limit - 2 * reach - 6, min(limit - reach, longest + 1)):
            if prompt_len >= limit:
                continue
            sched = make(cls, k, block_arch, limit, deferred)
            asked = limit - prompt_len
            seq = request(prompt_len, asked, k)
            serve(sched, seq, k, accept, admit)
            assert seq.num_completion_tokens == seq.max_tokens
            assert seq.max_tokens == max(1, min(asked, limit - reach - prompt_len))
            assert k or seq.max_tokens == asked


@pytest.mark.parametrize("k, block_arch, reach", DRAFTERS)
def test_a_request_that_leaves_a_steps_reach_is_not_shortened(
    k, block_arch, reach, caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("atom"), "propagate", True)
    sched = make(Scheduler, k, block_arch, LIMIT)
    seq = request(LIMIT - max(reach, 0) - 9, 9, k)
    with caplog.at_level(logging.DEBUG, logger="atom"):
        serve(sched, seq, k, lambda i: k + 1)
    assert seq.num_completion_tokens == 9
    assert "max_tokens" not in caplog.text


@pytest.mark.parametrize("cls, deferred", SCHEDULERS)
@pytest.mark.parametrize("k, block_arch, reach", DRAFTERS)
def test_an_uneven_context_of_small_pages_ends_inside_its_shorter_table(
    cls, deferred, k, block_arch, reach
):
    """With backend pages smaller than a block, `block_table_columns` rounds an
    uneven context down: the table the runner reports is a block short of it,
    with drafts or without."""
    with atom_without_aiter() as load:
        backends = load("atom.model_ops.attentions.backends")
        hf_config = SimpleNamespace(model_type="llama", architectures=[])
        columns = backends.block_table_columns(LIMIT + 5, 1, BLOCK, hf_config)
    assert columns * BLOCK == LIMIT
    reach, _ = ends(cls, k, block_arch, reach, deferred)
    longest = make(cls, k, block_arch, LIMIT + 5, columns=columns).max_prompt_tokens
    for prompt_len in range(LIMIT - 2 * reach - 6, longest + 1):
        sched = make(cls, k, block_arch, LIMIT + 5, deferred, columns)
        seq = request(prompt_len, LIMIT + 5 - prompt_len, k)
        serve(sched, seq, k, lambda i: k + 1)
        assert seq.num_completion_tokens == max(1, LIMIT - reach - prompt_len)
    refused = sched._unschedulable_reason(request(longest + 1, 1, k))
    assert refused and "no positions left" in refused


@pytest.mark.parametrize("k, block_arch, reach", DRAFTERS)
def test_a_table_wider_than_the_context_changes_no_limit(k, block_arch, reach):
    """A scorer may pad the builder's table; positions past the context are no
    room for a step."""
    own = make(Scheduler, k, block_arch, LIMIT)
    wide = make(Scheduler, k, block_arch, LIMIT, columns=LIMIT // BLOCK + 4)
    assert wide.max_prompt_tokens == own.max_prompt_tokens
    seq = request(LIMIT - 40, 40, k)
    wide.extend([seq])
    assert seq.max_tokens == min(40, 40 - reach)


@pytest.mark.parametrize("k, block_arch, reach", DRAFTERS)
def test_context_parallel_ranks_share_a_row_of_the_table(k, block_arch, reach):
    """A column is a block on each rank, so a table a block short of the context
    on one rank holds it on two: the context is the limit."""
    limit = LIMIT + 5
    sched = make(Scheduler, k, block_arch, limit, columns=LIMIT // BLOCK, dcp=2)
    seq = request(limit - 40, 40, k)
    sched.extend([seq])
    assert seq.max_tokens == min(40, 40 - reach)
    assert sched.max_prompt_tokens == limit - sched.draft_lookahead


def test_a_rapidserve_decode_runner_reports_the_table_width():
    """It sizes no pool of its own, so it answers `get_num_blocks` itself."""
    with atom_without_aiter() as load:
        model_runner = load("atom.model_engine.model_runner")
        runner = object.__new__(model_runner.RapidServeModelRunner)
        runner.config = SimpleNamespace(disagg_is_decode=True)
        runner.attn_metadata_builder = SimpleNamespace(
            block_table_cols=6,
            state_owner=None,
            state_transfer=lambda: model_runner.StateRuntime().transfer,
        )
        assert runner.get_num_blocks()["block_table_cols"] == 6


def test_the_engine_takes_the_table_width_the_runner_reports():
    with atom_without_aiter() as load:
        engine_core = load("atom.model_engine.engine_core")
        core = object.__new__(engine_core.EngineCore)
        config = SimpleNamespace()
        wire = engine_core.StateRuntime().to_wire()
        core._take_block_info(config, {"block_table_cols": 6, "state_runtime": wire})
    assert config.block_table_cols == 6


@pytest.mark.parametrize("k, block_arch, room", ROUNDS)
def test_a_prompt_without_room_for_its_draft_round_is_refused(k, block_arch, room):
    """The prefill's draft round alone would leave the table. The front end
    refuses the same prompts, by the limit the engine reports."""
    sched = make(Scheduler, k, block_arch, LIMIT)
    assert sched.max_prompt_tokens == LIMIT - room
    seq = request(LIMIT - room, 1, k)
    serve(sched, seq, k, lambda i: k + 1)
    assert seq.num_completion_tokens == 1
    longer = request(LIMIT - room + 1, 1, k)
    assert "max_model_len" in sched._unschedulable_reason(longer)


@pytest.mark.parametrize("k, block_arch, room", ROUNDS)
def test_a_received_prompt_keeps_room_for_the_decode_it_always_runs(
    k, block_arch, room
):
    """A P/D consumer starts with the producer's first token and verifies once
    whatever `max_tokens` is: each prompt it takes stays in the table."""
    limit = LIMIT - (1 + k + room)
    for prompt_len in range(limit - 2, LIMIT + 1):
        sched = make(Scheduler, k, block_arch, LIMIT)
        seq = request(prompt_len, 1, k)
        seq.kv_transfer_params = {"do_remote_prefill": True, "first_token_id": 7}
        refused = sched._unschedulable_reason(seq) is not None
        assert refused == (prompt_len > limit)
        if not refused:
            sched.block_manager.allocate(seq)
            sched._schedule_first_decode_after_remote_kv(seq)
            batch, _ = sched.schedule()
            assert batch.total_seqs_num_decode == 1
            block_table(sched).prepare(batch.block_tables)
    for role in ("kv_consumer", "kv_both"):
        sched.config.kv_transfer_config = {"kv_role": role}
        assert sched.max_prompt_tokens == limit


@pytest.mark.parametrize("k, block_arch, reach", DRAFTERS)
def test_rapidserve_refuses_the_first_prompt_its_two_decodes_do_not_fit(
    k, block_arch, reach
):
    """A request of one token decodes twice there. The longest prompt it reports
    stays in the table; one more is finished without blocks, and the requests
    behind it go on."""
    _, limit = ends(DecodeScheduler, k, block_arch, reach)
    sched = make(DecodeScheduler, k, block_arch, LIMIT)
    assert sched.max_prompt_tokens == limit
    serve(sched, request(limit, 1, k), k, lambda i: k + 1)
    longer, behind = request(limit + 1, 1, k), request(9, 1, k)
    sched.extend([longer, behind])
    assert sched.allocate_waiting() == [behind]
    assert sched.take_rejected() == [longer]
    assert longer.leave_reason.startswith("unschedulable: ")
    assert not longer.block_table
    assert not sched.deferred_free_blocks


def test_rapidserve_answers_a_refused_request_and_drops_the_prefills_copy(
    caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("atom"), "propagate", True)
    with atom_without_aiter() as load:
        engine_core = load("atom.model_engine.engine_core")
        types = load("atom.model_engine.disagg_types")
        decode = object.__new__(engine_core.DecodeEngineCore)
        decode.scheduler = make(DecodeScheduler, 0, None, LIMIT)
        released = []
        decode._release_request_resources = released.append
        decode.input_queue, decode.output_queue = queue.Queue(), queue.Queue()
        sent = []
        decode._d2p_sock = SimpleNamespace(send=lambda raw: sent.append(raw))
        refused, taken = request(LIMIT, 1, 0), request(9, 1, 0)
        decode.input_queue.put([refused, taken])
        with caplog.at_level(logging.INFO, logger="atom"):
            assert decode.pull_and_process_input_queue() is False
        assert f"seq {refused.id} refused" in caplog.text
        assert caplog.text.count("waiting for prefill") == 1
        assert decode.output_queue.get_nowait() == [refused]
        assert released == [[refused]]

        prefill = object.__new__(engine_core.PrefillEngineCore)
        prefill.scheduler = PrefillScheduler(MockConfig(), disagg_cu_shm_name="")
        copies = [copy.copy(seq) for seq in (refused, taken)]
        for seq in copies:
            seq.block_table = []
        prefill.scheduler.extend(copies)
        assignments = [pickle.loads(raw)[1] for raw in sent]
        assert all(
            type(a).__name__ == types.BlockAssignment.__name__ for a in assignments
        )
        prefill._pending_assignments = {a.seq_id: a for a in assignments}
        prefill._apply_pending_assignments()
        assert [seq.id for seq in prefill.scheduler.waiting] == [taken.id]
        assert prefill.scheduler.waiting[0].block_table


def test_a_preempted_request_is_not_refused_for_what_it_has_emitted():
    """A P/D receive recomputes locally: its tokens may pass the limit of a
    received prompt, and `max_tokens` made room for them."""
    sched = make(Scheduler, 0, None, LIMIT + 5, columns=LIMIT // BLOCK)
    seq = request(LIMIT - 4, 9, 0)
    seq.kv_transfer_params = {"do_remote_prefill": True, "first_token_id": 7}
    sched.extend([seq])
    for _ in range(seq.max_tokens - 1):
        seq.append_token(7)
    assert seq.num_tokens == LIMIT
    assert sched._unschedulable_reason(seq) is None


def test_the_front_end_answers_a_refused_prompt_with_an_error(monkeypatch):
    """Not with an empty answer that looks finished."""
    from atom.entrypoints.openai import api_server

    sched = make(Scheduler, 7, "DSparkModel", LIMIT)
    limit = sched.max_prompt_tokens
    monkeypatch.setattr(api_server, "_get_engine_max_model_len", lambda: LIMIT)
    monkeypatch.setattr(api_server, "_get_engine_max_pool_tokens", lambda: limit)
    api_server._validate_sequence_context_length(request(limit, 1, 7))
    with pytest.raises(api_server.ContextLengthError, match="its steps need"):
        api_server._validate_sequence_context_length(request(limit + 1, 1, 7))


@pytest.mark.parametrize("k, block_arch, room", ROUNDS)
def test_the_engine_reports_a_pool_smaller_than_the_context(k, block_arch, room):
    sched = make(Scheduler, k, block_arch, 2 * 64 * BLOCK)
    pool = sched.block_manager.max_pool_tokens
    assert pool < 2 * 64 * BLOCK - room
    assert sched.max_prompt_tokens == pool
