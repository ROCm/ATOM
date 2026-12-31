# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Requests up to `max_model_len`: a step writes past the last token they may emit."""

import pickle
import queue
from unittest.mock import MagicMock, Mock

import pytest
from aiter_stub import atom_without_aiter
from test_mtp_draft_kv_allocation import drive, make_scheduler, request

from atom.model_engine.scheduler import DecodeScheduler


@pytest.mark.parametrize(
    "k, dspark, stages, reach",  # with two pipeline stages output is not deferred
    [(2, False, 1, 4), (2, False, 2, 3), (7, True, 1, 20), (7, True, 2, 14)],
)
def test_a_request_for_the_whole_context_ends_in_the_table(k, dspark, stages, reach):
    config = {"max_model_len": 96, "pipeline_parallel_size": stages}
    for prompt_len in range(50, 51 + k):  # each phase of the last verify
        room = 96 - reach - prompt_len
        for emitted, asked in ((k + 1, 96 - prompt_len), (1, 96 - prompt_len), (1, 9)):
            sched = make_scheduler(k, 16, dspark, **config)
            seq = request(prompt_len, k, max_tokens=asked)
            drive(sched, seq, k, [emitted] * 96, dspark)
            assert seq.num_completion_tokens == min(asked, room)
        batched = request(prompt_len, k, max_tokens=96 - prompt_len)
        sched.extend([batched])
        assert batched.max_tokens == room


@pytest.mark.parametrize("k, dspark, longest", [(2, False, 95), (7, True, 89)])
def test_a_prompt_without_room_for_its_draft_round_is_refused(k, dspark, longest):
    sched = make_scheduler(k, 16, dspark, max_model_len=96)
    seq = request(longest, k, max_tokens=1)
    drive(sched, seq, k, [1] * 9, dspark)
    assert seq.max_tokens == seq.num_completion_tokens == 1
    assert sched.max_prompt_tokens == longest
    assert sched._unschedulable_reason(request(longest + 1, k))
    small = make_scheduler(k, 16, dspark, max_model_len=96, num_kvcache_blocks=4)
    assert small.max_prompt_tokens == small.block_manager.max_pool_tokens < longest


@pytest.mark.parametrize("dcp, end", [(1, 96), (2, 101)])
@pytest.mark.parametrize("k, stages, reach", [(0, 1, -1), (0, 2, -1), (2, 1, 4)])
def test_an_uneven_context_ends_at_its_shorter_table(k, stages, reach, dcp, end):
    # Small backend pages round the table down; a column is a block on each DCP rank.
    config = {"decode_context_parallel_size": dcp, "pipeline_parallel_size": stages}
    sched = make_scheduler(k, 16, max_model_len=101, block_table_cols=6, **config)
    seq = request(60, k, max_tokens=41)
    drive(sched, seq, k, [k + 1] * 96)
    assert seq.num_completion_tokens == min(41, end - reach - 60)


@pytest.mark.parametrize("k, dspark, longest", [(2, False, 92), (7, True, 81)])
def test_a_received_prompt_keeps_room_for_the_decode_it_always_runs(k, dspark, longest):
    sched = make_scheduler(k, 16, dspark, max_model_len=96)
    sched.config.kv_transfer_config = {"kv_role": "kv_consumer"}
    assert sched.max_prompt_tokens == longest
    taken, longer = (request(n, k, max_tokens=1) for n in (longest, longest + 1))
    for seq in (taken, longer):
        seq.kv_transfer_params = {"do_remote_prefill": True, "first_token_id": 7}
    assert sched._unschedulable_reason(longer)
    sched.block_manager.allocate(taken)
    sched._schedule_first_decode_after_remote_kv(taken)
    sched.schedule()
    assert len(taken.block_table) == 6
    # A preempted request recomputes what it has emitted.
    assert taken.num_tokens > longest and not sched._unschedulable_reason(taken)


def test_rapidserve_refuses_a_prompt_and_the_prefill_drops_its_copy():
    with atom_without_aiter() as load:
        module = load("atom.model_engine.model_runner")
        builder = Mock(block_table_cols=5, state_owner=None)
        builder.state_transfer.return_value = module.StateRuntime().transfer
        runner = Mock(attn_metadata_builder=builder, state_builder=builder)
        blocks = module.RapidServeModelRunner.get_num_blocks(runner)
        engine_core = load("atom.model_engine.engine_core")
        decode = object.__new__(engine_core.DecodeEngineCore)
        config = make_scheduler(2, 16, max_model_len=96).config
        decode._take_block_info(config, blocks)
        decode.scheduler = DecodeScheduler(config)
        assert decode.scheduler.max_prompt_tokens == 5 * 16 - 7

        refused, taken = request(74, 2), request(73, 2)
        decode._d2p_sock, decode._release_request_resources = Mock(), Mock()
        decode.input_queue, decode.output_queue = queue.Queue(), queue.Queue()
        decode.input_queue.put([refused, taken])
        decode.pull_and_process_input_queue()
        assert decode.output_queue.get_nowait() == [refused]
        decode._release_request_resources.assert_called_once_with([refused])

        prefill = object.__new__(engine_core.PrefillEngineCore)
        prefill.scheduler = MagicMock(waiting=[refused, taken])
        sent = [pickle.loads(c.args[0])[1] for c in decode._d2p_sock.send.mock_calls]
        prefill._pending_assignments = {a.seq_id: a for a in sent}
        prefill._apply_pending_assignments()
        assert prefill.scheduler.waiting == [taken]
