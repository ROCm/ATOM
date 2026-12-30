# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_DEVICE_VERDICT on the CPU: which steps are prepared without the last
verify's status, and that every row of their table is what the builder itself stages
once it knows that count. The launch that takes the row is checked in
tests/gpu/model_ops/test_kimi_device_verdict.py."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

DRAFTS, ROWS, PAGE = 7, 8, 128


@pytest.fixture(scope="module")
def atom():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            kimi=load("atom.model_ops.attentions.kimi_mla_gdn_attn"),
            gdn=load("atom.model_ops.attentions.gdn_attn"),
            verdict=load("atom.model_ops.attentions.device_verdict"),
            utils=load("atom.utils"),
        )


def batch_of(request=5, ctx=30011, drafts=DRAFTS, prefill=False, **change):
    held = {
        "is_dummy_run": False,
        "total_seqs_num": 1,
        "total_seqs_num_prefill": int(prefill),
        "total_seqs_num_decode": int(not prefill),
        "total_tokens_num_decode": 0 if prefill else drafts + 1,
        "req_ids": [request],
        "context_lens": [ctx],
        "num_spec_step": drafts,
        "num_scheduled_tokens": np.array([drafts + 1], np.int32),
        "block_tables": [list(range(3, 3 + ctx // PAGE + 2))],
        "is_first_decode_without_local_prefill": [False],
        "last_block_num_tokens": [(ctx - 1) % PAGE + 1],
        "state_rows": [0],
        "state_slots_committed": [2],
        "produces_output": lambda: True,
    }
    return SimpleNamespace(**{**held, **change})


class Group:
    """What the producers count, by buffer or by name."""

    def __init__(self):
        self.counts = {}

    def set_count(self, buffer, count):
        self.counts[id(buffer)] = count

    def set_counts(self, counts):
        self.counts.update(counts)

    def set_row_plan(self, buffer, plan):
        pass

    def after_publish(self, callback):
        pass


def builder_of(atom, world, rank, topk=2048, ring=True):
    b = object.__new__(atom.kimi.KimiAiterMLAGDNMetadataBuilder)
    tokens = 64

    def buffer(*shape, dtype=torch.int32):
        return atom.utils.CpuGpuBuffer(
            *shape, dtype=dtype, device="cpu", pin_memory=False
        )

    var = {
        "context_lens": buffer(4),
        "positions": buffer(tokens),
        "slot_mapping": buffer(tokens, dtype=torch.int64),
        "kv_indptr": buffer(5),
        "g_kv_indptr": buffer(5),
        "kv_last_page_lens": buffer(4),
        "dcp_local_context_lens": buffer(tokens),
        "sparse_kv_indptr": buffer(tokens + 1),
        "sparse_cu_seqlens_q": buffer(tokens + 1),
        "sparse_kv_last_page_lens": buffer(tokens),
        "kv_indices": buffer(4),
        "cu_seqlens_q": buffer(5),
        "block_tables": buffer(4, 4096),
        "draft_ctx_slots": buffer(tokens, dtype=torch.int64),
        "draft_window_ring_rows": buffer(4),
        "num_accepted_tokens": torch.ones(4, dtype=torch.int32),
        atom.verdict.TABLE: buffer(ROWS, 7 * ROWS + 5, dtype=torch.int64),
    }
    var["cu_seqlens_q"].np[:] = [0, ROWS, ROWS, ROWS, ROWS]
    processor = SimpleNamespace(
        num_rejected=np.zeros(1, np.int32), num_bonus=None, is_deferred_out=True
    )
    processor.verify_ctx_lens = lambda lens: lens - processor.num_rejected
    parallel = SimpleNamespace(data_parallel_size=1)
    config = SimpleNamespace(
        max_model_len=1 << 19,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        parallel_config=parallel,
    )
    window = SimpleNamespace(ring_tokens=2560)
    window.context_rows = lambda positions, *_: positions >= 0
    planner = object.__new__(atom.kimi.WindowRingPlanner)
    planner.ring, planner._plan = (
        SimpleNamespace(draft_window=window, ring_tokens=2560),
        None,
    )
    pool = SimpleNamespace(kv_pool=SimpleNamespace(entry_tokens=PAGE))
    vars(b).update(
        model_runner=SimpleNamespace(
            forward_vars=var,
            tokenID_processor=processor,
            block_size=PAGE,
            config=config,
            graphs_off=False,
            capture_sizes=[2, 1],
            draft_kv_builder=pool,
        ),
        device="cpu",
        kv_format=None,
        dcp_world_size=world,
        dcp_rank=rank,
        cp_kv_cache_interleave_size=1,
        block_size=1,
        is_sparse=True,
        index_kpool=1,
        index_topk=topk,
        dtype_q=None,
        token_axis_scratch=np.empty(tokens, np.int64),
        ring_planner=planner if ring else None,
        num_accepted_tokens=var["num_accepted_tokens"],
        num_spec=DRAFTS,
        use_spec_decode=True,
        _publishes_dcp_local_lens=world > 1,
        _indexer_fp4=False,
        _decode_reads_row_ends=lambda: False,
        _stage_decode_state_indices=lambda *a: None,
        verdict=None,
    )
    return b


def staged(b, layout):
    """What `stage_decode` and `prepare_num_accepted_tokens` leave for ``layout``."""
    var, out = b.model_runner.forward_vars, []
    for name, first, _, entries in layout:
        held = var[name]
        held = held.numpy() if isinstance(held, torch.Tensor) else held.np
        out += held[first : first + entries].tolist()
    return out


@pytest.mark.parametrize("ctx", [40, 1030, 2052, 2058, 30011, 262144 + 5])
@pytest.mark.parametrize("world, ring", [(8, True), (1, True), (1, False)])
def test_every_row_is_the_builders_own_staging_at_that_count(atom, world, ring, ctx):
    for rank in range(world):
        b = builder_of(atom, world, rank, ring=ring)
        verdict = atom.verdict.DeviceVerdict(b)
        verdict.step = atom.verdict.Step(5, DRAFTS)
        verdict.source = torch.zeros(1, dtype=torch.int32)
        b.verdict, batch, group = verdict, batch_of(ctx=ctx), Group()
        b.stage_decode(batch, 1, ROWS, ROWS, group)
        table = b.model_runner.forward_vars[atom.verdict.TABLE].np.copy()
        layout = verdict.layout
        width = sum(entries for *_, entries in layout)
        assert group.counts[id(b.model_runner.forward_vars[atom.verdict.TABLE])] == ROWS
        names = {name for name, *_ in layout}
        assert {"positions", "slot_mapping", "num_accepted_tokens"} <= names
        assert ("dcp_local_context_lens" in names) is (world > 1)
        # the same step by a builder that waited for the status
        b.verdict, seen = None, set()
        for rejected in range(ROWS):
            processor = b.model_runner.tokenID_processor
            processor.num_rejected = np.array([rejected], np.int32)
            processor.num_bonus = np.array([DRAFTS - rejected], np.int32)
            b.stage_decode(batch, 1, ROWS, ROWS, Group())
            b.prepare_num_accepted_tokens(batch)
            assert table[rejected, :width].tolist() == staged(b, layout), rejected
            seen.add(tuple(table[rejected, :width]))
        assert len(seen) == ROWS
        counts = [
            min(ctx - r - ROWS + i + 1, 2048) for r in (0, DRAFTS) for i in (0, 7)
        ]
        assert verdict.moves_counts is (len(set(counts)) > 1)


def consumer(atom, **config):
    b = builder_of(atom, 8, 0)
    vars(b.model_runner.config).update(config)
    return atom.verdict.DeviceVerdict(b)


def test_a_step_takes_the_verdict_of_its_own_requests_last_verify(atom):
    v, anchor = consumer(atom), torch.tensor([3], dtype=torch.int32)
    assert not v.consumes(batch_of(), ROWS)  # nothing known of the forward before
    v.committed(anchor)
    assert v.consumes(batch_of(), ROWS) and v.source is anchor
    # one verdict serves one step: this forward left none
    assert not v.consumes(batch_of(), ROWS) and not v.on


def test_the_first_step_behind_a_prefill_takes_its_zero_counts(atom):
    v = consumer(atom)
    assert not v.consumes(batch_of(prefill=True), 100)
    v.committed(torch.tensor([99]))  # a prefill's own rows are no verdict
    assert v.consumes(batch_of(), ROWS) and not v.on
    v.committed(torch.tensor([3], dtype=torch.int32))
    assert v.consumes(batch_of(), ROWS) and v.on


@pytest.mark.parametrize(
    "change",
    [
        {"request": 6},
        {"drafts": 4},
        {"is_dummy_run": True},
        {"total_seqs_num": 2},
        {"is_first_decode_without_local_prefill": [True]},
        {"num_scheduled_tokens": np.array([5])},
        {"prefill": True},
    ],
)
def test_any_other_step_waits_for_the_status(atom, change):
    v = consumer(atom)
    v.consumes(batch_of(), ROWS)
    v.committed(torch.tensor([3], dtype=torch.int32))
    assert not v.consumes(batch_of(**change), ROWS) and not v.on


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"request": 6},
        {"drafts": 4},
        {"total_seqs_num": 2},
        {"num_scheduled_tokens": np.array([5])},
        {"prefill": True},
    ],
)
def test_what_is_expected_ahead_of_the_step_is_what_it_takes(atom, change):
    v = consumer(atom)
    assert not v.expects(batch_of(**change))
    v.consumes(batch_of(), ROWS)
    assert not v.expects(batch_of(**change))  # its verdict is not there yet
    v.committed(torch.tensor([3], dtype=torch.int32))
    held = v.step, v.anchor, v.source
    expected = v.expects(batch_of(**change))
    assert (v.step, v.anchor, v.source) == held and v.expects(
        batch_of(**change)
    ) is expected
    v.consumes(batch_of(**change), ROWS)
    assert v.on is expected is (not change)


def test_the_zero_counts_behind_a_prefill_are_not_expected(atom):
    v = consumer(atom)
    v.consumes(batch_of(prefill=True), 100)
    assert not v.expects(batch_of())  # `consumes` says yes, but from the host


@pytest.mark.parametrize(
    "at, rejected, now, fails",
    [
        (100, 0, 108, False),
        (100, 5, 103, False),
        (100, 5, 106, True),  # moved twice
        (100, 5, 100, True),  # not at all
        (-1, 5, 0, False),  # parked: replay starts at 0
        (4081, 3, 5, False),  # no room for two steps: from the start
        (4080, 3, 4085, False),
    ],
)
def test_the_check_of_the_record_cursor(atom, at, rejected, now, fails):
    v = consumer(atom)
    cursor, runner = torch.tensor([7, 7, at]), v.builder.model_runner
    assert v._read_cursor() is None  # a warmup runs ahead of the caches
    runner.replayssm_write_pos = cursor
    runner.forward_vars["non_spec_state_indices"] = SimpleNamespace(np=np.array([2]))
    vars(v.builder).update(replayssm_max_query_len=ROWS, replayssm_cache_len=4096)
    v.step = atom.verdict.Step(5, DRAFTS)
    v.cursor = v._read_cursor()
    assert v.cursor == (2, at)
    cursor[2] = now
    if fails:
        with pytest.raises(RuntimeError, match="record cursor"):
            v._check_cursor(rejected)
    else:
        v._check_cursor(rejected)


def test_a_prefill_that_yields_no_token_leaves_nothing_to_follow(atom):
    v = consumer(atom)
    v.consumes(batch_of(prefill=True, produces_output=lambda: False), 100)
    assert not v.consumes(batch_of(), ROWS)


@pytest.mark.parametrize(
    "config",
    [
        {"pipeline_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
        {"parallel_config": SimpleNamespace(data_parallel_size=2)},
    ],
)
def test_a_deployment_it_does_not_cover_waits(atom, config):
    v = consumer(atom, **config)
    v.consumes(batch_of(), ROWS)
    v.committed(torch.tensor([3], dtype=torch.int32))
    assert not v.consumes(batch_of(), ROWS) and v.refusal


def test_the_host_stages_no_accepted_count_where_the_device_stores_it(atom):
    b = builder_of(atom, 8, 0)
    b.verdict = atom.verdict.DeviceVerdict(b)
    b.model_runner.tokenID_processor.num_bonus = np.array([0], np.int32)
    b.num_accepted_tokens[0] = 5
    b.verdict.source = torch.tensor([4])
    b.prepare_num_accepted_tokens(batch_of())
    assert b.num_accepted_tokens[0] == 5 and b._counts_on_device()
    b.verdict.source = None
    b.prepare_num_accepted_tokens(batch_of())
    assert b.num_accepted_tokens[0] == 1 and not b._counts_on_device()
