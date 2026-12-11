# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Mixed startup profiling uses actual token/query/sequence limits."""

import gc
import math
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs

from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.mixed_profile import _batch, mixed_profile_shapes


@pytest.fixture
def runner_module():
    with atom_under_stubs() as load:
        yield load("atom.model_engine.model_runner")


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("budget", [2048, 8192, 32768])
@pytest.mark.parametrize("max_seqs", [2, 256, 1024])
@pytest.mark.parametrize("max_len", [8192, 1048576])
def test_profiles_are_schedulable_and_cover_decode_heavy_shapes(
    width, budget, max_seqs, max_len
):
    shapes = mixed_profile_shapes(budget, max_seqs, width, max_len)
    assert shapes
    for prefill, decodes, q in shapes:
        assert prefill > 0 and decodes > 0 and q == width
        assert prefill + decodes * q <= budget
        assert math.ceil(prefill / max_len) + decodes <= max_seqs
    assert shapes[0][1] == 1
    assert shapes[-1][1] == min(max_seqs - 1, (budget - 1) // width)


@pytest.mark.parametrize("width", [1, 8])
def test_profile_covers_short_prefill_with_unused_token_budget(width):
    shapes = mixed_profile_shapes(100 * width, 101, width, 8192)
    assert (width, 99, width) in shapes


def test_impossible_mixed_shape_is_not_profiled():
    assert mixed_profile_shapes(8, 10, 8, 100) == []
    assert mixed_profile_shapes(2048, 1, 8, 4096) == []


def test_million_token_profile_does_not_materialize_history(monkeypatch):
    from atom.model_engine import mixed_profile

    original = mixed_profile.Sequence
    rows = []

    def bounded_sequence(tokens, **kwargs):
        # Fail before an accidental full-context allocation can multiply by 1024.
        assert len(tokens) <= 16384
        seq = original(tokens, **kwargs)
        rows.append(seq)
        return seq

    monkeypatch.setattr(mixed_profile, "Sequence", bounded_sequence)
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=1048576, max_num_seqs=1024, speculative_config=None
        ),
        block_size=256,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    batch, _ = _batch(runner, 8192, 1023, 8, long_context=True)
    assert batch.total_seqs_num == 1024
    assert batch.total_tokens_num == 8192 + 1023 * 8
    assert batch.context_lens.tolist() == [1048570] * 2 + [8192] * 1022
    assert not batch.scheduled_tokens.any()
    assert all(isinstance(seq.token_ids, mixed_profile._ProfileTokens) for seq in rows)
    assert all(
        len(seq.token_ids) == seq.num_tokens == context
        for seq, context in zip(rows, batch.context_lens)
    )
    assert all(seq.token_ids[-1] == 0 for seq in rows)
    assert list(rows[-1].token_ids[-8:]) == [0] * 8


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("long_context", [False, True])
@pytest.mark.parametrize("block_drafter", [False, True])
@pytest.mark.parametrize("max_len", [256, 257])
def test_profile_addresses_include_full_draft_lookahead(
    width, long_context, block_drafter, max_len
):
    lookahead = 7 if block_drafter else 6
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=max_len,
            max_num_seqs=8,
            speculative_config=SimpleNamespace(use_dspark=lambda: block_drafter),
        ),
        block_size=64,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    for prefill, decodes, q in mixed_profile_shapes(400, 8, width, max_len - lookahead):
        batch, pages = _batch(runner, prefill, decodes, q, long_context=long_context)
        assert batch.num_spec_step == 7
        assert batch.total_tokens_num <= 400
        assert batch.total_seqs_num <= 8
        # The allocated table has room for the draft's lookahead and fits the
        # configured max-context metadata even when verification uses q=1.
        private_pages = []
        for context, table in zip(batch.context_lens, batch.block_tables):
            assert len(table) <= math.ceil(max_len / runner.block_size)
            assert len(table) * runner.block_size >= context + lookahead
            private_pages.extend(p for p in table if p)
        assert len(set(private_pages)) == len(private_pages)
        assert pages == max(private_pages) + 1
        assert all(
            len(draft) == 7 for draft in batch.scheduled_spec_decode_tokens[-decodes:]
        )


@pytest.mark.parametrize("max_seqs", [512, 1024])
@pytest.mark.parametrize("budget", [2048, 16384])
@pytest.mark.parametrize("width", [1, 8])
def test_long_context_work_is_bounded_without_reducing_query_shapes(
    max_seqs, budget, width
):
    max_len = 1048576 - 7
    runner = SimpleNamespace(
        config=SimpleNamespace(
            max_model_len=1048576,
            max_num_seqs=max_seqs,
            speculative_config=SimpleNamespace(use_dspark=lambda: True),
        ),
        block_size=256,
        drafter=SimpleNamespace(mtp_k=7),
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
    )
    for prefill, decodes, q in reversed(
        mixed_profile_shapes(budget, max_seqs, width, max_len)
    ):
        short, _ = _batch(runner, prefill, decodes, q, long_context=False)
        long, _ = _batch(runner, prefill, decodes, q, long_context=True)
        # The full token and sequence envelopes still reach the model/drafter.
        assert long.total_tokens_num == short.total_tokens_num == prefill + decodes * q
        assert long.total_seqs_num == short.total_seqs_num == 1 + decodes
        assert long.num_spec_step == short.num_spec_step == 7
        # At c=1024 this is about 10M logical positions, rather than 1B.
        assert sum(long.context_lens) <= 2 * max_len + (max_seqs - 2) * 8192
        assert long.context_lens[:2].tolist() == [max_len, max_len]
        assert all(context == 8192 for context in long.context_lens[2:])


@pytest.mark.parametrize("fail_unsplit", [False, True])
@pytest.mark.parametrize("confidence", [False, True])
@pytest.mark.parametrize("dp_attention,dp_size", [(False, 1), (False, 2), (True, 2)])
@pytest.mark.parametrize("token_budget", [17, 64])
def test_profile_budgets_reserved_peak_and_releases_scratch(
    monkeypatch, fail_unsplit, confidence, dp_attention, dp_size, token_budget
):
    from atom.model_engine import mixed_profile
    from atom.spec_decode.dspark_verify import VerifyScheduler
    from atom.utils.forward_context import ForwardMode

    verify = VerifyScheduler.__new__(VerifyScheduler)
    verify._ell_map = {}
    verify._ell_pending = []

    config = SimpleNamespace(
        max_num_seqs=4,
        max_num_batched_tokens=token_budget * (1 if dp_attention else dp_size),
        max_model_len=16384,
        speculative_config=(
            SimpleNamespace(use_dspark=lambda: True) if confidence else None
        ),
        enable_dp_attention=dp_attention,
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
    )
    memory = {"allocated": 80, "reserved": 80, "peak": 85, "reserved_peak": 85}
    observed = []
    decode_contexts = []
    pool_open = False
    pool_pages = 0

    def all_gather(outputs, local, group):
        for output in outputs:
            output.copy_(local)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)

    @contextmanager
    def temporary_pool(pages):
        nonlocal pool_open, pool_pages
        pool_open = True
        pool_pages = pages
        memory.update(allocated=100, reserved=100)
        try:
            yield
        finally:
            pool_open = False
            memory["allocated"] = 80

    def forward(batch):
        assert runner.gpu_forward_metrics is None
        assert max(page for table in batch.block_tables for page in table) < pool_pages
        observed.append(memory["reserved"])
        pure_decode = not batch.has_prefill
        if pure_decode:
            # Exercise the real batch, including the full-K metadata that
            # postprocess/drafting need. No profile-only forward argument.
            assert not batch.is_mixed and not batch.is_dummy_run
            width = 8 if confidence else 1
            assert batch.num_spec_step == width - 1
            assert batch.total_seqs_num_decode == (
                2
                if confidence and token_budget == 17 and (dp_attention or dp_size == 1)
                else 4
            )
            assert batch.total_tokens_num == batch.total_seqs_num_decode * width
            assert batch.total_tokens_num <= config.max_num_batched_tokens
            if confidence:
                assert batch.scheduled_spec_decode_tokens.shape == (
                    batch.total_seqs_num_decode,
                    width - 1,
                )
            else:
                assert batch.scheduled_spec_decode_tokens is None
            assert (batch.num_scheduled_tokens == width).all()
            mode = ForwardMode.decide(
                batch=batch,
                dp_size=2,
                dp_group=None,
                enforce_eager=False,
                step_needs_eager=False,
                capture_sizes=np.asarray([0], dtype=np.int32),
                is_block_drafter=confidence,
                tbo_on=False,
                local_tbo=(False, False, 0, 0),
                max_seqlen_q=width,
                running_tokens_per_dp_rank=np.zeros(2, dtype=np.int32),
            )
            assert mode.running_tokens_are_unified and not mode.is_prefill
            assert mode.running_tokens == batch.total_tokens_num
            assert not mode.use_cudagraph  # KV profiling precedes graph capture.
            decode_contexts.append(max(batch.context_lens))
        if confidence:
            verify._ell_map = {42: 1}
            verify._ell_pending.append(object())
        if fail_unsplit and (pure_decode or dp_size == 1):
            raise RuntimeError("unsplit forward failed")
        allocated, reserved = (148, 170) if pure_decode else (128, 140)
        memory.update(peak=allocated, reserved_peak=reserved, reserved=reserved)
        memory["non_torch"] = 13 if pure_decode else 7

    runner = SimpleNamespace(
        config=config,
        gpu_forward_metrics=object(),
        max_bs=4,
        block_size=1,
        warmup_max_tokens=lambda: token_budget,
        pool_plan=SimpleNamespace(entries_per_req={STATE_SLOT_CLASS: 2}),
        attn_metadata_builder=SimpleNamespace(temporary_profile_cache=temporary_pool),
        tokenID_processor=SimpleNamespace(clean=lambda: None),
        forward=forward,
    )
    if confidence:
        runner.drafter = SimpleNamespace(mtp_k=7, verify_scheduler=verify)
    cuda = mixed_profile.torch.cuda
    monkeypatch.setattr(cuda, "synchronize", lambda: None)
    monkeypatch.setattr(cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(
        cuda, "empty_cache", lambda: memory.update(reserved=memory["allocated"])
    )
    monkeypatch.setattr(cuda, "memory_allocated", lambda: memory["allocated"])
    monkeypatch.setattr(cuda, "memory_reserved", lambda: memory["reserved"])
    monkeypatch.setattr(cuda, "max_memory_allocated", lambda: memory["peak"])
    monkeypatch.setattr(cuda, "max_memory_reserved", lambda: memory["reserved_peak"])
    monkeypatch.setattr(
        cuda,
        "mem_get_info",
        lambda: (1000 - memory["reserved"] - memory["non_torch"], 1000),
    )

    original_metrics = runner.gpu_forward_metrics
    if fail_unsplit:
        with pytest.raises(RuntimeError, match="unsplit forward failed"):
            mixed_profile.profile_mixed_memory(runner)
    else:
        # Include the unsplit reserved peak, excluding the temporary pool.
        reserved_peak = 170 if dp_size > 1 else 140
        assert mixed_profile.profile_mixed_memory(runner) == (
            80 + (reserved_peak - 100),
            13 if dp_size > 1 else 7,
        )
        # Both context sweeps reach pure decode for ordinary DP and DPA alike.
        max_context = 16377 if confidence else 16384
        assert decode_contexts == ([8192, max_context] if dp_size > 1 else [])
    assert not pool_open
    assert runner.gpu_forward_metrics is original_metrics
    assert observed
    assert verify._ell_pending == []
    assert verify.ell_by_req == {}


@pytest.fixture(scope="module")
def builder_cls():
    with atom_under_stubs() as load:
        yield load(
            "atom.model_ops.attentions.deepseek_v4_attn"
        ).DeepseekV4AttentionMetadataBuilder


@pytest.mark.parametrize("fail_forward", [False, True])
def test_profile_drops_region_layout_when_serving_reuses_addresses(
    monkeypatch, builder_cls, fail_forward
):
    storage = torch.zeros(128, dtype=torch.uint8)
    plane = torch.zeros(64, dtype=torch.uint8)
    serving = storage.view(2, 4, 16)
    plan = SimpleNamespace(entries={})
    plan.with_paged_entries = lambda blocks: plan
    runner = SimpleNamespace(
        model=torch.nn.Module(),
        pool_plan=plan,
        config=SimpleNamespace(speculative_config=None),
        index_pool=serving,
    )
    builder = SimpleNamespace(
        model_runner=runner,
        pool_geometry=SimpleNamespace(envelope_rows=4),
        num_blocks=4,
        csa_layers=[0, 1],
        _page_unit_region_owners=(),
        _kv_planes=lambda: [plane],
        _plane_row_widths=lambda: [8],
        _indexer_page_pools=lambda: [(runner.index_pool, None)],
        allocate_kv_cache_tensors=lambda **_: {
            "index_pool": storage[:64].view(2, 2, 16)
        },
        allocate_per_req_cache=lambda _: {},
        build_kv_cache_tensor=lambda _: None,
    )
    runner.attn_metadata_builder = builder
    builder._invalidate_pool_caches = lambda: builder_cls._invalidate_pool_caches(
        builder
    )
    builder.warmup_per_req_cache = lambda: builder_cls._page_unit_regions(builder)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def profile():
        with builder_cls.temporary_profile_cache(builder, 2):
            bases, _ = builder_cls._page_unit_regions(builder)
            assert bases[-1] == storage.data_ptr() + 32
            if fail_forward:
                raise RuntimeError("profile failed")

    if fail_forward:
        with pytest.raises(RuntimeError, match="profile failed"):
            profile()
    else:
        profile()
    assert runner.index_pool is serving
    bases, _ = builder_cls._page_unit_regions(builder)
    assert bases[-1] == serving.data_ptr() + serving.stride(0)


@pytest.mark.parametrize("fail_forward", [False, True])
@pytest.mark.parametrize("independent_draft", [False, True])
def test_temporary_pool_restores_registered_buffers(
    monkeypatch, fail_forward, independent_draft, builder_cls
):
    module = torch.nn.Module()
    placeholder = torch.ones(1)
    module.register_buffer("kv_cache", placeholder)
    module.scale = placeholder
    old_plan = SimpleNamespace()
    plan = SimpleNamespace(entries={})
    old_plan.with_paged_entries = lambda blocks: plan
    runner = SimpleNamespace(
        model=module,
        pool_plan=old_plan,
        config=SimpleNamespace(speculative_config=None),
    )
    weak_pools = []

    def allocate(**kwargs):
        pool = torch.zeros(64)
        weak_pools.append(weakref.ref(pool))
        return {"test_pool": pool}

    def bind(layer):
        layer.kv_cache = runner.test_pool[:8]
        layer.scale = runner.test_pool[8:16]
        layer.new_view = runner.test_pool[16:24]

    builder = SimpleNamespace(
        model_runner=runner,
        pool_geometry="original",
        num_blocks=0,
        allocate_kv_cache_tensors=allocate,
        allocate_per_req_cache=lambda entries: {},
        warmup_per_req_cache=lambda: None,
        build_kv_cache_tensor=bind,
        _invalidate_pool_caches=lambda: None,
    )
    runner.attn_metadata_builder = builder
    draft = torch.nn.Module()
    draft.register_buffer("kv_cache", placeholder)
    if independent_draft:
        runner.config.speculative_config = object()
        runner.drafter = SimpleNamespace(model=draft)

        def bind_draft(layer):
            layer.kv_cache = runner.test_pool[24:32]
            return layer.kv_cache

        runner.draft_kv_builder = SimpleNamespace(build_kv_cache_tensor=bind_draft)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def profile():
        with builder_cls.temporary_profile_cache(builder, 64):
            assert module.kv_cache.numel() == 8
            assert module.scale.numel() == 8
            if independent_draft:
                assert draft.kv_cache.numel() == 8
                assert draft.kv_cache.data_ptr() == runner.test_pool[24:].data_ptr()
            if fail_forward:
                raise RuntimeError("forward failed")

    if fail_forward:
        with pytest.raises(RuntimeError, match="forward failed"):
            profile()
    else:
        profile()
    gc.collect()
    assert module.kv_cache is placeholder
    assert module.scale is placeholder
    assert draft.kv_cache is placeholder
    assert not hasattr(module, "new_view")
    assert not hasattr(runner, "test_pool")
    assert runner.pool_plan is old_plan
    assert all(ref() is None for ref in weak_pools)


def test_binding_falls_back_only_for_unrecognized_draft_modules():
    from atom.model_engine.kv_cache_binding import kv_cache_bindings

    target, draft, shared = object(), object(), object()
    target_calls, draft_calls = [], []

    def target_bind(module):
        target_calls.append(module)
        return "target" if module is target else "shared"

    def draft_bind(module):
        draft_calls.append(module)
        return "draft" if module is draft else None

    runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [target]),
        drafter=SimpleNamespace(model=SimpleNamespace(modules=lambda: [draft, shared])),
        config=SimpleNamespace(speculative_config=object()),
        attn_metadata_builder=SimpleNamespace(build_kv_cache_tensor=target_bind),
        draft_kv_builder=SimpleNamespace(build_kv_cache_tensor=draft_bind),
    )
    assert list(kv_cache_bindings(runner)) == [
        (target, "target"),
        (draft, "draft"),
        (shared, "shared"),
    ]
    assert target_calls == [target, shared]
    assert draft_calls == [draft, shared]


def _budgeted_runner(
    monkeypatch,
    runner_module,
    *,
    paged_state,
    daemon_extra_gib,
    keeps_request_state,
    kv_transfer_config=None,
    state_transfer_slots=0,
):
    """A runner whose `get_num_blocks` profiles a mixed step on CPU stand-ins;
    returns it and the `profile_mixed_memory` mock."""
    import torch

    from atom.model_engine.kv_block import STATE_SLOT_CLASS
    from atom.model_engine.state_runtime import DEFAULT_STATE_RUNTIME, StateTransfer
    from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
        PoolPlan,
        page_pool,
        state_pool,
    )

    gib = 1 << 30
    stats = {
        "allocated_bytes.all.peak": 102 * gib,
        "allocated_bytes.all.current": 100 * gib,
    }
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: stats)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda: ((100 - daemon_extra_gib) * gib, 200 * gib)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 100 * gib)
    monkeypatch.setattr(
        runner_module, "daemon_load_extra", lambda: daemon_extra_gib * gib
    )
    monkeypatch.setattr(
        runner_module.KVConnectorFactory, "kv_budget_reserve_bytes", lambda config: 0
    )
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner.device = "cpu"
    runner.block_size = 4
    runner.pool_plan = PoolPlan.empty()
    runner.state_runtime = DEFAULT_STATE_RUNTIME
    runner.config = SimpleNamespace(
        hf_config=SimpleNamespace(head_dim=128),
        enable_mixed_prefill_decode=True,
        enforce_eager=False,
        max_num_seqs=4,
        max_model_len=64,
        gpu_memory_utilization=0.9,
        pipeline_parallel_size=1,
        is_multinode_tp=False,
        enable_rapidserve=False,
        kv_transfer_config=kv_transfer_config,
    )
    runner.drafter = SimpleNamespace(uses_confidence_schedule=True, mtp_k=7)
    runner._tr_hybrid_active = lambda: False
    runner._dspark_capture_q_buckets = lambda q: [1, 2, 4, 8]
    runner._sub_pool_specs = lambda: [page_pool(gib)] + (
        [state_pool(STATE_SLOT_CLASS, 512, entries_per_req=1)] if paged_state else []
    )
    runner.attn_metadata_builder = SimpleNamespace(
        state_owner=None,
        state_transfer_slots=lambda: state_transfer_slots,
        state_transfer=lambda: (
            StateTransfer.copy("test-layout")
            if paged_state
            else DEFAULT_STATE_RUNTIME.transfer
        ),
        checkpoint_image_bytes=lambda: 256,
        checkpoint_page_unit_bytes=lambda: gib,
        sub_pool_specs=runner._sub_pool_specs,
        keeps_request_state=lambda: keeps_request_state,
    )

    def profile(runner):
        spec = runner.state_runtime.checkpoint_spec
        if paged_state:
            assert spec is not None
            assert (spec.page_unit_bytes, spec.slot_bytes, spec.image_bytes) == (
                gib,
                512,
                256,
            )
            assert spec.layout_id == "test-layout"
        else:
            assert spec is None
        stats["allocated_bytes.all.peak"] = 100 * gib
        return 112 * gib, (2 + daemon_extra_gib) * gib

    profile = Mock(side_effect=profile)
    monkeypatch.setattr(runner_module, "profile_mixed_memory", profile)
    return runner, profile


@pytest.mark.parametrize("keeps_request_state", [False, True])
@pytest.mark.parametrize("paged_state", [False, True])
@pytest.mark.parametrize("daemon_extra_gib", [0, 3])
def test_mixed_profile_is_not_charged_to_graph_pools(
    monkeypatch,
    caplog,
    paged_state,
    daemon_extra_gib,
    keeps_request_state,
    runner_module,
):
    runner, profile = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=paged_state,
        daemon_extra_gib=daemon_extra_gib,
        keeps_request_state=keeps_request_state,
    )
    with caplog.at_level("INFO", logger="atom"):
        result = runner.get_num_blocks()
    # 180 GiB budget - 112 live - 2 non-torch - 1.6 graphs - 4 safety.
    assert result["num_kvcache_blocks"] == 60
    assert result["keeps_request_state"] is keeps_request_state
    assert profile.call_count == 1
    assert sum("Memory budget:" in r.message for r in caplog.records) == 1


def test_get_num_blocks_checks_the_connector_reserve_on_the_agreed_free(
    monkeypatch, runner_module
):
    """`get_num_blocks` checks the connector reserve on the group-agreed
    `free`: a rank with room of its own still raises when a peer is short,
    so no rank raises alone while the others wait in the next collective."""
    import sys

    gib = 1 << 30
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=False,
        daemon_extra_gib=0,
        keeps_request_state=False,
    )
    monkeypatch.setattr(
        runner_module.KVConnectorFactory,
        "kv_budget_reserve_bytes",
        lambda config: 2 * gib,
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    pair = SimpleNamespace(world_size=2, cpu_group=None)
    monkeypatch.setattr(runner_module, "get_tp_group", lambda: pair)
    monkeypatch.setattr(runner_module, "get_pcp_group", lambda: pair)
    # The peer has 1 GiB free, below the 2 GiB reserve; this rank has 100.
    agreement = sys.modules[runner_module.agree_kv_budget.__module__]
    monkeypatch.setattr(agreement, "group_min", lambda value, group: min(value, gib))
    with pytest.raises(RuntimeError, match="KV connector"):
        runner.get_num_blocks()


_PRODUCER = {"kv_connector": "mooncake", "kv_role": "kv_producer"}
_CONSUMER = {"kv_connector": "mooncake", "kv_role": "kv_consumer"}


@pytest.mark.parametrize(
    "kv_transfer_config, slots, keeps",
    [
        (_PRODUCER, 8, True),
        (_PRODUCER, 0, False),
        (_CONSUMER, 8, False),
        (None, 8, False),
    ],
)
def test_get_num_blocks_reports_a_deferred_producer_keeps_request_state(
    monkeypatch, runner_module, kv_transfer_config, slots, keeps
):
    """The engine reads `keeps_request_state` from what `get_num_blocks`
    ships (`EngineCore`), not from the runner's helper: a deferred producer
    with state transfer slots keeps final-chunk events per request, so the
    shipped entry is True even though its attention builder keeps none."""
    runner, _ = _budgeted_runner(
        monkeypatch,
        runner_module,
        paged_state=True,
        daemon_extra_gib=0,
        keeps_request_state=False,
        kv_transfer_config=kv_transfer_config,
        state_transfer_slots=slots,
    )
    result = runner.get_num_blocks()
    assert result["state_transfer_slots"] == slots
    assert (runner._final_chunk_ready == {}) is keeps
    assert result["keeps_request_state"] is keeps
