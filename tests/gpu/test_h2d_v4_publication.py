# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4/V4.1 metadata producers, isolated from unsupported full-model modes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.utils import CpuGpuBuffer
from atom.utils.h2d import PublicationError
from tests.attentions.deepseek_v41.helpers import (
    PagedRequest,
    prepare_step,
    publish_tables,
)


def v41_runner(monkeypatch, pp_size):
    from atom.model_engine.model_runner import ModelRunner
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from tests.attentions.deepseek_v41.helpers import metadata_buffers

    runner = ModelRunner.__new__(ModelRunner)
    runner.device = torch.device("cuda", 0)
    runner.config = SimpleNamespace(pipeline_parallel_size=pp_size, enable_tbo=False)
    runner.enforce_eager = True
    geometry = V41PoolGeometry(
        2, ((0, 1), (1, 2)), 32, 4, 128, 32, speculative_tokens=3
    )
    runner.forward_vars = metadata_buffers(4, 32, 4, runner.device, geometry)
    runner.forward_vars["positions"].publication_group = "v41_step"
    for name in ("cu_seqlens_q", "batch_id_per_q_token"):
        runner.forward_vars[name].publication_group = "early"
    runner.forward_vars["block_tables"].publication_group = "seq_metadata"
    for name in ("input_ids", "decode_src", "batch_info"):
        runner.forward_vars[name] = CpuGpuBuffer(4, dtype=torch.int32, device="cuda")
    runner.tokenID_processor = SimpleNamespace()
    from tests.attentions.deepseek_v41.helpers import metadata_builder

    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = geometry
    builder.score_workspace = None
    builder.model_runner = runner
    runner.attn_metadata_builder = builder
    runner._init_forward_vars_ring()
    runner._init_h2d_publication()
    return runner, builder


@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("bounded", [False, True])
def test_v41_query_prefix_first_publication_survives_slot_rotation(
    monkeypatch, pp_size, bounded
):
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from gpu.test_h2d_runner_publication import runner_with_buffers

    runner = runner_with_buffers(
        monkeypatch, pp_size, builder_cls=DeepseekV41MetadataBuilder
    )
    builder = runner.attn_metadata_builder
    builder.max_bs = 8
    builder._bounded_producer_end = 20 if bounded else 0
    builder._bounded_producer_buckets = frozenset({8}) if bounded else frozenset()
    graphs, copies = [], []
    for variables in runner._fv_ring:
        outputs = [
            torch.empty_like(variables[n].gpu)
            for n in ("cu_seqlens_q", "batch_id_per_q_token")
        ]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for output, name in zip(outputs, ("cu_seqlens_q", "batch_id_per_q_token")):
                output.copy_(variables[name].gpu)
        graphs.append(graph)
        copies.append(outputs)
    torch.cuda.synchronize()
    cases = [
        ([3, 1], True),
        ([1], True),
        ([], True),
        ([2, 1], False),
        ([1], False),
        ([2], True),
        ([1, 2, 1], True),
        ([1, 1], False),
    ] * 2
    saved = []
    for lengths, is_prefill in cases:
        runner._advance_forward_vars()
        runner._gate_staging_reuse()
        variables = runner.forward_vars
        cu, ids = (variables[n] for n in ("cu_seqlens_q", "batch_id_per_q_token"))
        cu.cpu.fill_(-77)
        cu.gpu.fill_(-99)
        ids.gpu.fill_(-99)
        torch.cuda._sleep(2_000_000)
        counts = builder.prepare_query_metadata(
            np.asarray(lengths, dtype=np.int32),
            len(lengths),
            8,
            is_prefill=is_prefill,
        )
        capacity = 8 if bounded and is_prefill else len(lengths)
        assert counts == {"cu_seqlens_q": capacity + 1, "batch_id_per_q_token": 8}
        # Native serving carries the prefix in the combined token-input group.
        group = runner.h2d_groups["token_inputs"]
        group.set_counts(counts)
        group.publish()
        source_before = cu.cpu.clone()
        with pytest.raises(PublicationError):
            builder.prepare_query_metadata(
                np.asarray([8], dtype=np.int32), 1, 8, is_prefill=True
            )
        assert torch.equal(cu.cpu, source_before)
        slot = next(i for i, v in enumerate(runner._fv_ring) if v is variables)
        graphs[slot].replay()
        saved.append((tuple(out.clone() for out in copies[slot]), lengths, capacity))
        runner._mark_staging_h2d_enqueued()
    torch.cuda.synchronize()
    for (prefix, ids), lengths, capacity in saved:
        expected_cu = [0] + np.cumsum(lengths).tolist()
        expected_cu += [sum(lengths)] * (capacity - len(lengths))
        assert prefix[: capacity + 1].tolist() == expected_cu
        assert prefix[capacity + 1 :].tolist() == [-99] * (8 - capacity)
        expected_ids = [i for i, n in enumerate(lengths) for _ in range(n)]
        assert ids[:8].tolist() == expected_ids + [-1] * (8 - len(expected_ids))


@pytest.mark.parametrize("pp_size", [1, 2])
def test_v41_plans_and_step_replay_preserve_padding_and_slots(monkeypatch, pp_size):

    runner, builder = v41_runner(monkeypatch, pp_size)
    graphs, copies = [], []
    for variables in runner._fv_ring:
        destinations = {
            name: torch.empty_like(buf.gpu) for name, buf in variables.items()
        }
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for name, buf in variables.items():
                destinations[name].copy_(buf.gpu)
        graphs.append(graph)
        copies.append(destinations)
    torch.cuda.synchronize()
    saved = []
    for step_id, lengths in enumerate(([4, 2, 1], [], [1], [3, 4], [2, 1, 4], [])):
        runner._advance_forward_vars()
        runner._gate_staging_reuse()
        variables = runner.forward_vars
        for buf in variables.values():
            buf.gpu.fill_(77)
        lengths = np.asarray(lengths, dtype=np.int32)
        starts = np.arange(len(lengths), dtype=np.int32) * 5 + step_id
        spans, offset = [], 0
        for i, (start, length) in enumerate(zip(starts, lengths)):
            spans.append(PagedRequest(i, int(start), offset, int(length), i, (i,)))
            offset += int(length)
        torch.cuda._sleep(2_000_000)
        plans = builder._compress_plans(
            spans,
            variables,
            group=None,
            extra_write=3,
            write_from=None,
            running_bs=4,
            max_q_len=4,
        )
        step_group = runner.h2d_groups["v41_step"]
        metadata = prepare_step(
            spans,
            runner.device,
            buffers=variables,
            running_bs=4,
            running_tokens=16,
            max_q_len=4,
            ratios=(1, 2),
            state_slot_out=torch.arange(4, device="cuda", dtype=torch.int32),
            publication_group=step_group,
        )
        step_group.publish()
        expected = {}
        for group_name in ("v4_plans", "v41_step"):
            group = runner.h2d_groups[group_name]
            for member, count in zip(group.members, group.counts):
                if count is not None:
                    expected[member.name] = (member.source[:count].clone(), count)
        # The second invocation must fail BEFORE it can overwrite a live source.
        before = {n: variables[n].cpu.clone() for n in expected}
        with pytest.raises(PublicationError, match="republish_reason"):
            builder._compress_plans(
                [replace(span, position=span.position + 100) for span in spans],
                variables,
                group=None,
                extra_write=0,
                write_from=None,
            )
        with pytest.raises(PublicationError, match="republish_reason"):
            prepare_step(
                spans,
                runner.device,
                buffers=variables,
                ratios=(1, 2),
                publication_group=runner.h2d_groups["v41_step"],
            )
        assert all(torch.equal(variables[n].cpu, value) for n, value in before.items())
        graphs[runner._fv_idx].replay()
        saved.append(
            (
                {n: copies[runner._fv_idx][n].clone() for n in expected},
                expected,
                metadata.positions.clone(),
                metadata.batch_ids.clone(),
                spans,
            )
        )
        for plan in plans.values():
            assert plan.write_plan_gpu.shape[0] == 16
        runner._mark_staging_h2d_enqueued()
        runner._record_forward_vars_event()
    torch.cuda.synchronize()
    for actual, expected, positions, batch_ids, spans in saved:
        for name, (values, count) in expected.items():
            assert torch.equal(
                actual[name][:count].cpu().view(torch.uint8), values.view(torch.uint8)
            ), name
            assert torch.all(actual[name][count:].cpu() == 77)
        expected_positions = [
            p for span in spans for p in range(span.position, span.end)
        ]
        expected_ids = [i for i, span in enumerate(spans) for _ in range(span.length)]
        n = len(expected_positions)
        assert positions.cpu().tolist() == expected_positions + [0] * (16 - n)
        assert batch_ids.cpu().tolist() == expected_ids + [-1] * (16 - n)


def test_v4_tbo_plan_allocations_follow_actual_runner_slots(monkeypatch):
    from atom.model_engine.model_runner import ModelRunner
    from atom.model_ops.attentions.deepseek_v4_attn import (
        DeepseekV4AttentionMetadataBuilder,
    )

    runner = ModelRunner.__new__(ModelRunner)
    runner.device = torch.device("cuda", 0)
    runner.config = SimpleNamespace(
        pipeline_parallel_size=2,
        enable_tbo=True,
        enable_tbo_decode=True,
        prefill_context_parallel_size=1,
    )
    runner.enforce_eager = True
    runner.forward_vars = {
        name: CpuGpuBuffer(32, dtype=torch.int32, device="cuda")
        for name in ("input_ids", "decode_src", "batch_info")
    }
    # The step buffers a micro-batch takes its common copies of.
    for name, size, dtype in (
        ("cu_seqlens_q", (5,), torch.int32),
        ("batch_id_per_q_token", (32,), torch.int32),
        ("slot_mapping", (32,), torch.int64),
        ("context_lens", (4,), torch.int32),
        ("block_tables", (4, 4), torch.int32),
        ("cu_seqlens_k", (5,), torch.int32),
        ("num_cached_tokens", (4,), torch.int32),
        ("seq_starts", (4,), torch.int32),
    ):
        runner.forward_vars[name] = CpuGpuBuffer(
            *size, dtype=dtype, device="cuda", publication_group="seq_metadata"
        )
    runner.tokenID_processor = SimpleNamespace()
    builder = DeepseekV4AttentionMetadataBuilder.__new__(
        DeepseekV4AttentionMetadataBuilder
    )
    builder.device = runner.device
    builder.model_runner = runner
    builder.max_num_batched_tokens = 32
    builder.max_bs = 4
    builder.window_size = 4
    builder.max_decode_tokens = 16
    builder.index_topk = 4
    builder.max_committed_hca = 4
    builder.block_table_cols = 4
    builder._indexer_fp4 = False
    builder._unique_compress_ratios_overlap = [(4, True)]
    builder._alloc_v4_metadata_buffers()
    runner._init_forward_vars_ring()
    runner._init_h2d_publication()
    previous = None
    results = []
    for step in range(5):
        runner._advance_forward_vars()
        runner._gate_staging_reuse()
        current = runner.forward_vars["ub0_v4_compress_plan_4"]
        assert current is not previous
        previous = current
        torch.cuda._sleep(2_000_000)
        per_step = []
        for index in range(2):
            context = np.array([4 + step * 4 + index], dtype=np.int32)
            plans = builder._build_compress_plans(
                np.array([4], dtype=np.int32),
                context,
                extra_write=0,
                buf_prefix_ubatch=f"ub{index}_",
            )
            source = runner.forward_vars[f"ub{index}_v4_compress_plan_4"]
            count = plans[4].num_compress
            per_step.append(
                (
                    plans[4].compress_plan_gpu[:count].clone(),
                    source.np[:count].copy(),
                )
            )
        results.extend(per_step)
        runner._mark_staging_h2d_enqueued()
        runner._record_forward_vars_event()
    torch.cuda.synchronize()
    for actual, expected in results:
        np.testing.assert_array_equal(actual.cpu().numpy(), expected)


def test_v4_mtp_uses_immutable_prefix_after_verify_owner_is_sealed(monkeypatch):
    from atom.model_engine.kv_block import STATE_SLOT_CLASS
    from atom.model_ops.attentions import deepseek_v4_attn as v4
    from atom.utils.h2d import PublicationOwner

    buf = CpuGpuBuffer(9, dtype=torch.int32, device="cuda")
    owner = PublicationOwner("cuda", torch.cuda.Event())
    owner.bind(buf, "v4_qo_indptr")
    constants = torch.arange(9, device="cuda", dtype=torch.int32)
    variables = {
        "v4_qo_indptr": buf,
        "v4_draft_qo_indptr": constants,
        "v4_empty_kv_indptr": torch.zeros(9, device="cuda", dtype=torch.int32),
        "v4_kv_indptr_swa": torch.zeros(9, device="cuda", dtype=torch.int32),
        "v4_kv_indices_swa": torch.zeros(32, device="cuda", dtype=torch.int32),
        "batch_id_per_q_token": CpuGpuBuffer(8, dtype=torch.int32, device="cuda"),
    }
    owner.completion.record()
    owner.begin()
    buf.np[:] = [0, 1, 2, 3, 4, 4, 4, 4, 4]
    torch.cuda._sleep(2_000_000)
    buf.copy_to_gpu()
    owner.finish()
    builder = v4.DeepseekV4AttentionMetadataBuilder.__new__(
        v4.DeepseekV4AttentionMetadataBuilder
    )
    builder.model_runner = SimpleNamespace(
        forward_vars=variables, pool_plan=SimpleNamespace(entries={STATE_SLOT_CLASS: 2})
    )
    builder._mtp_layers_are_swa_only = True
    builder.window_size = 4
    builder._kv_fp8 = True
    # The fp8 decode kernel's split plan is not under test here.
    builder._decode_split_plan = lambda rows, kv_len: None
    builder.row_ids = torch.arange(8, device="cuda", dtype=torch.int32)
    builder.pool_geometry = object()
    builder._dest_row_buffers = dict
    metadata = SimpleNamespace(
        context_lens=torch.full((4,), 7, device="cuda", dtype=torch.int32),
        state_slot_out=torch.arange(4, device="cuda", dtype=torch.int32),
    )
    monkeypatch.setattr(
        v4, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata)
    )
    monkeypatch.setattr(v4, "write_v4_paged_decode_indices", lambda **kwargs: None)
    builder.prepare_mtp_decode(2, 1, 7, torch.arange(4, device="cuda"))
    assert metadata.qo_indptr.data_ptr() == constants.data_ptr()
    assert metadata.qo_indptr.cpu().tolist() == [0, 1, 2, 3, 4]
    assert buf.gpu.cpu().tolist() == [0, 1, 2, 3, 4, 4, 4, 4, 4]
    assert buf.cpu.tolist() == [0, 1, 2, 3, 4, 4, 4, 4, 4]


@pytest.mark.parametrize("pp_size", [1, 2])
def test_v41_combined_publication_precedes_indptr_consumer(monkeypatch, pp_size):
    from atom.model_ops.attentions.deepseek_v41 import cache as cache_module

    runner, builder = v41_runner(monkeypatch, pp_size)
    builder.device = runner.device
    builder.block_size = builder.geometry.block_size
    builder.cache = cache_module.PagedAttentionCache(
        builder.geometry, 8, 4, runner.device, max_tokens=32
    )
    original = cache_module.fill_step_indptrs
    observed = []

    def consume(step, geometry, buffers):
        group = runner.h2d_groups["step_metadata"]
        assert group._backend.kernel is not None
        assert runner.h2d_groups["v4_plans"]._backend is None
        assert runner.h2d_groups["v41_step"]._backend is None
        # Clone before the real first consumer, on the same stream: this sees
        # the bytes available to indptr construction, including all padding.
        # The counts the publish consumed (`publish` clears the producers').
        observed.append(
            [
                (member.destination[:count].clone(), member.source[:count].clone())
                for member, count in zip(group.members, group._counts)
                if count is not None
            ]
        )
        return original(step, geometry, buffers)

    monkeypatch.setattr(cache_module, "fill_step_indptrs", consume)
    keys = {}
    for iteration, lengths in enumerate(([4, 1, 2],) * 4 + ([1, 3],) * 4):
        runner._advance_forward_vars()
        runner._gate_staging_reuse()
        slots = [2, 0, 1][: len(lengths)]
        blocks = tuple((slot,) for slot in slots)
        batch = SimpleNamespace(
            is_dummy_run=False,
            req_ids=tuple(100 + slot for slot in slots),
            num_scheduled_tokens=np.asarray(lengths, dtype=np.int32),
            context_lens=np.asarray(lengths, dtype=np.int32) + 8 + iteration,
            state_slots_committed=slots,
            block_tables=blocks,
            total_seqs_num=len(lengths),
            total_tokens_num=sum(lengths),
            replaying=None,
            is_final_chunk=None,
        )
        torch.cuda._sleep(2_000_000)
        metadata, _ = builder._prepare(batch, 4, 16, max_q_len=4, tentative=True)
        group = runner.h2d_groups["step_metadata"]
        table_count = group._counts[group.indices["block_tables"]]
        assert table_count == (None if keys.get(runner._fv_idx) == blocks else 4)
        keys[runner._fv_idx] = blocks
        assert metadata.state_slot_out.shape == (4,)
        assert metadata.step.positions.shape == (16,)
        # the forward's first index reader
        builder.cache.indptrs(metadata.step)
        # A plan was already included in the combined publication: its own
        # group still rejects duplicate writes before touching pinned sources.
        with pytest.raises(PublicationError, match="republish_reason"):
            builder._compress_plans(
                metadata.step.requests,
                runner.forward_vars,
                group=None,
                extra_write=0,
                write_from=None,
            )
        runner._mark_staging_h2d_enqueued()
        runner._record_forward_vars_event()
    torch.cuda.synchronize()
    assert len(observed) == 8
    for fields in observed:
        for gpu, cpu in fields:
            assert torch.equal(gpu.cpu().view(torch.uint8), cpu.view(torch.uint8))


@pytest.mark.parametrize("source", ["query_prefix", "block_tables"])
def test_v41_standalone_producer_rejects_before_source_rewrite(monkeypatch, source):

    runner, _ = v41_runner(monkeypatch, 1)
    var = runner.forward_vars
    spans = [PagedRequest(0, 4, 0, 1, 0, (7,))]
    runner._gate_staging_reuse()
    if source == "query_prefix":
        buf = var["cu_seqlens_q"]
        buf.np[:3] = [0, 2, 2]
    else:
        buf = var["block_tables"]
        buf.np[:2] = 3
    before = buf.cpu.clone()
    torch.cuda._sleep(20_000_000)
    buf.copy_to_gpu(2 if source == "block_tables" else 3)
    observed = buf.gpu.clone()
    try:
        with pytest.raises(PublicationError, match="republish_reason"):
            if source == "block_tables":
                publish_tables(buf, spans, 2)
            else:
                prepare_step(
                    spans,
                    runner.device,
                    buffers=var,
                    running_bs=2,
                    running_tokens=4,
                    state_slot_out=torch.zeros(2, dtype=torch.int32, device="cuda"),
                    publication_group=runner.h2d_groups["v41_step"],
                )
    finally:
        runner._mark_staging_h2d_enqueued()
        torch.cuda.synchronize()
    assert torch.equal(buf.cpu, before)
    count = 2 if source == "block_tables" else 3
    assert torch.equal(observed[:count].cpu(), before[:count])


def test_dummy_storage_isolation_survives_shared_metadata():
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry = V41PoolGeometry(1, ((0, 2),), 32, 4, 512, 32)
    builder.block_size, builder.device = 32, "cuda"
    builder.score_workspace = None
    # No reserved SWA staging source: a cache stages its own when it needs one.
    builder._prefill_window_staging = None
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(4, 36, 4, "cuda", builder.geometry)
    )
    serving = builder.cache = PagedAttentionCache(builder.geometry, 8, 4, "cuda")
    serving.backing.fill_(17)
    before = serving.backing.clone()
    batch = SimpleNamespace(
        is_dummy_run=True,
        req_ids=(-1, -2),
        num_scheduled_tokens=(34, 2),
        context_lens=(34, 2),
        state_slots_committed=(),
        block_tables=((0,), (0,)),
        total_seqs_num=2,
        total_tokens_num=36,
        replaying=None,
        is_final_chunk=None,
    )
    from tests.attentions.deepseek_v41.helpers import stage_query_layout

    stage_query_layout(builder, batch.num_scheduled_tokens, 4, 36)
    metadata, _ = builder._prepare(batch, 4, 36)
    private, step = metadata.cache, metadata.step
    assert private is not serving and metadata.dummy
    assert not hasattr(step.requests[0], "block_ids")
    assert step.block_tables[:2, :2].tolist() == [[0, 1], [2, 0]]
    kv = torch.full(
        (1, step.running_tokens, 512), 3, dtype=torch.bfloat16, device="cuda"
    )
    old_state, old_pages = private.state_bytes.clone(), private.page_bytes.clone()
    private.write_window(0, kv, step)
    projected = torch.full(
        (1, step.running_tokens, 512), 5, dtype=torch.float32, device="cuda"
    )
    compressor = SimpleNamespace(
        ratio=2,
        ape=torch.zeros(2, 512, dtype=torch.float32, device="cuda"),
        norm=SimpleNamespace(
            weight=torch.ones(512, dtype=torch.float32, device="cuda"), eps=1e-6
        ),
    )
    angles = torch.zeros(64, 32, dtype=torch.bfloat16, device="cuda")
    rope = SimpleNamespace(cos_cache=angles + 1, sin_cache=angles, rope_dim=64)
    private.compress(0, compressor, projected, projected, step, rope)
    torch.cuda.synchronize()
    assert torch.equal(serving.backing, before)
    assert not torch.equal(private.state_bytes, old_state)
    assert not torch.equal(private.page_bytes, old_pages)
