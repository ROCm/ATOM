# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native CSA2 mixed extends, including publication of two independent query layouts."""

import sys
from contextlib import nullcontext
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs, atom_without_aiter

from atom.model_engine.scheduler import ScheduledBatch
from atom.model_engine.sequence import BlockTable, SequenceType
from atom.model_engine.state_runtime import StateMaintenanceOps
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from atom.utils.h2d import PublicationOwner
from tests.attentions.deepseek_v41.helpers import (
    PagedRequest,
    cpu_metadata_builder,
    metadata_buffers,
    prepare_step,
    stage_query_layout,
)


@pytest.fixture
def builder():
    with atom_without_aiter() as load:
        backend = load("atom.model_ops.attentions.deepseek_v41.backend")
        cls = backend.DeepseekV41MetadataBuilder
        b = cls.__new__(cls)
        b.geometry = V41PoolGeometry(1, ((0, 2),), 32, 4, 512, 32)
        b.device, b.block_size, b.max_num_batched_tokens = "cpu", 32, 16
        b._prefill_window_fusion = False
        b.score_workspace = b._prefill_window_staging = b.cache = b.engram = None
        b.config = SimpleNamespace(
            engram_layer_ids=(),
            engram_max_ngram_size=2,
            engram_n_heads=1,
            engram_head_dim=2,
        )
        b.model_runner = SimpleNamespace(
            forward_vars=metadata_buffers(4, 16, 4, "cpu", b.geometry),
            config=SimpleNamespace(enable_tbo=False, enable_mixed_prefill_decode=True),
            pool_plan=SimpleNamespace(entries={backend.STATE_SLOT_CLASS: 4}),
        )
        var = b.model_runner.forward_vars
        var["positions"].publication_group = "v41_step"
        var.update(
            b._step_buffer_copies("mixed_", ("cu_seqlens_q", "batch_id_per_q_token"))
        )
        yield b


@pytest.mark.parametrize(
    "kv_dtype,layout,mixed,bounded,expected",
    [
        ("fp8", "mfma", True, True, ((2, 192), 1, (2, 64))),
        ("bf16", "mfma", True, True, (1,)),
        ("fp4", "mfma", True, True, (1,)),
        ("fp8", "preshuffle", True, True, (1,)),
        ("fp8", "natural", True, True, (1,)),
        ("fp8", "mfma", False, True, (1,)),
        ("fp8", "mfma", True, False, ()),
    ],
)
def test_request_graphs_follow_native_builder_configuration(
    monkeypatch, fp8_backend, kv_dtype, layout, mixed, bounded, expected
):
    monkeypatch.setenv("ATOM_DECODER_GRAPH_SIZES", "-1,0,1")
    monkeypatch.setenv("ATOM_MIXED_DECODER_GRAPH_SIZES", "2x64,2x192")
    builder = cpu_metadata_builder(
        monkeypatch,
        "gfx950",
        kv_dtype,
        True,
        bounded,
        mixed=mixed,
        tokens=256,
        index_layout=layout,
    )
    builder.model_runner.capture_sizes = [1, 2]
    keys = builder.prefill_req_graph_sizes
    assert keys == expected
    builder.bind_request_graphs(SimpleNamespace(decoder_peer_graph_sizes=lambda: keys))
    # Keys arrive in descending capture order. At the boundary both fit.
    for live, width in ((64, 64), (65, 192)):
        sync = SimpleNamespace(
            backend_rows_per_dp_rank=np.array([live, 0]),
            scheduled_tokens_per_dp_rank=np.array([live, 1]),
            final_requests_per_dp_rank=np.array([2, 1]),
        )
        key = (2, width)
        assert builder.select_request_graph(2, sync) == (
            key if key in expected else None
        )


def test_mixed_capture_excludes_single_requests_and_wide_tails(builder, monkeypatch):
    builder._decoder_replays = True
    builder.max_bs = 80
    builder.max_num_batched_tokens = 2048
    builder.geometry = replace(
        builder.geometry,
        window_size=128,
        kv_dtype="fp8",
        index_fp4=True,
        index_layout="mfma",
        index_dim=128,
        index_block_rows=8,
    )
    builder.model_runner.capture_sizes = [1, 16, 32, 48, 64]
    monkeypatch.setenv("ATOM_DECODER_GRAPH_SIZES", "16")
    monkeypatch.setenv(
        "ATOM_MIXED_DECODER_GRAPH_SIZES",
        "1x64,32x576,32x577,32x1088,32x2048,48x1088,64x2048",
    )
    keys = builder.prefill_req_graph_sizes
    assert keys == (16, (32, 576))
    builder.bind_request_graphs(SimpleNamespace(decoder_peer_graph_sizes=lambda: keys))
    # The full-window graph is untouched. A wide mixed group falls back.
    assert builder.select_request_graph(16, None) == 16
    for live in (576, 592):
        sync = SimpleNamespace(
            backend_rows_per_dp_rank=np.array([live, 0, 0, 0]),
            scheduled_tokens_per_dp_rank=np.array([live, 10, 8, 0]),
            final_requests_per_dp_rank=np.array([22, 10, 8, 0]),
        )
        assert builder.select_request_graph(32, sync) == (
            (32, 576) if live == 576 else None
        )


def test_mixed_capture_keys_follow_request_ladder_and_buffer_limits(
    builder, monkeypatch
):
    builder._decoder_replays = True
    builder.max_bs = 6
    builder.model_runner.capture_sizes = [4, 2, 1]
    monkeypatch.setenv("ATOM_DECODER_GRAPH_SIZES", "1,2")
    monkeypatch.setenv(
        "ATOM_MIXED_DECODER_GRAPH_SIZES",
        "3x5,4x7,4x7,4x16,4x17,5x9,5x17,7x7",
    )
    assert builder.prefill_req_graph_sizes == ()  # FP8 index
    builder.geometry = replace(
        builder.geometry,
        index_fp4=True,
        index_layout=None,
        index_dim=128,
        index_block_rows=8,
    )
    assert builder.prefill_req_graph_sizes == (2, 1)  # BF16 KV
    builder.geometry = replace(builder.geometry, kv_dtype="fp8", index_layout="natural")
    assert builder.prefill_req_graph_sizes == (2, 1)  # gfx1250
    builder.geometry = replace(builder.geometry, index_layout="mfma")
    # Full windows take precedence. Three rounds up to four, five stays exact.
    assert builder.prefill_req_graph_sizes == ((4, 16), (5, 9), 2, (4, 7), 1)
    # Row 17 fits five windows but exceeds the 16-row buffer. With
    # room for it, four windows still hold only 16 rows.
    builder.max_num_batched_tokens = 17
    assert builder.prefill_req_graph_sizes == ((5, 17), (4, 16), (5, 9), 2, (4, 7), 1)
    with pytest.raises(ValueError, match="Invalid mixed"):
        builder.build_for_req_graph_capture((3, 5))
    monkeypatch.setenv("ATOM_MIXED_DECODER_GRAPH_SIZES", "2x4")
    with pytest.raises(ValueError, match="conflicts"):
        _ = builder.prefill_req_graph_sizes
    for invalid in ("4", "4x", "4x3", "0x4", "4x4x4"):
        monkeypatch.setenv("ATOM_MIXED_DECODER_GRAPH_SIZES", invalid)
        with pytest.raises(ValueError, match="ATOM_MIXED_DECODER_GRAPH_SIZES"):
            _ = builder.prefill_req_graph_sizes
    builder.model_runner.config.enable_mixed_prefill_decode = False
    assert builder.prefill_req_graph_sizes == (2, 1)
    builder.model_runner.config.enable_mixed_prefill_decode = True
    monkeypatch.delenv("ATOM_MIXED_DECODER_GRAPH_SIZES")
    assert builder.prefill_req_graph_sizes == (2, 1)
    builder._decoder_replays = False
    assert builder.prefill_req_graph_sizes == ()


def test_mixed_recordings_and_peers_use_the_same_tail_shape(builder, monkeypatch):
    """Exercise the runner and metadata publisher. Only GPU launches and DP
    communication are replaced. The last rank has no requests at all."""
    from test_forward_mode import _batch, _decide

    from atom.model_ops.attentions.deepseek_v41.backend import DECODER_ROWS

    with atom_without_aiter() as load:
        mr = load("atom.model_engine.model_runner")
        runtime = load("atom.models.deepseek_v41.runtime")
        dg = load("atom.models.deepseek_v41.decoder_graph")
    runner = builder.model_runner
    runner.capture_sizes = [4, 2, 1]
    builder.max_bs, builder._decoder_replays = 4, True
    # The OPUS indexer needs 64 compressed rows in each ratio-2 page.
    builder.block_size = 128
    builder.geometry = replace(
        builder.geometry,
        block_size=builder.block_size,
        index_fp4=True,
        index_layout="mfma",
        index_dim=128,
        index_block_rows=8,
        kv_dtype="fp8",
    )
    monkeypatch.setenv("ATOM_DECODER_GRAPH_SIZES", "1")
    monkeypatch.setenv("ATOM_MIXED_DECODER_GRAPH_SIZES", "4x4,4x7,4x7,3x5")
    var = runner.forward_vars
    tail = builder._step_buffer_copies(DECODER_ROWS, builder._step_buffer_names())
    tail.update(builder._decoder_layout_buffers())
    var.update(tail)
    var["batch_info"] = SimpleNamespace(gpu=torch.zeros(2, dtype=torch.int32))
    owner = runner.h2d_owner = PublicationOwner("cpu")
    members = {
        "early": ("cu_seqlens_q", "batch_id_per_q_token"),
        "step_metadata": builder.h2d_group_members()["step_metadata"],
        f"{DECODER_ROWS}v41_step": tail,
    }
    runner.h2d_groups = {
        group: owner.group(group, [owner.bind(var[n], n) for n in names])
        for group, names in members.items()
    }
    builder.cache = builder._allocate_cache(8, 4)
    recorded = {}
    decoder = dg.DecoderGraph(
        SimpleNamespace(
            decoder_specs=(),
            parallel_config=SimpleNamespace(data_parallel_size=4, data_parallel_rank=1),
            window=builder.geometry.window_size,
            tail_capacity=builder.max_num_batched_tokens,
        )
    )

    def decode(forward, plan, stages, rows, fused):
        tail, queries = stages
        return tail.tokens_across_dp, queries.tokens_across_dp

    decoder._decode = decode
    # Stub only device operations. DecoderGraph.run supplies the key to
    # record, look up the recorded inputs and replay on every rank.
    inputs = {}

    def record(fn, args, *, key):
        # The first collective covers the recorded tail, the last one
        # has a single query per request slot.
        requests = key[0] if isinstance(key, tuple) else key
        assert fn(*args) == ((len(args[0]),) * 4, (requests,) * 4)
        inputs[key] = args
        return key

    def replay(args, *, key):
        assert args is inputs[key]
        return key

    decoder.graph = SimpleNamespace(
        record=record,
        keys=inputs.keys,
        has=inputs.__contains__,
        inputs=inputs.__getitem__,
        replay=replay,
    )
    monkeypatch.setattr(
        dg,
        "gather_rows",
        lambda rows, *args, dim, out=None: args if out is None else out,
    )
    model = SimpleNamespace(replay=True, decoder=decoder)
    model.decoder_peer_graph_sizes = (
        lambda: runtime.DeepseekV41RuntimeModel.decoder_peer_graph_sizes(model)
    )
    runner.model, runner.rank, runner.attn_metadata_builder = model, 1, builder
    runner.running_tokens_per_dp_rank = np.zeros(4, np.int32)
    runner.capture_vote = lambda: None
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def build(fn, key):
        owner.begin()
        built = fn(key)
        owner.finish()
        return built

    def run(metadata, context, tr_graph=None):
        forward = SimpleNamespace(
            attn_metadata=metadata,
            context=context,
            tr_graph=tr_graph,
            dp_metadata=object(),
        )
        plan = metadata.step.decoder
        return decoder.run(
            forward, plan, torch.zeros(1, plan.tail.running_tokens, 4), ()
        )

    def capture(metadata, context, mode):
        if mode == "record_req":
            context.running_tokens_across_dp = tuple(runner.running_tokens_per_dp_rank)
            key = run(metadata, context, mode)
            recorded[key] = [span.length for span in metadata.step.requests]

    runner._build_capture, runner._run_capture_prefill = build, capture
    mr.ModelRunner._record_prefill_req_graphs(runner)
    assert recorded == {(4, 7): [2, 2, 2, 1], (4, 4): [1] * 4, 1: [4]}
    assert builder.select_request_graph(1, None) == 1

    # Mixed, pure decode, pure prefill and idle ranks share one recording.
    votes = [
        (6, 3, 1, 0, 3, 6),
        (2, 2, 0, 0, 2, 0),
        (4, 1, 1, 0, 1, 0),
        (0, 0, 0, 0, 0, 0),
    ]

    def gather(out, local, group):
        assert tuple(local.tolist()) == votes[rank]
        for dest, vote in zip(out, votes):
            dest.copy_(torch.tensor(vote, dtype=local.dtype))

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    context = {}
    monkeypatch.setattr(mr, "set_forward_context", lambda **kw: context.update(kw))
    for rank, lengths in enumerate(([4, 1, 1], [1, 1], [4], [])):
        n, prefills = len(lengths), votes[rank][2]
        batch = _batch(seqs=n, tokens=sum(lengths), prefill_tokens=4 * prefills)
        batch.is_mixed = rank == 0
        batch.total_seqs_num_prefill = prefills
        batch.total_seqs_num_decode = batch.total_tokens_num_decode = n - prefills
        batch.num_scheduled_tokens = np.asarray(lengths, np.int32)
        batch.req_ids = tuple(range(n))
        batch.is_final_chunk = [True] * n
        batch.context_lens = lengths
        batch.state_slots_committed = list(range(n))
        batch.block_tables = [BlockTable([i + 1]) for i in range(n)]
        batch.replaying = {}
        batch.state_maintenance_ops = StateMaintenanceOps()
        batch.decoder_output_requests = lambda n=n: n
        mode = _decide(
            batch,
            dp_size=4,
            dp_group=object(),
            capture_sizes=np.array([1, 2, 4], np.int32),
            prefill_buckets=(8,),
            backend_rows=builder.dp_step_rows(batch),
            select_request_graph=builder.select_request_graph,
            running_tokens_per_dp_rank=runner.running_tokens_per_dp_rank,
        )
        assert mode.uniform_decoder_tail and mode.request_graph_key == (4, 7)
        owner.begin()
        builder.publish_query_metadata(
            batch.num_scheduled_tokens[int(batch.is_mixed) :], 4, 8
        )
        mr.ModelRunner.prepare_inputs(
            runner, batch, torch.arange(8), mode, spec_decode_indices=None
        )
        owner.finish()
        plan = context["attn_metadata"].step.decoder
        assert (plan.last.numel(), plan.bucket_rows) == (4, 7)
        assert plan.tail.running_tokens == 7
        assert plan.filled == (6, 2, 4, 0)[rank]
        replayed = run(context["attn_metadata"], SimpleNamespace(forward_mode=mode))
        assert replayed == mode.request_graph_key
        assert plan.tail_rows[: plan.filled].tolist() == list(range(plan.filled))

    # Without mixed scheduling, even a real full-window recording
    # must not bind the shared selector.
    runner.config.enable_mixed_prefill_decode = False
    inputs.clear()
    mr.ModelRunner._record_prefill_req_graphs(runner)
    assert set(inputs) == {1}
    assert builder.select_request_graph is None
    runner.config.enable_mixed_prefill_decode = True
    mr.ModelRunner._record_prefill_req_graphs(runner)
    assert builder.select_request_graph(4, mode.sync) == (4, 7)

    # A wake pass can request the same shapes but record none of them
    # when the decoder consumes selections carried by the encoder.
    inputs.clear()
    runner._run_capture_prefill = lambda *_: None
    mr.ModelRunner._record_prefill_req_graphs(runner)
    assert (4, 7) in builder.prefill_req_graph_sizes
    assert builder.select_request_graph(4, mode.sync) is None
    assert builder.select_request_graph(1, None) is None

    # An empty capture pass must also clear the selector.
    monkeypatch.setenv("ATOM_DECODER_GRAPH_SIZES", "")
    monkeypatch.delenv("ATOM_MIXED_DECODER_GRAPH_SIZES")
    mr.ModelRunner._record_prefill_req_graphs(runner)
    assert builder.select_request_graph is None


def test_sglang_pure_prefill_and_capture_publish_decoder(builder, monkeypatch):
    from atom.model_ops.attentions.deepseek_v41.backend import DECODER_ROWS

    # The real adapter only needs SGLang's pools for live scheduling.
    pools = ModuleType("sglang.srt.model_executor.forward_context")
    info = ModuleType("sglang.srt.model_executor.forward_batch_info")
    info.ForwardMode = type("ForwardMode", (), {})

    def unused_pool():
        raise AssertionError("staging a supplied batch should not query SGLang pools")

    pools.get_req_to_token_pool = pools.get_token_to_kv_pool = unused_pool
    with atom_under_stubs() as load, monkeypatch.context() as patch:
        patch.setitem(sys.modules, pools.__name__, pools)
        patch.setitem(sys.modules, info.__name__, info)
        cls = load("atom.plugin.sglang.deepseek_v41_bridge")._make_builder_cls()
    plugin = cls.__new__(cls)
    plugin.__dict__.update(vars(builder))
    plugin._decoder_replays, plugin.max_bs = True, 4
    runner = plugin.model_runner
    var = runner.forward_vars
    tail = plugin._step_buffer_copies(DECODER_ROWS, plugin._step_buffer_names())
    tail.update(plugin._decoder_layout_buffers())
    var.update(tail)
    owner = runner.h2d_owner = PublicationOwner("cpu")
    members = {
        "early": ("cu_seqlens_q", "batch_id_per_q_token"),
        "step_metadata": plugin.h2d_group_members()["step_metadata"],
        f"{DECODER_ROWS}v41_step": tail,
    }
    runner.h2d_groups = {
        group: owner.group(group, [owner.bind(var[n], n) for n in names])
        for group, names in members.items()
    }
    plugin.cache = plugin._allocate_cache(8, 4)
    plugin.cache._sglang_h2d_owner = PublicationOwner("cpu")
    batch = SimpleNamespace(
        is_dummy_run=False,
        req_ids=(10, 11),
        num_scheduled_tokens=(6, 2),
        context_lens=(6, 2),
        state_slots_committed=(1, 2),
        block_tables=((1,), (2,)),
        total_seqs_num=2,
        total_tokens_num=8,
        is_final_chunk=(True, False),
        replaying={},
        decoder_replays=True,
    )
    metadata, _ = plugin.prepare_prefill(batch, 2, 8)
    plan = metadata.step.decoder
    assert plan.tail_rows[: plan.filled].tolist() == [2, 3, 4, 5]
    assert plan.last_rows.tolist() == [5]
    batch.decoder_replays = False
    metadata, _ = plugin.prepare_prefill(batch, 2, 8)
    assert metadata.step.decoder is None

    plugin._sglang_capture_inputs = ((3, 0), torch.arange(16))
    plugin._prepare = Mock(wraps=plugin._prepare)
    metadata, _ = plugin.build_for_token_graph_capture(8)
    assert "decoder_tail_rows" not in plugin._prepare.call_args.kwargs
    plan = metadata.step.decoder
    assert plan.last_rows.tolist() == [3, 7]
    assert plan.tail.slots.tolist() == [3, 0]
    metadata, _ = plugin._build_for_prefill_capture(
        (2, 2), finishing=True, decoder_tail_rows=4
    )
    assert metadata.step.decoder.bucket_rows == 4
    batch.decoder_replays, batch.is_final_chunk = True, (False, False)
    metadata, _ = plugin.prepare_prefill(batch, 2, 8)
    assert metadata.step.decoder.filled == 0


@pytest.mark.parametrize(
    "bounded,finishing,recorded,width",
    [
        (False, True, False, 0),
        (True, True, False, 0),
        (True, False, False, 0),
        (True, True, True, 0),
        (True, False, True, 0),
        (True, True, True, 8),
        (True, False, True, 4),
        (True, True, True, 4),  # five live rows
        (True, True, True, 17),  # sixteen rows of storage
    ],
)
def test_mixed_extend_preserves_two_layouts_and_commits_each_request(
    builder, bounded, finishing, recorded, width
):
    from atom.model_ops.attentions.deepseek_v41.backend import DECODER_ROWS

    var = builder.model_runner.forward_vars
    members = builder.h2d_group_members()["step_metadata"]
    owner = PublicationOwner("cpu")
    group = owner.group("step_metadata", [owner.bind(var[n], n) for n in members])
    builder.model_runner.h2d_groups = {"step_metadata": group}
    if bounded:
        builder._decoder_replays = True
        builder.max_bs = 4
        bufs = builder._step_buffer_copies(DECODER_ROWS, builder._step_buffer_names())
        bufs.update(builder._decoder_layout_buffers())
        var.update(bufs)
        name = f"{DECODER_ROWS}v41_step"
        builder.model_runner.h2d_groups[name] = owner.group(
            name, [owner.bind(buf, n) for n, buf in bufs.items()]
        )
    cache = builder.cache = builder._allocate_cache(8, 4)
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_final_chunk=[False, finishing, False],
        replaying={},
        req_ids=(82, 47, 16),
        num_scheduled_tokens=np.asarray([3, 6, 1], np.int32),
        state_slots_committed=[2, 0, 3],
        context_lens=[35, 11, 6],
        block_tables=[BlockTable([1, 4]), BlockTable([3]), BlockTable([6])],
        total_seqs_num=3,
        total_seqs_num_prefill=2,
        total_tokens_num=10,
        total_tokens_num_decode=1,
        total_seqs_num_decode=1,
        is_mixed=True,
        state_maintenance_ops=StateMaintenanceOps(),
    )
    cache.cursor[:, 0] = torch.tensor([5, 111, 32, 5])
    # The runner has already published the one local decode input row.
    stage_query_layout(builder, [1], 1, 1)
    owner.begin()
    key = (4, width) if width else 4 if recorded else None
    if finishing and width in (4, 17):
        with pytest.raises(ValueError, match="decoder tail does not fit"):
            builder.build(batch, 4, 12, 6, is_prefill=True, request_graph_key=key)
        return
    metadata, positions = builder.build(
        batch, 4, 12, 6, is_prefill=True, request_graph_key=key
    )
    builder.prepare_model_inputs(torch.arange(10), metadata)
    owner.finish()
    assert (
        metadata.is_mixed and metadata.step.is_prefill and not metadata.step.tentative
    )
    assert metadata.step.slots.tolist() == [2, 0, 3, 0]
    assert metadata.cu_seqlens_q.tolist() == [0, 3, 9, 10, 10]
    assert metadata.batch_id_per_q_token.tolist() == [0] * 3 + [1] * 6 + [2, -1, -1]
    assert positions.tolist() == [32, 33, 34, 5, 6, 7, 8, 9, 10, 5, 0, 0]
    assert metadata.step.block_tables[:3, :2].tolist() == [[1, 4], [3, 0], [6, 0]]
    assert metadata.sampled_token_indices.tolist() == [2, 8, 9]
    assert var["cu_seqlens_q"].gpu[:2].tolist() == [0, 1]
    assert var["batch_id_per_q_token"].gpu[:1].tolist() == [0]
    assert cache.cursor[:, 0].tolist() == [11, 111, 35, 6]
    if bounded:
        plan = metadata.step.decoder
        tail = plan.tail
        real_rows = [5, 6, 7, 8, 9] if finishing else [9]
        assert builder.dp_step_rows(batch) == len(real_rows)
        # The encoder ran 12 tokens. The decoder has four slots and
        # either four full windows or the selected mixed width.
        assert tail.running_tokens == ((width or 16) if recorded else len(real_rows))
        assert plan.bucket_rows == width
        assert plan.last.numel() == (4 if recorded else (2 if finishing else 1))
        assert plan.filled == plan.filled_gpu.item() == len(real_rows)
        assert plan.tail_rows[: plan.filled].tolist() == real_rows
        assert plan.last_rows.tolist() == ([8, 9] if finishing else [9])
        assert plan.finishing_gpu.item() == len(plan.last_rows)
        assert tail.positions[: plan.filled].tolist() == positions[real_rows].tolist()
        assert [s.slot for s in tail.requests] == ([0, 3] if finishing else [3])
        starts = [7, 0] if finishing else [0]
        assert tail.request_floors.tolist() == starts
        assert tail.swa_replay_start.tolist() == (
            starts + [0] * (4 - len(starts)) if recorded else starts
        )
        assert tail.block_tables[len(starts) - 1, 0].item() == 6

    # Same token and request buckets, a shorter continuation of 82 and two decodes.
    # 47 now follows 16; sampling and cache writes follow their new rows.
    batch.req_ids = (82, 16, 47)
    batch.num_scheduled_tokens = np.array([2, 1, 1], np.int32)
    batch.total_tokens_num = 4
    batch.total_seqs_num_prefill = 1
    batch.total_tokens_num_decode = batch.total_seqs_num_decode = 2
    batch.context_lens = [37, 7, 12]
    batch.block_tables = [BlockTable([1, 4]), BlockTable([6]), BlockTable([3])]
    batch.state_slots_committed = [2, 3, 0]
    batch.is_final_chunk = [True, False, False]
    stage_query_layout(builder, [1, 1], 2, 2)
    owner.begin()
    metadata, positions = builder.build(
        batch,
        4,
        12,
        3,
        is_prefill=True,
        request_graph_key=(4, width) if width else 4 if recorded else None,
    )
    builder.prepare_model_inputs(torch.arange(12), metadata)
    owner.finish()
    assert metadata.step.slots.tolist() == [2, 3, 0, 0]
    assert metadata.cu_seqlens_q.tolist() == [0, 2, 3, 4, 4]
    assert metadata.batch_id_per_q_token.tolist() == [0, 0, 1, 2] + [-1] * 8
    assert positions.tolist() == [35, 36, 6, 11] + [0] * 8
    assert metadata.sampled_token_indices.tolist() == [1, 2, 3]
    assert var["cu_seqlens_q"].gpu[:3].tolist() == [0, 1, 2]
    assert cache.cursor[:, 0].tolist() == [12, 111, 37, 7]
    if bounded:
        live = metadata.step.decoder
        assert live.tail_rows.data_ptr() == plan.tail_rows.data_ptr()
        assert live.tail.swa_replay_start.data_ptr() == tail.swa_replay_start.data_ptr()
        assert live.last_rows.tolist() == [1, 2, 3]
        assert live.tail.swa_replay_start.tolist() == (
            [35, 0, 0, 0] if recorded else [35, 0, 0]
        )
        if not recorded:
            assert live.tail.running_tokens == 4 and live.last.numel() == 3
            return

        # A pure decode peer joins the same request graph. Both stored floors
        # must be overwritten and its output rows stay native decode rows.
        reqs = (
            PagedRequest(47, 12, 0, 1, 0, (3,)),
            PagedRequest(82, 37, 1, 1, 2, (1, 4)),
        )
        step = prepare_step(reqs, "cpu", is_prefill=False)
        peer = SimpleNamespace(
            step=step, cache=cache, block_table_rows=[r.block_ids for r in reqs]
        )
        owner.begin()
        builder.prepare_decoder_peer(peer, 4, decoder_tail_rows=width)
        assert step.decoder.tail.running_tokens == (width or 16)
        owner.finish()
        assert step.decode and step.decoder.tail.is_prefill
        assert live.tail.swa_replay_start.tolist() == [0, 0, 0, 0]
        assert live.tail_rows[:2].tolist() == step.decoder.last_rows.tolist() == [0, 1]
        assert live.tail.positions[:2].tolist() == [12, 37]
        assert live.tail.slots.tolist() == [0, 2, 0, 0]


@pytest.mark.parametrize("fail", [False, True])
def test_private_profile_state_and_release(builder, monkeypatch, fail):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    try:
        with builder.temporary_profile_cache(5):
            assert builder.cache.num_pages == 5
            builder.seed_mixed_profile_state(
                SimpleNamespace(
                    state_slots_committed=[3, 1],
                    context_lens=[1024, 16],
                    num_scheduled_tokens=np.array([3, 1], dtype=np.int32),
                ),
                5,
            )
            assert builder.cache.cursor[:, 0].tolist() == [0, 15, 0, 1021]
            if fail:
                raise RuntimeError("failed probe")
    except RuntimeError as exc:
        assert fail and str(exc) == "failed probe"
    assert builder.cache is None


@pytest.mark.parametrize("dtype", ["bf16", "fp8", "fp4"])
def test_serving_prime_restores_only_synthetic_pages_and_slots(builder, dtype):
    from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan

    builder.geometry = replace(builder.geometry, kv_dtype=dtype)
    cache = builder.cache = builder._allocate_cache(6, 4)
    pages = [t for _, t in cache.page_regions] + [
        t for planes in cache.index_planes.values() for t in planes
    ]
    slots = [t for _, t in cache.state_regions]
    regions = [(t, 3) for t in pages] + [(t, 2) for t in slots]
    expected = [(t.data_ptr(), t[:used].clone()) for t, used in regions]
    # Simulate writes incurred on the bound cache. No other pages or slots
    # belong to this prime; their sentinels must survive the cleanup.
    for t, _ in regions:
        t.fill_(17)
    builder.seed_mixed_profile_state(
        SimpleNamespace(
            state_slots_committed=[0, 1],
            context_lens=[48, 19],
            num_scheduled_tokens=np.array([16, 1], np.int32),
        ),
        3,
    )
    assert cache.cursor[:2, 0].tolist() == [32, 18]
    cache.current_step = cache._probe_claim = cache._prepared_requests = object()
    overlap = SimpleNamespace(step=cache.current_step)
    builder.engram = SimpleNamespace(host=SimpleNamespace(overlap=overlap))
    builder.reset_cache_after_capture()
    assert builder.cache is cache and overlap.step is None
    assert cache.current_step is cache._probe_claim is cache._prepared_requests is None
    for (t, used), (address, before) in zip(regions, expected):
        assert t.data_ptr() == address
        assert torch.equal(t[:used], before)
        assert (t[used:] == 17).all()
    # The next graph capture without mixed priming has no scratch extent.
    pages[0][0].fill_(35)
    builder.reset_cache_after_capture()
    assert (pages[0][0] == 35).all()
    first = cache.begin_step(
        [RequestSpan(901, 0, 0, 1, 0)], block_tables=[[0]], is_prefill=True
    )
    cache.prepare_state(first)
    assert cache.cursor[0].tolist() == [0] + [-1] * builder.geometry.history_size


@pytest.mark.parametrize("fail", [False, True])
def test_profile_releases_arena_held_by_engram_overlap(builder, monkeypatch, fail):
    from torch.multiprocessing.reductions import StorageWeakRef

    from atom.model_ops.engram.device.staging import EngramStaging

    overlap = EngramStaging.__new__(EngramStaging)
    overlap.host = SimpleNamespace(max_num_tokens=1, buffers={})
    overlap.collective = None
    builder.engram = SimpleNamespace(host=SimpleNamespace(overlap=overlap))
    step = prepare_step([PagedRequest(0, 0, 0, 1, 0, (0,))], "cpu")
    synchronized = []

    def synchronize():
        assert overlap.step.cursor is builder.cache.cursor
        synchronized.append(StorageWeakRef(overlap.step.cursor.untyped_storage()))

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    outcome = (
        pytest.raises(RuntimeError, match="failed probe") if fail else nullcontext()
    )
    with outcome, builder.temporary_profile_cache(5):
        arena = StorageWeakRef(builder.cache.backing.untyped_storage())
        overlap.prepare(
            builder._engram_step(step, builder.cache, torch.tensor([1]), False), 1
        )
        if fail:
            raise RuntimeError("failed probe")
    assert synchronized == [arena]
    assert arena.expired()
    assert overlap.step is None


@pytest.fixture
def fp8_backend(monkeypatch):
    with atom_without_aiter() as load:
        backend = load("atom.model_ops.attentions.deepseek_v41.backend")
        query = Mock(return_value=True)
        monkeypatch.setattr(backend, "native_fp8_attention_on", query)
        yield query


@pytest.mark.parametrize("dpa", [False, True])
def test_only_native_mixed_fp8_requires_mxfp8_queries(monkeypatch, fp8_backend, dpa):
    fp8_backend.return_value = False
    cpu_metadata_builder(monkeypatch, "gfx942", "fp8", dpa, True)
    cpu_metadata_builder(monkeypatch, "gfx942", "bf16", dpa, True, mixed=True)
    fp8_backend.assert_not_called()
    with pytest.raises(ValueError, match="requires native MXFP8"):
        cpu_metadata_builder(monkeypatch, "gfx942", "fp8", dpa, True, mixed=True)
    fp8_backend.return_value = True
    builder = cpu_metadata_builder(monkeypatch, "gfx950", "fp8", dpa, True, mixed=True)
    model = builder.config
    heads = model.num_attention_heads if dpa else model.num_attention_heads // 4
    assert fp8_backend.call_count == 2
    for call in fp8_backend.call_args_list:
        assert call.args == (torch.device("cpu"), heads, model.head_dim)


def test_decoder_row_exchange_has_the_same_width_on_every_peer(builder):
    pure = SimpleNamespace(is_mixed=False, is_dummy_run=False)
    idle = SimpleNamespace(is_dummy_run=True)
    assert builder.dp_step_rows(pure) is None
    builder._decoder_replays = True
    assert builder.dp_step_rows(pure) == builder.dp_step_rows(idle) == 0
    builder.model_runner.config.enable_mixed_prefill_decode = False
    assert builder.dp_step_rows(pure) is None


@pytest.mark.parametrize("local", ["mixed", "prefill", "decode", "idle"])
@pytest.mark.parametrize("case", ["replay", "workspace", "image", "no_bucket", "eager"])
def test_dp_mixed_step_uses_a_common_prefill_bucket(builder, monkeypatch, local, case):
    from test_forward_mode import _batch, _decide, _fake_sync

    mixed = local == "mixed"
    seqs = 2 if local != "idle" else 0
    prefill = 4 if mixed else seqs if local == "prefill" else 0
    batch = _batch(seqs=seqs, tokens=5 if mixed else seqs, prefill_tokens=prefill)
    batch.is_mixed = mixed
    batch.multimodal_data = {0: object()} if mixed and case == "image" else {}
    batch.context_lens = [8] * seqs
    if mixed:
        batch.num_scheduled_tokens = np.array([4, 1], np.int32)
        batch.total_seqs_num_prefill = batch.total_tokens_num_decode = 1
    builder.score_workspace = SimpleNamespace(
        fits=lambda *args: not (mixed and case == "workspace")
    )
    vote = builder.step_needs_eager(batch)
    veto = case in ("workspace", "image")
    assert vote == (mixed and veto)
    _fake_sync(
        monkeypatch,
        peer_tokens=2 if mixed else 5,
        peer_bs=2,
        peer_prefill=not mixed,
        peer_needs_eager=not mixed and veto,
    )
    heights = np.zeros(2, np.int32)
    mode = _decide(
        batch,
        dp_size=2,
        dp_group=object(),
        step_needs_eager=vote,
        enforce_eager=case == "eager",
        prefill_buckets=(4,) if case == "no_bucket" else (4, 8, 16),
        running_tokens_per_dp_rank=heights,
    )
    assert bool(mode.sync.any_rank_needs_eager) == veto
    assert not mode.use_cudagraph
    assert mode.token_graph == mode.prefill_token_graph == (case == "replay")
    if case == "replay":
        assert mode.running_tokens == 8
        assert heights.tolist() == [8, 8]
    assert mode.is_prefill == (local != "decode")


@pytest.mark.parametrize(
    "replay,finishing,recordings,tail,queries",
    [
        (True, False, (), 1, 1),
        (True, True, (), 7, 2),
        (True, False, (1,), 1, 1),
        (True, False, (2,), 256, 2),
        (True, True, (2,), 256, 2),
        (False, False, (), None, None),
    ],
)
def test_bounded_mixed_exchange_with_unfinished_prefill_peer(
    seq_factory, monkeypatch, fp8_backend, replay, finishing, recordings, tail, queries
):
    """The decode anchor alone must keep the whole group in the decoder."""
    from atom.utils.forward_context import DPMetadata

    with atom_without_aiter() as load:
        mr = load("atom.model_engine.model_runner")
        bounded = load("atom.models.deepseek_v41.bounded_replay")
        builder = cpu_metadata_builder(
            monkeypatch, "gfx950", "fp8", True, replay, mixed=True, tokens=256
        )

    builder.score_workspace = SimpleNamespace(fits=lambda *_: True)
    prompt = seq_factory(list(range(6 if finishing else 8)))
    prompt.type = SequenceType.PREFILL
    decode = seq_factory([5, 6])
    decode.append_token(7)
    decode.type = SequenceType.DECODE
    batch = ScheduledBatch(
        seqs={prompt.id: prompt, decode.id: decode},
        num_scheduled_tokens=[6, 1],
        total_tokens_num=7,
        total_tokens_num_prefill=6,
        total_tokens_num_decode=1,
        total_seqs_num=2,
        total_seqs_num_prefill=1,
        total_seqs_num_decode=1,
        is_final_chunk=[finishing, False],
    )
    parallel = SimpleNamespace(data_parallel_rank=0, data_parallel_size=2)
    runner = mr.ModelRunner.__new__(mr.ModelRunner)
    runner.config = builder.model_runner.config
    runner.config.parallel_config = parallel
    runner.config.enable_dwdp = runner.config.enable_tbo_decode = False
    runner.attn_metadata_builder = builder
    runner.capture_sizes_np = np.array([1, 2], dtype=np.int32)
    runner.tbo_decode_graphs = False
    builder.select_request_graph = bounded.DecoderGraphSelector(recordings)
    runner.tokenID_processor = SimpleNamespace(is_pd_producer=False)
    running = runner.running_tokens_per_dp_rank = np.zeros(2, dtype=np.int32)
    monkeypatch.setattr(mr, "get_dp_group", lambda: SimpleNamespace(cpu_group=object()))

    def gather(out, local_row, group):
        out[0].copy_(local_row)
        # A pure prefill peer with no final rows joins the same exchange.
        peer = [8, 1, 1, 0, 0] + ([0] if replay else [])
        out[1].copy_(torch.tensor(peer, dtype=local_row.dtype))

    monkeypatch.setattr(torch.distributed, "all_gather", gather)

    class Decided(Exception):
        pass

    def after_decision(mode, batch):
        raise Decided(mode)

    runner._cut_ubatches = after_decision
    with pytest.raises(Decided) as stop:
        runner.prepare_model(batch)
    mode = stop.value.args[0]
    assert mode.is_prefill and batch.is_mixed
    assert not mode.sync.any_rank_needs_eager
    if not replay:
        assert mode.sync.backend_rows_per_dp_rank is None
        return
    forward = SimpleNamespace(
        context=SimpleNamespace(
            forward_mode=mode,
            is_prefill=mode.is_prefill,
            running_tokens_across_dp=running,
        ),
        dp_metadata=DPMetadata(running),
    )
    assert bounded.decoder_runs(forward)
    assert mode.uniform_decoder_tail == (2 in recordings)
    width = bounded.tail_width(
        mode.running_bs, builder.geometry.window_size, builder.max_num_batched_tokens
    )
    stages = bounded.decoder_stages(
        forward, parallel, width, mode.running_bs, replaying=True
    )
    assert stages[0].tokens_across_dp == (tail, 256)
    assert stages[1].tokens_across_dp == (queries, 2)


def test_compact_mixed_tail_cannot_alias_a_smaller_decoder_recording():
    with atom_without_aiter() as load:
        module = load("atom.models.deepseek_v41.decoder_graph")
        decoder = module.DecoderGraph(SimpleNamespace(decoder_specs=()))
    decoder.graph = SimpleNamespace(has=lambda key: key in {1, 2})
    mode = SimpleNamespace(req_graphs=True, uniform_decoder_tail=False)
    forward = SimpleNamespace(
        context=SimpleNamespace(forward_mode=mode, running_bs=4),
        attn_metadata=SimpleNamespace(is_mixed=True),
        tr_graph=None,
    )
    assert not decoder._replays(forward, 1)
    mode.uniform_decoder_tail = True
    forward.context.running_bs = 2
    assert decoder._replays(forward, 2)


@pytest.mark.parametrize(
    "tails,scheduled,finals,expected",
    [
        ((60, 64, 55, 1), (960, 1024, 2048, 128), (60, 64, 55, 1), 64),
        ((47, 180, 0, 0), (2048, 768, 1000, 64), (47, 53, 0, 64), 192),
        ((0, 180, 0, 0), (500, 768, 0, 64), (1, 53, 0, 64), 512),
        ((30, 513, 0, 0), (2048, 768, 0, 64), (30, 53, 0, 64), 0),
        ((0, 0, 0, 0), (128, 128, 0, 64), (1, 1, 0, 64), 0),
    ],
)
def test_choose_mixed_decoder_width(tails, scheduled, finals, expected):
    sync = SimpleNamespace(
        backend_rows_per_dp_rank=np.array(tails),
        scheduled_tokens_per_dp_rank=np.array(scheduled),
        final_requests_per_dp_rank=np.array(finals),
    )
    with atom_without_aiter() as load:
        selector = load("atom.models.deepseek_v41.bounded_replay").DecoderGraphSelector
    pick = selector([(64, w) for w in (512, 64, 192)])
    assert pick(64, sync) == ((64, expected) if expected else None)


@pytest.mark.parametrize("veto,expected", [(False, 192), (True, 0)])
def test_recorded_tail_uses_request_key_and_live_width(veto, expected):
    from test_forward_mode import _batch, _decide

    with atom_without_aiter() as load:
        selector = load("atom.models.deepseek_v41.bounded_replay").DecoderGraphSelector
    batch = _batch(seqs=60, tokens=1024, prefill_tokens=960)
    batch.decoder_output_requests = lambda: 55
    mode = _decide(
        batch,
        capture_sizes=[32, 64],
        prefill_buckets=(1024,),
        select_request_graph=selector([(32, 128), (64, 64), (64, 192), (64, 512)]),
        backend_rows=100,
        step_needs_eager=veto,
    )
    assert mode.request_graph_key == ((64, expected) if expected else None)
    assert mode.uniform_decoder_tail == bool(expected)
    assert mode.running_bs == 64 and mode.running_tokens == 1024
