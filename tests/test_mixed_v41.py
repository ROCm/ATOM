# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Native CSA2 mixed extends, including publication of two independent query layouts."""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_engine.sequence import BlockTable
from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
from atom.utils.h2d import PublicationOwner
from tests.attentions.deepseek_v41.helpers import (
    PagedRequest,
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
        b.score_workspace = b._prefill_window_staging = b.cache = b.engram = None
        b.config = SimpleNamespace(
            engram_layer_ids=(),
            engram_max_ngram_size=2,
            engram_n_heads=1,
            engram_head_dim=2,
        )
        b.model_runner = SimpleNamespace(
            forward_vars=metadata_buffers(4, 16, 4, "cpu", b.geometry),
            config=SimpleNamespace(enable_tbo=False),
            pool_plan=SimpleNamespace(entries={backend.STATE_SLOT_CLASS: 4}),
        )
        var = b.model_runner.forward_vars
        var["positions"].publication_group = "v41_step"
        var.update(
            b._step_buffer_copies("mixed_", ("cu_seqlens_q", "batch_id_per_q_token"))
        )
        yield b


def test_sglang_pure_prefill_and_capture_publish_decoder(builder):
    pytest.importorskip("sglang")
    from atom.model_ops.attentions.deepseek_v41.backend import DECODER_ROWS
    from atom.plugin.sglang.deepseek_v41_bridge import _make_builder_cls

    cls = _make_builder_cls()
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
    metadata, _ = plugin.build_for_token_graph_capture(8)
    plan = metadata.step.decoder
    assert plan.last_rows.tolist() == [3, 7]
    assert plan.tail.slots.tolist() == [3, 0]
    batch.decoder_replays, batch.is_final_chunk = True, (False, False)
    metadata, _ = plugin.prepare_prefill(batch, 2, 8)
    assert metadata.step.decoder.filled == 0


@pytest.mark.parametrize(
    "bounded,finishing", [(False, True), (True, True), (True, False)]
)
def test_mixed_extend_preserves_two_layouts_and_commits_each_request(
    builder, bounded, finishing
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
        state_maintenance_ops=SimpleNamespace(
            relocations=(),
            checkpoint_stores=(),
            checkpoint_restores=(),
            block_copies=(),
        ),
    )
    cache.cursor[:, 0] = torch.tensor([5, 111, 32, 5])
    # The runner has already published the one local decode input row.
    stage_query_layout(builder, [1], 1, 1)
    owner.begin()
    metadata, positions = builder.build(batch, 4, 12, 6, is_prefill=True)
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
        assert tail.running_tokens == 16 and plan.last.numel() == 4
        assert plan.filled == plan.filled_gpu.item() == len(real_rows)
        assert plan.tail_rows[: plan.filled].tolist() == real_rows
        assert plan.last_rows.tolist() == ([8, 9] if finishing else [9])
        assert plan.finishing_gpu.item() == len(plan.last_rows)
        assert tail.positions[: plan.filled].tolist() == positions[real_rows].tolist()
        assert [s.slot for s in tail.requests] == ([0, 3] if finishing else [3])
        starts = [7, 0] if finishing else [0]
        assert tail.request_floors.tolist() == starts
        assert tail.swa_replay_start.tolist() == starts + [0] * (4 - len(starts))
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
    metadata, positions = builder.build(batch, 4, 12, 3, is_prefill=True)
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
        assert live.tail.swa_replay_start.tolist() == [35, 0, 0, 0]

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
        builder.prepare_decoder_peer(peer, 4)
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
