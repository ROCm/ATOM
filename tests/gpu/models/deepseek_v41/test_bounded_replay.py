# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decoder SWA bounded replay (`models/deepseek_v41/bounded_replay.py`) on the
device: the window index lists and the decoder's tail built by the Triton
kernels, and the runtime model, RLHF export and metadata builder that reach
AITER. The host-side layout and DP tables are in
tests/models/deepseek_v41/test_bounded_replay.py."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan
from atom.models.deepseek_v41.bounded_replay import carry_selections


def _cache(slots=4, pages=64, window=8, device="cuda"):
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import (
        V41PoolGeometry,
    )

    # a window of 8 rows unless asked, PAGEs of 32
    geo = V41PoolGeometry(
        2, ((0, 1),), 32, window, 512, 32, layer_ratios=(0, 1), index_topk=4
    )
    return PagedAttentionCache(geo, pages, slots, device)


def _segments(cache, step):
    """Each row's `(prefix, extend)` index lists for a window layer."""
    from atom.model_ops.attentions.deepseek_v41.indices import fill_step_indptrs
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec

    step.group_indices.clear()
    step.indptrs = fill_step_indptrs(step, cache.geometry, cache.indptr_buffers)
    prefix, pptr, extend, eptr = cache.attention_indices(
        LayerAttentionSpec(1, 0, AttentionMode.WINDOW), step
    )
    return [
        (prefix[a:b].tolist(), extend[c:d].tolist())
        for (a, b), (c, d) in zip(pairwise(pptr.tolist()), pairwise(eptr.tolist()))
    ]


def test_a_replay_start_keeps_the_suffix_of_each_rows_window():
    """`_indices` writes what `_indptr_scan` reserved: with a replay start each
    row's window segment is the tail of the same row's segment without one."""
    from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step

    cache = _cache()
    requests = (
        PagedRequest(1, 40, 0, 6, 0, (0, 1)),
        PagedRequest(2, 20, 6, 5, 1, (2,)),
    )
    step = begin_step(cache, requests)
    full = _segments(cache, step)
    step.swa_replay_start = torch.tensor([37, 0], dtype=torch.int32, device="cuda")
    floored = _segments(cache, step)
    for p, ((whole, _), (kept, _)) in enumerate(zip(full, floored)):
        position = step.positions[p].item()
        floor, history_end = ((37, 40), (0, 20))[0 if p < 6 else 1]
        first = max(position - 7, 0, floor)
        assert len(kept) == max(history_end - first, 0)
        assert kept == whole[len(whole) - len(kept) :]


def test_rows_past_where_the_ring_holds_read_it_there():
    """A forward recomputing rows below the point its ring already holds
    (`swa_cached_until`): its rows from that point read the ring below it, as
    a forward resuming there would; the rows below read each other only."""
    from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step

    cache = _cache()
    # one request recomputing 32..40 below its resume point 40, one ordinary
    requests = (
        PagedRequest(1, 32, 0, 16, 0, (0, 1)),
        PagedRequest(2, 20, 16, 5, 1, (2,)),
    )
    step = begin_step(
        cache,
        requests,
        floors=np.asarray([32, 0], np.int32),
        cached_until=np.asarray([40, 0], np.int32),
    )
    resumed = _segments(cache, step)
    # the same rows from 40 on, as a forward resuming there would build them
    alone = begin_step(cache, (PagedRequest(1, 40, 0, 8, 0, (0, 1)),))
    expected = _segments(cache, alone)
    for j in range(16):
        prefix, extend = resumed[j]
        position = 32 + j
        if position < 40:
            # nothing below the forward's start, the rest its own rows
            assert prefix == [] and extend == list(range(j + 1))
        else:
            want_prefix, want_extend = expected[position - 40]
            assert prefix == want_prefix
            assert extend == [r + 8 for r in want_extend]
    # the ordinary request reads as it would alone
    other = _segments(cache, begin_step(cache, (PagedRequest(2, 20, 0, 5, 1, (2,)),)))
    assert resumed[16:] == [(p, [r + 16 for r in e]) for p, e in other]


def _query_rows(step, rows):
    from dataclasses import replace

    from atom.models.deepseek_v41.bounded_replay import QueryRows

    ids = torch.full_like(step.batch_ids, -1)
    ids[rows] = step.batch_ids[rows]
    rows = torch.tensor(rows, device="cuda")
    return QueryRows(
        rows,
        step.positions[rows],
        replace(step, batch_ids=ids),
        torch.cat((rows, torch.tensor([step.running_tokens], device="cuda"))),
    )


def test_queries_read_the_index_lists_every_row_would():
    """Some rows of a step as its queries: their index lists are the ones the
    step builds for those rows, adjacent once the other rows are padding."""
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec
    from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step

    cache = _cache()
    requests = (
        PagedRequest(1, 40, 0, 12, 0, (0, 1)),
        PagedRequest(2, 20, 12, 5, 1, (2,)),
    )
    step = begin_step(cache, requests)
    full = _segments(cache, step)
    queries = _query_rows(step, [9, 10, 11, 16])
    from atom.model_ops.attentions.deepseek_v41.indices import fill_step_indptrs

    queries.index.indptrs = fill_step_indptrs(
        queries.index, cache.geometry, cache.indptr_buffers
    )
    prefix, pptr, extend, eptr = queries.indices(
        cache, LayerAttentionSpec(1, 0, AttentionMode.WINDOW)
    )
    got = [
        (prefix[a:b].tolist(), extend[c:d].tolist())
        for (a, b), (c, d) in zip(pairwise(pptr.tolist()), pairwise(eptr.tolist()))
    ]
    assert got == [full[r] for r in (9, 10, 11, 16)]


def _forward_step(cache, lengths, positions, finals, publish=None):
    """A forward's step with the decoder plan its builder publishes:
    ``publish``'s (`decoder_publisher`), or a builder's of its own."""
    from tests.attentions.deepseek_v41.helpers import (
        PagedRequest,
        begin_step,
        publish_decoder,
    )

    requests, offset = [], 0
    for i, (n, p) in enumerate(zip(lengths, positions)):
        pages = tuple(range(8 * i, 8 * i + -(-(p + n) // 32)))
        requests.append(PagedRequest(100 + i, p, offset, n, i, pages))
        offset += n
    step = begin_step(cache, requests, finals=finals)
    tables = [r.block_ids for r in requests]
    if publish is None:
        return publish_decoder(cache, step, tables)
    return publish(step, tables)


def test_a_replay_plan_runs_each_finishing_request_on_its_last_rows():
    cache = _cache(pages=128, window=128)
    # a finishing prompt of 300 rows, an early chunk, one shorter than a window
    step = _forward_step(cache, [300, 200, 5], [0, 0, 64], [True, False, True])
    plan = step.decoder
    tail = plan.tail
    assert [(s.request_id, s.position, s.length) for s in tail.requests] == [
        (100, 172, 128),
        (102, 64, 5),
    ]
    # laid out for the step's three requests, a window each
    assert tail.running_tokens == 3 * 128 and plan.filled == 133
    real = list(range(172, 300)) + list(range(500, 505))
    assert plan.tail_rows.tolist() == real + [504] * (384 - 133)
    assert tail.cu_seqlens_q.tolist() == [0, 128, 133, 133]
    torch.testing.assert_close(tail.visible[1][:133], (tail.positions[:133] + 1).int())
    # every decoder layer's window starts at the tail
    assert tail.swa_replay_start[:2].tolist() == [172, 64]
    assert tail.slots.tolist() == [0, 2, 0]
    # layer 39's queries: each tail's last row, the padding request's empty
    queries = plan.queries()
    assert queries.rows.tolist() == [127, 132, 383]
    assert queries.positions[:2].tolist() == [299, 68]
    assert queries.ptr_rows.tolist() == [127, 132, 384, 384]
    assert plan.last_rows.tolist() == [299, 504]
    assert queries.index.batch_ids.tolist().count(-1) == 384 - 2
    assert not tail.plans


def test_a_forward_finishing_no_prompt_publishes_a_tail_of_padding():
    """The rows a DP rank runs the decoder on while a peer does."""
    cache = _cache(pages=128, window=128)
    step = _forward_step(cache, [300], [0], [False])
    plan = step.decoder
    assert not plan.tail.requests and plan.filled == 0
    assert plan.tail.running_tokens == 128 and plan.last_rows.numel() == 0


def test_every_step_of_a_request_bucket_publishes_at_one_set_of_addresses():
    """What lets the decoder record once per `running_bs` and replay: the
    tail's step and plan read the same tensors whatever the requests are."""
    from tests.attentions.deepseek_v41.helpers import decoder_publisher

    cache = _cache(pages=128, window=128)
    publish = decoder_publisher(cache, 4, 4 * 128, 16, "cuda")

    def addresses(lengths, finals):
        plan = _forward_step(
            cache, lengths, [0] * len(lengths), finals, publish
        ).decoder
        tail = plan.tail
        return [
            (t.data_ptr(), tuple(t.shape))
            for t in (
                tail.positions,
                tail.cu_seqlens_q,
                tail.batch_ids,
                tail.block_tables,
                tail.slots,
                tail.swa_replay_start,
                plan.tail_rows,
                plan.query_ids,
                plan.last,
                plan.query_ptrs,
            )
        ]

    assert addresses([300, 5], [True, True]) == addresses([64], [False])


def test_carried_selections_come_from_layers_that_do_not_run_on_the_rows():
    from atom.models.deepseek_v41.config import AttentionMode

    cache = _cache(pages=128, window=128)
    step = _forward_step(cache, [300], [0], [True])
    width = step.running_tokens
    rows = torch.arange(width, device="cuda", dtype=torch.int32)
    step.selected = {
        14: rows.view(1, width, 1).expand(1, width, 3).contiguous(),
        20: rows.view(1, width, 1).clone(),
    }
    step.candidates = {14: rows.view(width, 1) + 1000}
    plan = step.decoder
    spec = SimpleNamespace
    specs = [
        spec(layer_id=20, topk_owner=20, candidate_source=14, mode=AttentionMode.FULL),
        spec(layer_id=21, topk_owner=20, candidate_source=14, mode=AttentionMode.REUSE),
        spec(layer_id=22, topk_owner=14, candidate_source=14, mode=AttentionMode.REUSE),
    ]
    carry_selections(step, plan, specs)
    kept = plan.tail_rows
    # layer 20 selects again on the tail; layer 14 does not run on it
    assert set(plan.tail.selected) == {14} and set(plan.tail.candidates) == {14}
    torch.testing.assert_close(plan.tail.selected[14], step.selected[14][:, kept])
    torch.testing.assert_close(plan.tail.candidates[14], step.candidates[14][kept])


def test_a_replay_refuses_taps_before_the_late_layers():
    """A replay's taps hold the tail's rows, which only the late layers run
    on: a tap on an encoder layer or the decoder's KV source is refused, a
    model that does not replay takes any."""
    from atom.models.deepseek_v41 import runtime

    model = runtime.DeepseekV41RuntimeModel.__new__(runtime.DeepseekV41RuntimeModel)
    torch.nn.Module.__init__(model)
    model.replay, model.late = True, SimpleNamespace(first=21)
    model.check_aux_taps((37, 38, 39))
    for taps in ((19, 38), (20, 38)):
        with pytest.raises(ValueError, match="late layers >= 21"):
            model.check_aux_taps(taps)
    model.replay = False
    model.check_aux_taps((19, 38))


def test_hidden_state_export_refuses_a_replaying_model():
    """TorchSpec export reads every prefill row; replay is fixed at launch, so
    the export refuses a model that replays rather than turning it off under
    a prompt whose earlier chunks already skipped the decoder."""
    from atom.rollout.model_runner_ext import RLHFModelRunner

    runner = SimpleNamespace(label="r", _find_model_attr=lambda name: lambda: True)
    with pytest.raises(ValueError, match="--no-decoder-swa-bounded-replay"):
        RLHFModelRunner.configure_hidden_states(runner, [1], {})


@pytest.mark.parametrize("image", [None, 7])
def test_a_replayed_history_marks_image_positions_dead(image):
    """The Engram history a replayed forward starts at reads the tokens
    before it as a full prefill does: an image position (it carries the
    image id) is DEAD."""
    from atom.model_engine.sequence import Replay
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from tests.model_ops.engram.test_hash_bounds import build, tiny_config

    builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    builder._prefill_window_fusion = False
    mapping = build(tiny_config())
    builder.engram = SimpleNamespace(mapping=mapping)
    builder.geometry = SimpleNamespace(history_size=mapping.config.max_ngram_size - 1)
    builder.config = SimpleNamespace(image_token_id=image)
    resumes, floors, cached, histories = builder._replay_layout(
        {1: Replay(384, True, (5, 7), 256)},
        [RequestSpan(1, 0, 0, 10, 0), RequestSpan(2, 256, 10, 200, 1)],
    )
    assert (resumes.tolist(), floors.tolist(), cached.tolist()) == (
        [0, 384],
        [0, 256],
        [0, 0],
    )
    assert histories[0].tolist() == [-1, -1]
    assert sorted(histories[1].tolist()) == ([5, 7] if image is None else [-1, 5])


def test_mixed_decoder_window_indices_match_split_requests():
    from tests.attentions.deepseek_v41.helpers import (
        PagedRequest,
        begin_step,
        decoder_publisher,
    )

    cache = _cache(pages=32, window=8)
    publish = decoder_publisher(cache, 4, 32, 4, "cuda")
    mixed = _forward_step(
        cache,
        [12, 6, 1],
        [32, 0, 21],
        [True, False, False],
        lambda step, tables: publish(step, tables, num_prefills=2),
    ).decoder
    segments = _segments(cache, mixed.tail)[: mixed.filled]
    # The first request reads its isolated bounded tail, including the
    # truncated window at every position before the last.
    prompt = _forward_step(cache, [12], [32], [True]).decoder
    assert segments[:8] == _segments(cache, prompt.tail)[:8]
    # The decode reads seven committed ring rows from its original slot and
    # the current KV row from the extend plane, after the eight prefill rows.
    decode = begin_step(
        cache, (PagedRequest(102, 21, 0, 1, 2, (16,)),), is_prefill=True
    )
    [(prefix, current)] = _segments(cache, decode)
    assert len(prefix) == 7 and current == [0]
    assert segments[8:] == [(prefix, [8])]


@pytest.mark.parametrize("dtype", ["bf16", "fp8", "fp4"])
def test_a_recorded_decoder_window_writer_preserves_an_idle_ranks_cache(dtype):
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.blockscale import quantize_fp8
    from atom.utils.region_graph import ReqGraph
    from tests.attentions.deepseek_v41.helpers import decoder_publisher

    geo = V41PoolGeometry(
        2,
        ((0, 1),),
        32,
        8,
        512,
        128,
        kv_dtype=dtype,
        index_fp4=True,
        index_block_rows=8,
    )
    cache = PagedAttentionCache(geo, 16, 2, "cuda")
    publish = decoder_publisher(cache, 2, 16, 2, "cuda")
    active = _forward_step(cache, [8, 8], [0, 0], [True, True], publish).decoder
    values = torch.ones(1, 16, geo.head_dim, device="cuda", dtype=torch.bfloat16)
    payload = quantize_fp8(values[0]) if cache.window_fp8 else values
    graph = ReqGraph()

    def write():
        cache.write_window(1, payload, active.tail)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        write()
        graph.record(write, key=2)
    torch.cuda.current_stream().wait_stream(stream)
    for buf in cache.allocations:
        buf.fill_(90)
    graph.replay(key=2)
    assert (cache.window_view(1).view(torch.uint8) != 90).any().item()

    empty = _forward_step(cache, [3], [8], [False], publish).decoder
    assert empty.filled == 0 and not empty.tail.requests
    for buf in cache.allocations:
        buf.fill_(165)
    graph.replay(key=2)
    for buf in cache.allocations:
        assert (buf == 165).all().item()


def test_recorded_decoder_queries_read_live_mixed_and_decode_peer_windows():
    """Replay a finishing prefill recording on mixed and decode-only tails.
    Exercise the real row gather, request graph, SWA indices and output rows."""
    from atom.model_ops.attentions.deepseek_v41.indices import fill_step_indptrs
    from atom.models.deepseek_v41.config import AttentionMode, LayerAttentionSpec
    from atom.models.deepseek_v41.decoder_graph import DecoderGraph
    from tests.attentions.deepseek_v41.helpers import decoder_publisher

    cache = _cache(window=8)
    publish = decoder_publisher(cache, 4, 32, 4, "cuda")
    graph = DecoderGraph(SimpleNamespace(decoder_specs=(), parallel_config=None))
    window = LayerAttentionSpec(1, 0, AttentionMode.WINDOW)
    hidden = torch.arange(32, device="cuda", dtype=torch.float32).view(1, 32, 1)
    forward = SimpleNamespace(
        context=SimpleNamespace(forward_mode=SimpleNamespace(req_graphs=False)),
        dp_metadata=None,
        attn_metadata=SimpleNamespace(step=None),
        tr_graph=None,
    )

    def queries(forward, plan, stages, rows, fused):
        q = plan.queries()
        q.index.indptrs = fill_step_indptrs(
            q.index, cache.geometry, cache.indptr_buffers
        )
        _, prefix, _, extend = q.indices(cache, window)
        values = rows[0][:, 0].index_select(0, q.rows)
        return torch.stack(
            (values.int(), q.positions.int(), prefix.diff(), extend.diff())
        )

    graph._decode = queries

    def prepare(lengths, positions, finals, num_prefills):
        step = _forward_step(
            cache,
            lengths,
            positions,
            finals,
            lambda s, tables: publish(
                s, tables, num_prefills=num_prefills, uniform_decoder_tail=True
            ),
        )
        forward.attn_metadata.step = step
        return step.decoder

    capture = prepare([8] * 4, [0] * 4, [True] * 4, 4)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.run(forward, capture, hidden, ())
        forward.tr_graph = "record_req"
        graph.run(forward, capture, hidden, ())
    torch.cuda.current_stream().wait_stream(stream)
    assert graph.graph.keys() == [4]
    forward.tr_graph = None
    for lengths, pos, finals, prefills, expected in (
        # Continuing chunk, finishing prefill, decode anchor at position 47.
        (
            [3, 9, 1],
            [0, 20, 47],
            [False, True, False],
            2,
            [[11, 12], [28, 47], [0, 7], [8, 1]],
        ),
        # Two ordinary decodes. Both read their committed window.
        ([1, 1], [2, 15], [False, False], 0, [[0, 1], [2, 15], [2, 7], [1, 1]]),
    ):
        plan = prepare(lengths, pos, finals, prefills)
        forward.context.forward_mode.req_graphs = False
        eager = graph.run(forward, plan, hidden, ()).clone()
        forward.context.forward_mode.req_graphs = True
        replay = graph.run(forward, plan, hidden, ())
        torch.testing.assert_close(replay, eager, rtol=0, atol=0)
        assert replay[:, :2].tolist() == expected
        assert plan.last_rows.tolist() == expected[0]

    # A rank with no finishing requests replays that same graph. All four
    # padded queries have empty attention lists and no output or KV row.
    plan = prepare([3], [30], [False], 1)
    assert not plan.tail.requests and plan.filled == plan.last_rows.numel() == 0
    assert plan.filled_gpu.item() == plan.finishing_gpu.item() == 0
    assert plan.tail.cu_seqlens_q.tolist() == [0] * 5
    replay = graph.run(forward, plan, hidden, ())
    assert replay[2:].tolist() == [[0] * 4, [0] * 4]
