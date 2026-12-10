# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decoder SWA bounded replay (`models/deepseek_v41/bounded_replay.py`)."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import require_gpu_stack

from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan
from atom.models.deepseek_v41.bounded_replay import (
    carry_selections,
    decoder_replay_unsupported,
    decoder_runs,
    decoder_stages,
    late_layer_start,
    lay_out_tail,
    replayable,
    rows_of,
    run_decoder_stages,
    tail_width,
)
from atom.utils.forward_context import DPMetadata, DPStage, ForwardContext

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton on GPU")


def _config(**overrides):
    config = {
        "num_hidden_layers": 40,
        "kv_source_layer_ids": [2, 8, 14, 20],
        "engram_layer_ids": [1, 14],
    }
    config.update(overrides)
    return SimpleNamespace(**config)


def test_v41_flash_layout_replays_from_layer_21():
    config = _config()
    assert decoder_replay_unsupported(config) is None
    assert late_layer_start(config) == 21


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"kv_source_layer_ids": []}, "no kv_source_layer_ids"),
        ({"kv_source_layer_ids": [2, 39]}, "no layer follows"),
        ({"engram_layer_ids": [1, 30]}, "Engram"),
    ],
)
def test_refusals_name_their_reason(overrides, reason):
    assert reason in decoder_replay_unsupported(_config(**overrides))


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


@cuda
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


@cuda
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


@cuda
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


@cuda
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


@cuda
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


@cuda
def test_a_forward_finishing_no_prompt_publishes_a_tail_of_padding():
    """The rows a DP rank runs the decoder on while a peer does."""
    cache = _cache(pages=128, window=128)
    step = _forward_step(cache, [300], [0], [False])
    plan = step.decoder
    assert not plan.tail.requests and plan.filled == 0
    assert plan.tail.running_tokens == 128 and plan.last_rows.numel() == 0


@cuda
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


@cuda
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


@cuda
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
            lambda s, tables: publish(s, tables, num_prefills=num_prefills),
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


@cuda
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


# ── the tail's layout on the host ─────────────────────────────────────────


def _picks(*spans):
    """``(offset, length, rows)`` spans as `tail_spans` hands them over."""
    return [
        (SimpleNamespace(offset=offset, length=length), rows, i)
        for i, (offset, length, rows) in enumerate(spans)
    ]


def test_a_tail_is_laid_out_for_its_request_bucket():
    layout = lay_out_tail(_picks((0, 300, 4), (300, 3, 3)), 4, 16)
    assert layout.rows.tolist() == [296, 297, 298, 299, 300, 301, 302] + [302] * 9
    assert layout.query_ids.tolist() == [-1, -1, -1, 0, -1, -1, 1] + [-1] * 9
    assert layout.last.tolist() == [3, 6, 15, 15]
    # a padding request's list starts past the end: empty, and the last real
    # query's list ends where the step's does
    assert layout.query_ptrs.tolist() == [3, 6, 16, 16, 16]
    assert layout.last_rows.tolist() == [299, 302] and layout.filled == 7


def test_a_tail_finishing_nothing_is_all_padding():
    layout = lay_out_tail([], 2, 8)
    assert layout.rows.tolist() == [0] * 8
    assert layout.query_ids.tolist() == [-1] * 8
    assert layout.last.tolist() == [7, 7]
    assert layout.query_ptrs.tolist() == [8, 8, 8]
    assert layout.last_rows.size == 0 and layout.filled == 0


def test_a_tail_width_is_the_buckets_windows_within_the_buffers():
    assert tail_width(3, 128, 16384) == 384
    assert tail_width(256, 128, 16384) == 16384


def test_a_capped_tail_still_holds_every_finishing_request():
    """At the buffers' capacity the padding requests own no row: the real
    rows fill the tail and every padding query reads past its end."""
    layout = lay_out_tail(_picks((0, 6, 3), (6, 3, 3)), 8, 6)
    assert layout.rows.tolist() == [3, 4, 5, 6, 7, 8]
    assert layout.last.tolist() == [2, 5] + [5] * 6
    assert layout.query_ptrs.tolist() == [2, 5] + [6] * 7


# ── which prefills replay ─────────────────────────────────────────────────


def _forward(lengths, **overrides):
    step = SimpleNamespace(
        requests=tuple(
            RequestSpan(i, 0, sum(lengths[:i]), n, i) for i, n in enumerate(lengths)
        ),
        decode=False,
        running_tokens=sum(lengths),
        scheduled_tokens=sum(lengths),
        decoder=object(),
    )
    metadata = SimpleNamespace(step=step, image_mask=None)
    context = SimpleNamespace(
        is_prefill=True,
        is_dummy_run=False,
        is_draft=False,
        forward_mode=None,
        running_tokens_are_unified=False,
    )
    forward = SimpleNamespace(
        context=context, attn_metadata=metadata, ubatch_slices=None
    )
    for key, value in overrides.items():
        target, name = key.split(".")
        setattr(
            {"ctx": context, "md": metadata, "fwd": forward, "step": step}[target],
            name,
            value,
        )
    return forward


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({}, True),
        ({"ctx.is_prefill": False}, False),
        ({"ctx.is_draft": True}, False),
        ({"fwd.ubatch_slices": [object()]}, False),
        # an idle DP rank's dummy prefill replays, its tail all padding
        ({"ctx.is_dummy_run": True}, True),
        # a warmup's prefill: no decoder published, every row computed
        ({"step.decoder": None}, False),
        ({"step.decode": True}, False),
        # image rows replay: the router reads its rows' slice of the mask
        ({"md.image_mask": torch.ones(1, 500, dtype=torch.bool)}, True),
        ({"step.running_tokens": 512}, False),  # rows the forward does not run
    ],
)
def test_which_prefills_replay(overrides, expected):
    forward = _forward([500], **overrides)
    assert replayable(forward, 500) == expected


def test_a_prefill_padded_to_its_token_graph_bucket_replays():
    """The padding rows belong to no request, so no tail picks them."""
    forward = _forward([500], **{"step.running_tokens": 512})
    assert replayable(forward, 512)


def test_a_row_step_sees_its_rows_image_mask():
    """The decoder layers' MoE router reads the forward's image mask; while a row
    step runs it must be that step's rows, and the outer one's afterwards."""
    outer = SimpleNamespace(indptrs={1: 0}, tiles={1: 0})
    # left over from an earlier pass over the same step
    inner = SimpleNamespace(indptrs={1: 0}, tiles={})
    rows = torch.tensor([167 + i for i in range(133)] + list(range(300, 320)))
    mask = (torch.arange(320) % 3 == 0)[None]
    metadata = SimpleNamespace(
        step=outer,
        queries=None,
        image_mask=mask,
    )
    seen = {}
    with rows_of(metadata, inner, rows=rows):
        seen["mask"] = metadata.image_mask.clone()
        seen["step"] = metadata.step
    torch.testing.assert_close(seen["mask"], mask[:, rows])
    # dropped on entry: its first reader fills them, in every capture pass
    assert seen["step"] is inner and inner.indptrs == {}
    assert metadata.image_mask is mask and metadata.step is outer
    # the inner step's indptrs overwrote the outer one's buffers
    assert outer.indptrs == {} and outer.tiles == {}


def test_a_replay_refuses_taps_before_the_late_layers():
    """A replay's taps hold the tail's rows, which only the late layers run
    on: a tap on an encoder layer or the decoder's KV source is refused, a
    model that does not replay takes any."""
    require_gpu_stack("aiter")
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
    require_gpu_stack("aiter")
    from atom.rollout.model_runner_ext import RLHFModelRunner

    runner = SimpleNamespace(label="r", _find_model_attr=lambda name: lambda: True)
    with pytest.raises(ValueError, match="--no-decoder-swa-bounded-replay"):
        RLHFModelRunner.configure_hidden_states(runner, [1], {})


@pytest.mark.parametrize("image", [None, 7])
def test_a_replayed_history_marks_image_positions_dead(image):
    """The Engram history a replayed forward starts at reads the tokens
    before it as a full prefill does: an image position (it carries the
    image id) is DEAD."""
    require_gpu_stack("aiter")
    from atom.model_engine.sequence import Replay
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from tests.model_ops.engram.test_hash_bounds import build, tiny_config

    builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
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


# ── DP attention: every rank derives the decoder's table from the sync ────


PARALLEL = SimpleNamespace(data_parallel_size=2, data_parallel_rank=0)


def _dp_forward(
    sizes, prefill, *, final=1, tbo=False, is_prefill=True, capture=False, uniform=False
):
    """Rank 0's forward context in a DP step whose sync reported ``prefill``
    per rank and ``final`` as its largest finishing-request count."""
    sync = SimpleNamespace(
        prefill_across_dp=tuple(prefill),
        any_rank_has_prefill=any(prefill),
        tbo_collective_active=tbo,
        max_final_requests_across_dp=final,
    )
    context = SimpleNamespace(
        is_prefill=is_prefill,
        scheduled_tokens=sizes[0],
        running_tokens_across_dp=tuple(sizes),
        running_tokens_are_unified=False,
        forward_mode=(
            None
            if capture
            else SimpleNamespace(sync=sync, uniform_decoder_tail=uniform)
        ),
    )
    return ForwardContext(
        context=context,
        dp_metadata=DPMetadata(np.array(sizes, dtype=np.int32)),
    )


def _tables(stages):
    return tuple(None if s is None else s.tokens_across_dp for s in stages)


def test_a_replaying_rank_beside_a_decoding_peer_runs_the_tail():
    """Every prefilling rank runs the bucket's width and requests; the
    decoding peer its own rows, through every layer."""
    forward = _dp_forward([512, 40], (True, False))
    stages = decoder_stages(forward, PARALLEL, 384, 3, replaying=True)
    assert _tables(stages) == ((384, 40), (3, 40))
    assert stages[0].local_tokens == 384


def test_a_decoding_rank_runs_under_its_replaying_peers_table():
    forward = _dp_forward([40, 512], (False, True), is_prefill=False)
    stages = decoder_stages(forward, PARALLEL, 384, 3, replaying=False)
    assert _tables(stages) == ((40, 384), (40, 3))


@pytest.mark.parametrize(
    "kw",
    [
        # a warmup: every rank prefills, none replays
        {"prefill": (True, True), "replaying": False},
        {"prefill": (True, True), "tbo": True, "replaying": True},
        {"prefill": (False, False), "is_prefill": False, "replaying": False},
    ],
)
def test_steps_that_run_every_row_carry_no_table(kw):
    replaying = kw.pop("replaying")
    forward = _dp_forward([512, 512], kw.pop("prefill"), **kw)
    assert decoder_stages(forward, PARALLEL, 384, 3, replaying) == (None, None)


def test_a_capture_runs_every_rank_on_the_tail():
    """A recording declares its shape: every rank records the same bucket."""
    forward = _dp_forward([384, 384], (True, True), capture=True)
    stages = decoder_stages(forward, PARALLEL, 384, 3, replaying=True)
    assert _tables(stages) == ((384, 384), (3, 3))


@pytest.mark.parametrize("rank", range(4))
def test_mixed_decoder_graph_matches_both_recorded_stages_on_every_rank(rank):
    # A local mixed extend, an ordinary decode, a pure prefill, and an idle
    # rank following its peers' prefill phase. All replay one recording.
    phases = (True, False, True, True)
    parallel = SimpleNamespace(data_parallel_size=4, data_parallel_rank=rank)
    forward = _dp_forward([512] * 4, phases, is_prefill=phases[rank], uniform=True)
    recorded = _dp_forward([256] * 4, [True] * 4, capture=True)
    actual = decoder_stages(forward, parallel, 256, 2, replaying=True)
    capture = decoder_stages(recorded, parallel, 256, 2, replaying=True)
    assert _tables(actual) == _tables(capture) == ((256,) * 4, (2,) * 4)
    assert (actual[0].local_tokens, actual[1].local_tokens) == (256, 2)
    local = _forward(
        [1],
        **{
            "ctx.is_prefill": phases[rank],
            "ctx.forward_mode": forward.context.forward_mode,
            "step.decode": not phases[rank],
            "step.running_tokens": 512,
        },
    )
    assert replayable(local, 512)


def test_a_decode_capture_runs_every_row():
    """A FULL decode recording has no forward mode either, and every rank
    records the same decode: no rank runs a tail."""
    forward = _dp_forward([1536, 1536], (False, False), capture=True, is_prefill=False)
    assert decoder_stages(forward, PARALLEL, 16384, 256, False) == (None, None)


def test_one_rank_has_no_table():
    forward = SimpleNamespace(dp_metadata=None, context=SimpleNamespace())
    assert decoder_stages(forward, PARALLEL, 384, 3, True) == (None, None)


@pytest.mark.parametrize(
    "prefill, final, expected",
    [
        ((True, True), 2, True),  # a peer finishes a prompt
        ((True, True), 0, False),  # nobody does: every rank skips it
        ((True, False), 0, True),  # a peer decodes every row
    ],
)
def test_a_rank_finishing_nothing_runs_the_decoder_while_a_peer_does(
    prefill, final, expected
):
    forward = _dp_forward([512, 512], prefill, final=final)
    assert decoder_runs(forward) == expected


@pytest.mark.parametrize("final, expected", [(1, True), (0, False)])
def test_one_rank_runs_the_decoder_for_its_own_tail_only(final, expected):
    """A group of one is its own row of the sync."""
    sync = SimpleNamespace(
        prefill_across_dp=(True,), max_final_requests_across_dp=final
    )
    forward = SimpleNamespace(
        context=SimpleNamespace(forward_mode=SimpleNamespace(sync=sync))
    )
    assert decoder_runs(forward) is expected


def test_a_capture_runs_the_decoder():
    forward = _dp_forward([384, 384], (True, True), final=0, capture=True)
    assert decoder_runs(forward)


def test_a_stage_sizes_the_moe_gather_and_restores_it():
    """`use_dp_stage` switches to the stage's metadata, and back; None changes
    nothing."""
    forward = _dp_forward([500, 40], (True, False))
    outer = forward.dp_metadata
    decoder = DPStage.make(PARALLEL, (128, 40))
    with forward.use_dp_stage(decoder):
        assert forward.dp_metadata.get_sizes_across_dp() == [128, 40]
        assert forward.context.scheduled_tokens == 128
        assert forward.context.running_tokens_across_dp == (128, 40)
        with forward.use_dp_stage(DPStage.make(PARALLEL, (1, 40))):
            assert forward.dp_metadata.get_sizes_across_dp() == [1, 40]
        assert forward.dp_metadata.get_sizes_across_dp() == [128, 40]
    assert forward.dp_metadata is outer
    assert forward.context.running_tokens_across_dp == (500, 40)
    with forward.use_dp_stage(None):
        assert forward.dp_metadata is outer


def test_decoder_stages_run_each_layer_under_its_counts():
    """Layers 20..38 under the decoder's table and layer 39 under its own,
    each once -- a skipped layer or a wrong table leaves a peer waiting in a
    mismatched collective."""
    forward = _dp_forward([512, 40], (True, False))
    stages = decoder_stages(forward, PARALLEL, 384, 3, replaying=True)
    log = []

    def layer(i):
        def run(state=None):
            log.append((i, tuple(forward.dp_metadata.get_sizes_across_dp())))
            return state

        return run

    def middle(state):
        for i in range(21, 39):
            state = layer(i)(state)
        return state

    run_decoder_stages(forward, stages, layer(20), middle, layer(39))
    assert [i for i, _ in log] == list(range(20, 40))
    assert all(sizes == (384, 40) for i, sizes in log if i < 39)
    assert log[-1] == (39, (3, 40))
    assert forward.dp_metadata.get_sizes_across_dp() == [512, 40]


def test_query_rows_take_keeps_a_none_scale(monkeypatch):
    """A BF16 Q has no scale: the Q is gathered, its None passes through."""
    from atom.models.deepseek_v41 import bounded_replay

    monkeypatch.setattr(
        bounded_replay,
        "_gather_rows",
        lambda rows, *tensors, dim: tuple(t.index_select(dim, rows) for t in tensors),
    )
    rows = torch.tensor([2, 0])
    q = torch.arange(12.0).view(1, 3, 4)
    taken = bounded_replay.QueryRows.take(SimpleNamespace(rows=rows), q, None)
    assert len(taken) == 2 and taken[1] is None
    assert torch.equal(taken[0], q[:, [2, 0]])
