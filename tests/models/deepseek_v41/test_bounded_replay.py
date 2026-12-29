# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decoder SWA bounded replay (`models/deepseek_v41/bounded_replay.py`).

The window index lists and decoder tails the Triton kernels build, and the
runtime pieces that reach AITER, are in
tests/gpu/models/deepseek_v41/test_bounded_replay.py.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.deepseek_v41.metadata import RequestSpan
from atom.models.deepseek_v41.bounded_replay import (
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


# ── DP attention: every rank derives the decoder's table from the sync ────


PARALLEL = SimpleNamespace(data_parallel_size=2, data_parallel_rank=0)


def _dp_forward(
    sizes, prefill, *, final=1, tbo=False, is_prefill=True, capture=False, uniform=False
):
    """Rank 0's forward context in a DP step whose sync reported ``prefill``
    per rank and ``final`` as its largest finishing-request count."""
    sync = SimpleNamespace(
        prefill_across_dp=tuple(prefill),
        backend_rows_per_dp_rank=None,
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


def test_mixed_tail_stages_agree_with_pure_prefill_and_decode_peers():
    forward = _dp_forward([130, 512, 7, 1], (True, True, False, True))
    sync = forward.context.forward_mode.sync
    sync.backend_rows_per_dp_rank = np.array([129, 0, 0, 0], dtype=np.int32)
    sync.final_requests_per_dp_rank = np.array([2, 2, 7, 0], dtype=np.int32)
    stages = decoder_stages(forward, PARALLEL, 1024, 8, replaying=True)
    assert _tables(stages) == ((129, 1024, 7, 1024), (2, 8, 7, 8))


@pytest.mark.parametrize("rank", range(4))
def test_mixed_decoder_graph_matches_both_recorded_stages_on_every_rank(rank):
    # A local mixed extend, an ordinary decode, a pure prefill, and an idle
    # rank following its peers' prefill phase. All replay one recording.
    phases = (True, False, True, True)
    parallel = SimpleNamespace(data_parallel_size=4, data_parallel_rank=rank)
    forward = _dp_forward([512] * 4, phases, is_prefill=phases[rank], uniform=True)
    recorded = _dp_forward([256] * 4, [True] * 4, capture=True)
    sync = forward.context.forward_mode.sync
    sync.backend_rows_per_dp_rank = np.array([1, 0, 0, 0], dtype=np.int32)
    sync.final_requests_per_dp_rank = np.array([1, 2, 1, 0], dtype=np.int32)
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
