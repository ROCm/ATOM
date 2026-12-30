# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A verify step staged at its tentative heads before the previous verify's
status, then settled at its final heads (`take_spec_status`), publishes what
staging it at those heads publishes."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

NUM_SLOTS = 5
MAX_TOKENS = 32
NUM_PAGES = 2048
HEADS = (1, 57, 62, 63, 64, 65, 123, 127, 128, 2048, 199999, 200000, 200063)


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            backend=load("atom.model_ops.attentions.deepseek_v41.backend"),
            h2d=load("atom.utils.h2d"),
            helpers=load("tests.attentions.deepseek_v41.helpers"),
        )


def _builder(modules, num_tokens, *, bands=False):
    backend = modules.backend
    cls = backend.DeepseekV41MetadataBuilder
    builder = cls.__new__(cls)
    builder.device = "cpu"
    builder._prefill_window_fusion = False
    geometry = builder.geometry = SimpleNamespace(
        speculative_tokens=num_tokens - 1,
        compress_ratios=((1, False), (2, False)),
        index_fp4=True,
        owners=((0, 1), (1, 2)),
        index_block_rows=16,
        block_size=128,
        rows_per_page=lambda ratio: 128 // ratio,
    )
    buffers = modules.helpers.metadata_buffers(
        NUM_SLOTS, MAX_TOKENS, NUM_PAGES, "cpu", geometry
    )
    builder.model_runner = SimpleNamespace(forward_vars=buffers)
    workspace = builder.score_workspace = backend.ScoreWorkspace(
        geometry,
        MAX_TOKENS,
        NUM_PAGES,
        "cpu",
        pages=1600 // num_tokens if bands else 1600,
    )
    builder.add_step_planner(backend.ScorePlanner(workspace, (1, 2), MAX_TOKENS))
    cache = SimpleNamespace(
        pool=SimpleNamespace(device="cpu"),
        geometry=geometry,
        num_slots=NUM_SLOTS,
        num_pages=NUM_PAGES,
        require_committed=lambda: None,
        _reserve_prefill_window=lambda step: None,
    )
    cache.begin_step = backend.PagedAttentionCache.begin_step.__get__(cache)
    builder.cache = cache
    builder.engram = SimpleNamespace(
        prepare=lambda *args, **kwargs: SimpleNamespace(embeddings={}, histories=None)
    )
    builder._engram_step = lambda *args: object()
    builder._prepare_state = lambda metadata, on_device: None
    owner = modules.h2d.PublicationOwner("cpu")
    members = []
    for name, buffer in buffers.items():
        buffer.cpu.fill_(-53)
        buffer.gpu.fill_(-71)
        if name not in ("cu_seqlens_q", "batch_id_per_q_token", "input_ids"):
            members.append(owner.bind(buffer, name))
    builder.model_runner.h2d_groups = {
        "step_metadata": owner.group("step_metadata", members)
    }
    return builder


def _batch(lengths, starts):
    return SimpleNamespace(
        is_dummy_run=False,
        replaying=False,
        has_prefill=False,
        is_final_chunk=None,
        req_ids=list(range(len(lengths))),
        state_slots_committed=list(range(len(lengths))),
        total_seqs_num=len(lengths),
        total_tokens_num=sum(lengths),
        num_scheduled_tokens=list(lengths),
        context_lens=[start + length for start, length in zip(starts, lengths)],
        block_tables=[
            np.arange((start + length + 127) // 128, dtype=np.int32)
            for start, length in zip(starts, lengths)
        ],
    )


def _publish(modules, builder, lengths, starts, heads, running_bs, *, settle):
    """The step's publication: staged at ``heads``, or at ``starts`` and
    settled at ``heads`` (``settle``)."""
    num_tokens = builder.geometry.speculative_tokens + 1
    running_tokens = running_bs * num_tokens
    group = builder.model_runner.h2d_groups["step_metadata"]
    group.owner.begin()
    modules.helpers.stage_query_layout(builder, lengths, running_bs, running_tokens)
    metadata, _ = builder._prepare(
        _batch(lengths, starts),
        running_bs,
        running_tokens,
        max_q_len=num_tokens,
        tentative=True,
        start_positions=np.asarray(starts if settle else heads),
        final_heads=(lambda: np.asarray(heads)) if settle else None,
    )
    builder.prepare_model_inputs(torch.zeros(running_tokens), metadata)
    builder.take_spec_status(SimpleNamespace(take_deferred_spec_status=lambda: None))
    group.owner.finish()
    step = metadata.step
    buffers = builder.model_runner.forward_vars
    for ratio, plan in step.plans.items():
        assert plan.write_plan_gpu.data_ptr() == (
            buffers[f"v4_write_plan_{ratio}"].gpu.data_ptr()
        )
        assert plan.compress_plan_gpu.data_ptr() == (
            buffers[f"v4_compress_plan_{ratio}"].gpu.data_ptr()
        )
    return (
        step.requests,
        step.request_positions.tolist(),
        step.planned_host,
        metadata.max_seqlen_k,
        [
            (plan.num_write, plan.num_compress, tuple(plan.write_plan_gpu.shape))
            for plan in step.plans.values()
        ],
        {
            name: (buffer.np.tobytes(), buffer.gpu.numpy().tobytes())
            for name, buffer in buffers.items()
        },
    )


class _Pair:
    """Two builders alike, one staging each step at its final heads, the other
    settling it there: after every step that settles as staged their buffers
    are alike again, so a pair takes a sequence of steps."""

    def __init__(self, modules, num_tokens, **options):
        self.modules = modules
        self.builders = [_builder(modules, num_tokens, **options) for _ in range(2)]

    def settles_as_staged(self, lengths, heads, rejected, running_bs=None):
        starts = [head + count for head, count in zip(heads, rejected)]
        staged, settled = (
            _publish(
                self.modules,
                builder,
                lengths,
                starts,
                heads,
                running_bs or len(lengths),
                settle=settle,
            )
            for builder, settle in zip(self.builders, (False, True))
        )
        return staged == settled


@pytest.mark.parametrize("num_tokens", [2, 4, 5, 6, 8])
@pytest.mark.parametrize("bands", [False, True])
def test_one_request_settles_as_staged(modules, num_tokens, bands):
    pair = _Pair(modules, num_tokens, bands=bands)
    for head in HEADS:
        for rejected in range(num_tokens):
            assert pair.settles_as_staged([num_tokens], [head], [rejected]), (
                head,
                rejected,
            )


@pytest.mark.parametrize("num_tokens", [3, 6])
@pytest.mark.parametrize("bands", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("padding", [0, 2])
def test_requests_settle_as_staged(modules, num_tokens, bands, ragged, padding):
    pair = _Pair(modules, num_tokens, bands=bands)
    heads = [62, 127, 200063]
    lengths = [num_tokens - 1 if ragged and i == 1 else num_tokens for i in range(3)]
    for rejected in ([0, 0, 0], [1, 0, 2], [num_tokens - 1] * 3, [2, 1, 0]):
        assert pair.settles_as_staged(
            lengths, heads, rejected, running_bs=len(heads) + padding
        ), rejected


@pytest.mark.parametrize(("rejected", "calls"), [(0, 2), (3, 4)])
def test_score_layout_repacked_only_where_a_request_moves(modules, rejected, calls):
    """Staging packs each ratio once; a settle that moves a request packs
    them again, one that moves none restages nothing."""
    builder = _builder(modules, 6)
    workspace = builder.score_workspace
    with patch.object(workspace, "pack", wraps=workspace.pack) as pack:
        _publish(modules, builder, [6], [1 + rejected], [1], 1, settle=True)
    assert pack.call_count == calls


def test_compress_plans_built_once(modules):
    builder = _builder(modules, 6)
    with patch.object(
        builder, "_compress_plans", wraps=builder._compress_plans
    ) as build:
        _publish(modules, builder, [6, 6], [60, 66], [57, 64], 2, settle=True)
    assert build.call_count == 1


def test_a_failed_publication_leaves_nothing_unsettled(modules):
    builder = _builder(modules, 6)
    group = builder.model_runner.h2d_groups["step_metadata"]
    failure = RuntimeError("injected publication failure")
    with (
        patch.object(group, "publish", side_effect=failure),
        pytest.raises(RuntimeError, match="injected publication failure"),
    ):
        _publish(modules, builder, [6], [60], [57], 1, settle=True)
    assert builder._unsettled is None
