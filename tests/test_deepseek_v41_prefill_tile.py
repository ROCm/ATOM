# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The query tile of the DSV4.1 packed-cache prefill, without a GPU."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_ops.attentions.deepseek_v41 import prefill_tile


@pytest.mark.parametrize(
    "arch,running_bs,tile",
    [
        ("gfx1250", 1, 384),
        ("gfx1250", 16, 384),
        ("gfx1250", 17, 32),
        ("gfx950", 1, 32),
        ("gfx942", 16, 32),
    ],
)
def test_prefill_query_tile_by_arch_and_requests(monkeypatch, arch, running_bs, tile):
    monkeypatch.setattr(prefill_tile, "_is_gfx1250", lambda: arch == "gfx1250")
    assert prefill_tile._prefill_query_tile(running_bs) == tile


def test_builder_hands_the_tile_to_its_prefill_tail_and_ubatch_steps(monkeypatch):
    """One serving prefill with a decoder tail, cut into two micro-batches: the
    step, the tail and both micro-batch steps carry the chosen tile."""
    with atom_without_aiter() as load:
        backend = load("atom.model_ops.attentions.deepseek_v41.backend")
        cache_module = load("atom.model_ops.attentions.deepseek_v41.cache")
        pool = load("atom.model_ops.attentions.pool_layout.v41_pool_geometry")
        tbo = load("atom.utils.tbo.ubatch_splitting")
        helpers = load("tests.attentions.deepseek_v41.helpers")
        tile_module = load("atom.model_ops.attentions.deepseek_v41.prefill_tile")
        monkeypatch.setattr(tile_module, "_is_gfx1250", lambda: True)

        lengths, starts, tokens = (10, 4), (3, 8), 32
        geo = pool.V41PoolGeometry(
            4,
            ((0, 2), (2, 1)),
            32,
            4,
            512,
            32,
            layer_ratios=(0, 1, 2),
            index_topk=4,
        )
        cls = backend.DeepseekV41MetadataBuilder
        builder = cls.__new__(cls)
        builder.device, builder.geometry, builder.block_size = "cpu", geo, 32
        builder.cache = cache_module.PagedAttentionCache(
            geo, 8, 4, "cpu", max_tokens=tokens
        )
        builder.max_bs, builder.max_num_batched_tokens = 4, tokens
        builder.engram = None
        builder._decoder_replays = True
        builder._prefill_window_fusion = False
        buffers = helpers.metadata_buffers(4, tokens, 4, "cpu", geo)
        builder.model_runner = SimpleNamespace(forward_vars=buffers)
        buffers.update(
            builder._step_buffer_copies(
                backend.DECODER_ROWS, builder._step_buffer_names()
            )
            | builder._decoder_layout_buffers()
        )
        buffers.update(builder._ubatch_step_buffers())
        ubatches = range(tbo.NUM_TBO_UBATCHES)
        builder._ubatch_prefill_window_staging = [None for _ in ubatches]
        builder._ubatch_indptrs = [
            {
                ratio: tuple(
                    torch.empty(tokens + 1, dtype=torch.int32) for _ in range(2)
                )
                for ratio in geo.layer_ratios
            }
            for _ in ubatches
        ]
        batch = SimpleNamespace(
            is_dummy_run=False,
            is_final_chunk=None,
            replaying={},
            state_slots_committed=[3, 1],
            req_ids=(0, 1),
            num_scheduled_tokens=lengths,
            context_lens=tuple(a + b for a, b in zip(starts, lengths)),
            block_tables=((0, 1, 2, 3), (4, 5, 6, 7)),
            total_tokens_num=sum(lengths),
            total_seqs_num=len(lengths),
        )
        helpers.stage_query_layout(builder, lengths, 2, sum(lengths))
        metadata, _ = builder.prepare_prefill(
            batch,
            2,
            sum(lengths),
            ubatch_slices=(
                tbo.UBatchSlice(slice(0, 1), slice(0, 7)),
                tbo.UBatchSlice(slice(0, 2), slice(7, 14)),
            ),
        )

    assert metadata.step.query_tile == 384, "built prefill step"
    assert metadata.step.decoder.tail.query_tile == 384, "tail step"
    assert [ub.step.query_tile for ub in metadata.ubatches] == [384, 384], "ubatch"
