# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Native prefill graph metadata published through device buffers."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("cache_dtype", ["fp4", "fp8"])
@pytest.mark.parametrize(
    "phase", ["prefill", "single_token_prefill", "decode", "verify"]
)
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("publication", ["packed"])
def test_prefill_attention_graph_fixes_only_prefill_request_capacity(
    monkeypatch, cache_dtype, phase, bounded, publication
):
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.utils.h2d import PublicationOwner
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    is_prefill = phase in ("prefill", "single_token_prefill")
    device = "cuda" if publication == "packed" else "cpu"
    geo = V41PoolGeometry(
        1,
        (),
        32,
        4,
        512,
        32,
        kv_dtype=cache_dtype,
        speculative_tokens=2,
        layer_ratios=(0,),
    )
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geo, device, 32
    builder.max_bs = 4
    builder._bounded_producer_end = 20 if bounded else 0
    builder._bounded_producer_buckets = frozenset({8}) if bounded else frozenset()
    # DPA enables producer fusion while leaving the attention graph disabled.
    builder._prefill_window_fusion = True
    builder.cache = PagedAttentionCache(geo, 4, 4, device, max_tokens=8)
    builder.model_runner = SimpleNamespace(
        forward_vars=metadata_buffers(4, 8, 2, device, geo)
    )
    owner = None
    if publication != "unbound":
        owner = PublicationOwner(
            device, torch.cuda.Event() if device == "cuda" else None
        )
        names = ("cu_seqlens_q", "batch_id_per_q_token")
        early = owner.group(
            "early",
            [owner.bind(builder.model_runner.forward_vars[n], n) for n in names],
        )
        if publication == "packed":
            assert early.use_packed() == "packed"
    late_accesses = []
    cu = builder.model_runner.forward_vars["cu_seqlens_q"]
    original_copy = cu.copy_to_gpu

    def track_copy(*args, **kwargs):
        late_accesses.append("prefix copy")
        return original_copy(*args, **kwargs)

    monkeypatch.setattr(cu, "copy_to_gpu", track_copy)
    if owner is not None:
        original_wait = owner._wait_sources

        def track_wait():
            late_accesses.append("source wait")
            return original_wait()

        monkeypatch.setattr(owner, "_wait_sources", track_wait)
    pointers = None
    for count in (2, 1, 0, 2) if is_prefill else (2, 1):
        length = 3 if phase == "verify" else (2 if phase == "prefill" else 1)
        batch = SimpleNamespace(
            is_dummy_run=False,
            is_final_chunk=None,
            replaying={},
            state_slots_committed=list(range(count)),
            req_ids=tuple(range(count)),
            num_scheduled_tokens=(length,) * count,
            context_lens=(8 + length,) * count,
            block_tables=((0, 1),) * count,
            total_seqs_num=count,
            total_tokens_num=count * length,
        )
        if owner is not None:
            owner.begin()
        counts = builder.prepare_query_metadata(
            np.asarray((length,) * count, dtype=np.int32),
            count,
            8,
            is_prefill=is_prefill,
        )
        capacity = 4 if bounded and is_prefill else count
        assert counts == {"cu_seqlens_q": capacity + 1, "batch_id_per_q_token": 8}
        if owner is None:
            for name, width in counts.items():
                builder.model_runner.forward_vars[name].copy_to_gpu(width)
        else:
            early.set_counts(counts)
            early.publish()
        late_accesses.clear()
        metadata, _ = builder._prepare(
            batch,
            count,
            8,
            is_prefill=is_prefill,
            tentative=phase == "verify",
            max_q_len=None if is_prefill else length,
        )
        assert late_accesses == [], "The published query source must remain untouched"
        step = metadata.step
        if owner is not None:
            owner.finish()
        if device == "cuda":
            torch.cuda.synchronize()
        assert step.bounded_producer_end == (20 if bounded and is_prefill else 0)
        assert step.prefill_window_fusion is is_prefill
        assert step.decode is (not is_prefill)
        assert step.slots.numel() == capacity
        assert step.cu_seqlens_q.tolist() == (
            [i * length for i in range(count + 1)]
            + [count * length] * (capacity - count)
        )
        assert step.batch_ids[count * length :].tolist() == [-1] * (8 - count * length)
        if bounded and is_prefill:
            from atom.model_ops.attentions.deepseek_v41.planes import split_source

            size = (capacity * geo.ring_slots + 8) * geo.window_row_bytes
            planes = split_source(step.prefill_window_staging[:size], geo.head_dim)
            current = tuple(p[capacity * geo.ring_slots :] for p in planes)
            addresses = tuple(p.data_ptr() for p in (*planes, *current))
            pointers = addresses if pointers is None else pointers
            assert addresses == pointers
            assert step.swa_cached_until.shape == (capacity,)
            assert step.swa_replay_start.shape == (capacity,)
            assert step.swa_cached_until.count_nonzero() == 0
            assert step.swa_cached_until.data_ptr() == (
                builder.model_runner.forward_vars[
                    "v41_prefill_cached_until"
                ].gpu.data_ptr()
            )
        elif is_prefill:
            # Eager prefill also stages its window, at the live request width.
            assert step.prefill_window_staging is not None
        else:
            assert step.prefill_window_staging is None


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("token_bucket", [12, 24])
def test_prefill_slots_cover_the_padded_dspark_batch(token_bucket, device):
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.model_ops.deepseek_v41.draft_block import draft_step
    from atom.model_ops.deepseek_v41.dspark import draft_attention
    from tests.attentions.deepseek_v41.helpers import metadata_buffers, metadata_builder

    running_bs = 16
    geo = V41PoolGeometry(1, (), 32, 4, 512, 32, kv_dtype="fp8", speculative_tokens=5)
    builder = metadata_builder(DeepseekV41MetadataBuilder)
    builder.geometry, builder.device, builder.block_size = geo, device, geo.block_size
    builder.max_bs = 32
    builder._bounded_producer_end = 20
    builder._bounded_producer_buckets = frozenset({token_bucket})
    builder.cache = PagedAttentionCache(geo, 16, 32, device, max_tokens=token_bucket)
    for plane in builder.cache.ring_view(0):
        plane.view(torch.uint8).zero_()
    buffers = metadata_buffers(32, token_bucket, 1, device, geo)
    builder.model_runner = SimpleNamespace(forward_vars=buffers)
    slots = [7, 1, 4, 9, 2, 6, 3, 8, 5]
    batch = SimpleNamespace(
        is_dummy_run=False,
        is_final_chunk=None,
        replaying={},
        req_ids=tuple(range(len(slots))),
        state_slots_committed=slots,
        num_scheduled_tokens=(1,) * len(slots),
        context_lens=(1,) * len(slots),
        block_tables=((0,),) * len(slots),
        total_seqs_num=len(slots),
        total_tokens_num=len(slots),
    )
    # A tail exposed without being published would retain an earlier slot.
    buffers["v4_meta_state_slot_out"].gpu.fill_(3)
    counts = builder.prepare_query_metadata(
        np.asarray(batch.num_scheduled_tokens, dtype=np.int32),
        running_bs,
        token_bucket,
        is_prefill=True,
    )
    for name, width in counts.items():
        buffers[name].copy_to_gpu(width)
    metadata, _ = builder.prepare_prefill(batch, running_bs, token_bucket)

    assert metadata.state_slot_out.tolist() == slots + [0] * (running_bs - len(slots))
    assert metadata.step.slots.tolist() == slots + [0] * (token_bucket - len(slots))
    assert metadata.state_slot_out.data_ptr() == metadata.step.slots.data_ptr()
    if device == "cpu":
        return

    # DSpark gathers history at the padded anchor count, then concatenates
    # that BF16 history with the current block along the token dimension.
    anchors = torch.zeros(running_bs, dtype=torch.long, device="cuda")
    layers = torch.tensor([0], device="cuda")
    history = builder.cache.read_windows(layers, metadata.state_slot_out[:running_bs])[
        0
    ]
    positions = torch.arange(geo.ring_slots, device="cuda").expand(running_bs, -1)
    step = draft_step(positions, anchors, 5, geo.window_size)
    keys = history.new_zeros((running_bs, 5, geo.head_dim))
    query = history.new_zeros((running_bs, 5, 8, geo.head_dim))
    output = draft_attention(
        query, history, keys, torch.zeros(8, device="cuda"), step, geo.head_dim**-0.5
    )
    torch.testing.assert_close(output, query, rtol=0, atol=0)


@pytest.mark.parametrize("publication", ["packed"])
def test_prefill_replay_boundaries_publish_before_layers(monkeypatch, publication):
    """Resumed/empty transitions reuse addresses, with no layer-local upload."""
    from atom.model_ops.attentions.deepseek_v41.backend import (
        DeepseekV41MetadataBuilder,
    )
    from atom.model_ops.attentions.deepseek_v41.cache import PagedAttentionCache
    from atom.model_ops.attentions.pool_layout.v41_pool_geometry import V41PoolGeometry
    from atom.utils.h2d import PublicationOwner
    from tests.attentions.deepseek_v41.helpers import PagedRequest, begin_step

    device = "cuda" if publication == "packed" else "cpu"
    builder = DeepseekV41MetadataBuilder.__new__(DeepseekV41MetadataBuilder)
    buffers = builder._prefill_replay_buffers(4, device)
    builder.model_runner = SimpleNamespace(forward_vars=buffers)
    geo = V41PoolGeometry(1, (), 32, 4, 512, 32, kv_dtype="fp8", layer_ratios=(0,))
    # Cache slots can outnumber the graph's request capacity. In particular,
    # a zero-floor resume must not substitute the larger cache zero buffer.
    cache = PagedAttentionCache(geo, 4, 5, device, max_tokens=8)
    owner = group = None
    if publication != "unbound":
        owner = PublicationOwner(
            device, torch.cuda.Event() if device == "cuda" else None
        )
        group = owner.group(
            "step_metadata", [owner.bind(buf, name) for name, buf in buffers.items()]
        )
        if publication == "packed":
            assert group.use_packed() == "packed"
    copies = []
    for name, buf in buffers.items():
        original = buf.copy_to_gpu

        def copy(*args, _name=name, _copy=original, **kwargs):
            copies.append(_name)
            return _copy(*args, **kwargs)

        monkeypatch.setattr(buf, "copy_to_gpu", copy)

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("The already-staged boundaries must not be uploaded again")

    monkeypatch.setattr(cache, "publish_replay_layout", unexpected_upload)
    pointers = None
    for floors, cached in (
        ([0, 0], [0, 0]),
        ([16], [33]),
        ([0, 0], [16, 0]),
        ([], []),
        ([0, 16], [0, 34]),
    ):
        if owner is not None:
            owner.begin()
        copies.clear()
        layout = builder._stage_prefill_replay_layout(
            np.asarray(floors, np.int32),
            np.asarray(cached, np.int32),
            4,
            publication_group=group,
        )
        assert len(copies) == (2 if group is None else 0)
        requests = tuple(
            PagedRequest(i, floor, 2 * i, 2, i, (0, 1))
            for i, floor in enumerate(floors)
        )
        step = begin_step(
            cache,
            requests,
            is_prefill=True,
            running_bs=4,
            running_tokens=8,
            floors=np.asarray(floors, np.int32),
            cached_until=np.asarray(cached, np.int32),
            replay_layout=layout,
        )
        if group is not None:
            group.publish()
            owner.finish()
        if device == "cuda":
            torch.cuda.synchronize()
        actual = (step.swa_replay_start, step.swa_cached_until)
        # A resume whose floors are all zero keeps zero bounds, as on every
        # other path; the addresses are still the staged ones.
        bound = cached if any(floors) else [0] * len(cached)
        assert [p.tolist() for p in actual] == [
            values + [0] * (4 - len(values)) for values in (floors, bound)
        ]
        addresses = tuple(p.data_ptr() for p in actual)
        pointers = addresses if pointers is None else pointers
        assert addresses == pointers
