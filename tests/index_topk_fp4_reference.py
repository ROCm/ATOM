# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""index_stream's FP4 top-k launches in torch, on any device: `topk_prefill_fp4` of
prefill_topk_fp4 and `topk_decode_fp4` of decode_topk_fp4. Their ids come from exact
logits, and a check beside each holds a call to all that the engine owes the kernels.
FP4 rows and key pages to call them with, laid out as the gfx950 index writer lays them
out. The metadata builder as far as it plans such rows. And AITER's scorer, its top-k
and the launch behind it, for a CPU test to compare with."""

from itertools import accumulate, pairwise
from types import SimpleNamespace

import numpy as np
import torch

HEADS, DIM, GROUP = 32, 128, 64  # a group: the keys the "mfma" layout permutes together
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
WEIGHT_SCALE = 0.015625


def dequantize(values, scales):
    """`[..., 64]` packed E2M1 pairs and `[..., 4]` E8M0 scales as `[..., 128]` fp64."""
    levels = torch.tensor(LEVELS, dtype=torch.float64, device=values.device)
    levels = torch.cat((levels, -levels))
    pairs = torch.stack((values & 15, values >> 4), dim=-1).flatten(-2)
    scale = torch.exp2(scales.double() - 127).masked_fill(scales == 255, torch.nan)
    return levels[pairs.long()] * scale.repeat_interleave(32, dim=-1)


def query_values(q, q_scale):
    """`q_scale` [R, 2, 32, 2]: the scale of dims 32 c .. at [c % 2, head, c // 2]."""
    return dequantize(q, q_scale.permute(0, 2, 3, 1).flatten(2))


def key_values(kv_cache, kv_scale):
    """The keys of whole groups in order. `kv_cache` [G, 4, 64, 16]: 16 bytes for each
    32 dims; `kv_scale` [G, 2, 32, 4]: key j's scale c at [c % 2, j % 32, c // 2 * 2 + j // 32].
    """
    groups = kv_cache.shape[0]
    scales = kv_scale.view(groups, 2, 32, 2, 2).permute(0, 4, 2, 3, 1)
    values = kv_cache.transpose(1, 2).reshape(groups * GROUP, DIM // 2)
    return dequantize(values, scales.reshape(groups * GROUP, 4))


def request_keys_of(kv_cache, kv_scale, table, count, block_rows):
    """The first `count` keys behind a request's `table` row."""
    per_block = block_rows // GROUP
    blocks = table[: -(-count // block_rows)].long()
    groups = blocks[:, None] * per_block + torch.arange(per_block, device=table.device)
    groups = groups.flatten()
    return key_values(kv_cache[groups], kv_scale[groups])[:count]


def exact_logits(query, weights, keys):
    """`sum_h relu(q[r, h] . k[j]) w[r, h]` of `query` [R, 32, 128] and `keys` [S, 128]."""
    total = torch.zeros(len(query), len(keys), dtype=torch.float64, device=query.device)
    for head in range(HEADS):
        dots = (query[:, head] @ keys.T).clamp_(min=0)
        total += dots.mul_(weights[:, head, None].double())
    return total


def check_call(
    elements,
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    query_start_loc,
    row_ends,
    ids,
    workspace,
    *,
    block_rows,
    request_rows,
    request_keys,
):
    """What the engine owes `topk_prefill_fp4`, `elements` its `workspace_elements`."""
    rows, requests, groups = len(ids), len(request_rows), len(kv_cache)
    for tensor, dtype, shape in (
        (q, torch.uint8, (rows, HEADS, DIM // 2)),
        (q_scale, torch.uint8, (rows, 2, 32, 2)),
        (kv_cache, torch.uint8, (groups, 4, GROUP, 16)),
        (kv_scale, torch.uint8, (groups, 2, 32, 4)),
        (weights, torch.bfloat16, (rows, HEADS)),
        (query_start_loc, torch.int32, (requests + 1,)),
        (row_ends, torch.int32, (rows,)),
        (ids, torch.int32, (rows, ids.shape[1])),
        (workspace, torch.float32, (workspace.numel(),)),
    ):
        assert tensor.dtype == dtype and tensor.shape == shape
        assert tensor.is_contiguous()
    assert block_tables.dtype == torch.int32 and block_tables.shape[0] == requests
    assert block_tables.stride(1) == 1 or block_tables.shape[1] == 1
    assert workspace.numel() >= elements(rows, requests)
    assert all(type(n) is int for n in (block_rows, *request_rows, *request_keys))
    assert len(request_keys) == requests and min(request_rows) >= 1
    assert query_start_loc[0] == 0 and query_start_loc[-1] == rows
    assert tuple(query_start_loc.diff().tolist()) == request_rows
    ends = torch.split(row_ends, list(request_rows))
    for table, bounds, keys in zip(block_tables, ends, request_keys, strict=True):
        assert bounds[0] >= 1 and bounds[-1] == keys and (bounds.diff() == 1).all()
        blocks = table[: -(-keys // block_rows)]
        assert len(blocks) * block_rows >= keys
        assert blocks.min() >= 0 and (blocks.max() + 1) * block_rows <= groups * GROUP


def topk_prefill_fp4(
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    query_start_loc,
    row_ends,
    ids,
    workspace,
    *,
    block_rows,
    request_rows,
    request_keys,
):
    """The kernels' ids, in ascending order here: they promise none."""
    workspace.fill_(torch.nan)  # theirs until they return
    topk, first = ids.shape[1], 0
    for table, rows, keys in zip(block_tables, request_rows, request_keys, strict=True):
        span = slice(first, first + rows)
        logits = exact_logits(
            query_values(q[span], q_scale[span]),
            weights[span],
            request_keys_of(kv_cache, kv_scale, table, keys, block_rows),
        )
        unseen = torch.arange(keys, device=ids.device) >= row_ends[span, None]
        logits = torch.where(unseen | logits.isnan(), -torch.inf, logits)
        best = logits.topk(min(topk, keys), dim=1)
        picked = torch.where(best.values > -torch.inf, best.indices, keys)
        picked = picked.sort(dim=1).values
        ids[span] = -1
        ids[span, : picked.shape[1]] = torch.where(picked < keys, picked, -1).int()
        first += rows
    return workspace[:1].view(torch.int32).zero_()


def check_decode_call(
    elements,
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    row_ends,
    ids,
    workspace,
    *,
    group,
    block_rows,
    slots=None,
):
    """What the engine owes `topk_decode_fp4`, `elements` its `workspace_elements`."""
    rows, groups = len(ids), len(kv_cache)
    requests = rows // group
    assert rows == requests * group > 0
    tensors = [
        (q, torch.uint8, (rows, HEADS, DIM // 2)),
        (q_scale, torch.uint8, (rows, 2, 32, 2)),
        (kv_cache, torch.uint8, (groups, 4, GROUP, 16)),
        (kv_scale, torch.uint8, (groups, 2, 32, 4)),
        (weights, torch.bfloat16, (rows, HEADS)),
        (row_ends, torch.int32, (rows,)),
        (ids, torch.int32, (rows, ids.shape[1])),
        (workspace, torch.float32, (workspace.numel(),)),
    ]
    if slots is not None:
        tensors += [(tensor, torch.int32, (len(tensor),)) for tensor in slots]
        _, first, request, place, out = slots
        assert len(request) >= rows and len(place) > rows
        assert len(first) > int(request[:rows].max()) + 1
        assert len(out) >= rows * ids.shape[1]
    for tensor, dtype, shape in tensors:
        assert tensor.dtype == dtype and tensor.shape == shape
        assert tensor.is_contiguous()
    assert block_tables.dtype == torch.int32 and block_tables.shape[0] == requests
    assert block_tables.stride(1) == 1
    assert workspace.numel() >= elements(rows)
    assert type(group) is int and type(block_rows) is int
    for table, keys in zip(block_tables, row_ends[group - 1 :: group].tolist()):
        blocks = table[: -(-keys // block_rows)]
        assert len(blocks) * block_rows >= keys >= 0
        assert not keys or 0 <= blocks.min() <= blocks.max() < groups * GROUP // (
            block_rows
        )


def topk_decode_fp4(
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    row_ends,
    ids,
    workspace,
    *,
    group,
    block_rows,
    slots=None,
):
    """The kernels' ids, in ascending order here: they promise none. A request's last
    row alone says how many keys it has, each row before it sees one fewer."""
    workspace.fill_(torch.nan)  # theirs until they return
    ids.fill_(-1)
    ends = row_ends[group - 1 :: group].tolist()
    for request, (table, end) in enumerate(zip(block_tables, ends, strict=True)):
        span = slice(request * group, (request + 1) * group)
        logits = exact_logits(
            query_values(q[span], q_scale[span]),
            weights[span],
            request_keys_of(kv_cache, kv_scale, table, end, block_rows),
        )
        for row, picked in enumerate(ids[span]):
            seen = logits[row, : max(end - group + 1 + row, 0)]
            best = seen.topk(min(len(picked), len(seen))).indices
            picked[: len(best)] = best.sort().values.int()
    if slots is not None:
        held, first, request, place, out = slots
        gather_slots(place, request, ids, held, first, out)
    return ids


def gather_slots(place, request, ids, slots, first, out):
    """`triton_gather_kv_indices_sparse`: row r's ids as cache slots of its request, into
    `out` from `place[r]` up to `place[r + 1]`, 0 for one that names no key."""
    for row, picked in enumerate(ids):
        start, end = place[row : row + 2].tolist()
        picked, base, have = picked[: end - start].long(), 0, 0
        if (owner := int(request[row])) >= 0:  # -1: padding
            base, have = int(first[owner]), int(first[owner + 1] - first[owner])
        named = (picked >= 0) & (picked < have)
        chosen = slots[torch.where(named, base + picked, 0)]
        out[start : start + len(picked)] = torch.where(named, chosen, 0)


def random_fp4(count, generator, *, spread=3):
    """`count` vectors of 128 random FP4 values as `[count, 64]` bytes, `[count, 4]` scales."""
    values = torch.randint(0, 256, (count, DIM // 2), generator=generator)
    scales = torch.randint(127 - spread, 128, (count, 4), generator=generator)
    return values.to(torch.uint8), scales.to(torch.uint8)


def query_rows(rows, generator):
    """`rows` random query rows in the writer's layout, and their BF16 head weights."""
    values, scales = random_fp4(rows * HEADS, generator)
    q_scale = scales.view(rows, HEADS, 2, 2).permute(0, 3, 1, 2).contiguous()
    weights = torch.randn(rows, HEADS, generator=generator).bfloat16()
    return values.view(rows, HEADS, DIM // 2), q_scale, weights


def key_pages(contexts, block_rows, generator, *, spare=3, behind=1 << 30):
    """Requests of `contexts` keys on scattered blocks of an index plane with `spare`
    blocks nobody owns: `kv_cache`, `kv_scale` and the requests' `block_tables`, whose
    entries behind a request's last block are `behind`: no block, so that a reader
    that follows one fails, or 0 as a server's hold there."""
    counts = [-(-context // block_rows) for context in contexts]
    total = sum(counts) + spare
    values, scales = random_fp4(total * block_rows, generator)
    kv_cache = values.view(-1, GROUP, 4, 16).transpose(1, 2).contiguous()
    kv_scale = scales.view(-1, 2, 32, 2, 2).permute(0, 4, 2, 3, 1)
    kv_scale = kv_scale.reshape(-1, 2, 32, 4).contiguous()
    order = torch.randperm(total, generator=generator).int()
    tables = torch.full((len(contexts), max(counts) + 2), behind, dtype=torch.int32)
    for table, blocks in zip(tables, order[: sum(counts)].split(counts)):
        table[: len(blocks)] = blocks
    return kv_cache, kv_scale, tables


def index_builder(aiter_mla, *, topk, block_rows, **change):
    """A prefill server's `AiterMLAMetadataBuilder` as far as its FP4 index goes.
    `change`: its attributes or, by their names, its config's."""
    config = SimpleNamespace(
        index_cache_layout="mfma",
        tensor_parallel_size=1,
        max_model_len=1 << 20,
        hf_config=SimpleNamespace(index_head_dim=DIM),
    )
    builder = object.__new__(aiter_mla.AiterMLAMetadataBuilder)
    vars(builder).update(
        _indexer_fp4=True,
        is_sparse=True,
        index_kpool=1,
        dcp_world_size=1,
        index_n_heads=HEADS,
        index_topk=topk,
        max_bs=64,
        max_num_batched_tokens=16384,
        model_runner=SimpleNamespace(config=config, block_size=block_rows),
    )
    for name, value in change.items():
        setattr(builder if name in vars(builder) else config, name, value)
    builder._prefill_topk_fp4 = builder._resolve_prefill_topk_fp4()
    return builder


def index_rows(aiter_mla, builder, contexts, counts, tables):
    """The step's `IndexRows` for the last `counts[b]` rows of requests of `contexts[b]`
    keys, staged on the host and built over the uploads as a prefill's are."""
    row_cu = np.array([0, *accumulate(counts)], dtype=np.int32)
    ends = np.concatenate(
        [np.arange(c - n, c) + 1 for c, n in zip(contexts, counts, strict=True)]
    ).astype(np.int32)
    requests, rows, device = len(counts), len(ends), tables.device
    host = {"cu_seqlens_q": row_cu, "index_row_ends": np.zeros(rows, np.int32)}
    buffers = {name: SimpleNamespace(np=value) for name, value in host.items()}
    builder.model_runner.forward_vars = buffers
    group = SimpleNamespace(set_counts=lambda counts: None)
    staged = builder._stage_prefill_index_rows(
        requests, requests + 1, ends, False, True, group, ""
    )
    for buffer in buffers.values():
        buffer.gpu = torch.tensor(buffer.np, device=device)
    # A step runs padding beside its scheduled requests: one more, of no row.
    starts = torch.tensor([*row_cu, row_cu[-1]], dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        cu_seqlens_q=starts,
        block_tables=torch.cat((tables, torch.zeros_like(tables[:1]))),
        max_seqlen_q=max(counts),
    )
    split = aiter_mla.RowSplit.of(staged.rows)
    builder._finish_prefill_index_rows(metadata, requests, staged, 0, "", split)
    return metadata.index_rows


def decode_builder(aiter_mla, chunk, *, topk, block_rows, next_n, device, **change):
    """A server's `AiterMLAMetadataBuilder` as far as its FP4 decode rows go, of
    ``next_n`` for each request, with the logits plane its `__init__` allocates."""
    change = {
        "max_bs": 16,
        "kv_transfer_config": None,
        "speculative_config": None,
        "dspark": SimpleNamespace(confidence_schedule=False),
        **change,
    }
    builder = index_builder(aiter_mla, topk=topk, block_rows=block_rows, **change)
    builder.device = torch.device(device)
    builder._decode_topk_fp4 = builder._resolve_decode_topk_fp4(next_n)
    rows, room = builder.max_bs * next_n, builder._decode_topk_capacity(next_n)
    capacity = chunk.plane_capacity(rows, builder._index_decode_width())
    plane = chunk.LogitsWorkspace(max(capacity, room), device).packed_logits()
    builder._decode_topk_workspace = plane[:room]
    builder.index_logits_workspace = chunk.LogitsWorkspace.over(plane[:capacity])
    builder._fp4_launches = aiter_mla.Fp4LaunchStorages(
        builder.device, rows, builder.max_bs
    )
    ends = torch.zeros(rows, dtype=torch.int32, device=device)
    builder.model_runner.forward_vars = {"index_row_ends": SimpleNamespace(gpu=ends)}
    return builder


def decode_metadata(aiter_mla, builder, contexts, tables, next_n, *, running_bs=None):
    """The metadata of a decode step whose requests hold `contexts` keys each, their last
    ``next_n`` those of the step's own tokens, padded to ``running_bs`` requests as
    `stage_decode` pads: rows without a key or a request, and room for no slot."""
    bs, device = len(contexts), tables.device
    running_bs, topk = running_bs or bs, builder.index_topk
    rows, running = bs * next_n, running_bs * next_n
    lengths, cu = np.full(bs, next_n), np.arange(bs + 1) * next_n
    positions = aiter_mla.decode_positions(np.array(contexts), lengths, cu)
    ends = np.zeros(running, dtype=np.int32)
    ends[:rows] = aiter_mla.decode_row_ends(positions, 1, builder._index_decode_width())
    builder.model_runner.forward_vars["index_row_ends"].gpu[:running] = torch.tensor(
        ends
    ).to(device)
    ints = lambda values: torch.tensor(values, dtype=torch.int32, device=device)
    padding = [0] * (running_bs - bs)
    block = builder.model_runner.block_size
    keys = [torch.arange(context, device=device) for context in contexts]
    slots = [table[j // block] * block + j % block for table, j in zip(tables, keys)]
    metadata = SimpleNamespace(
        max_seqlen_q=next_n,
        cu_seqlens_q=ints([*cu, *(rows for _ in padding)]),
        block_tables=torch.cat(
            (tables, tables.new_zeros(len(padding), tables.shape[1]))
        ),
        kv_indices=torch.cat(slots).int(),
        kv_indptr=ints([0, *accumulate([*contexts, *padding])]),
        batch_id_per_q_token=ints(
            [*np.repeat(np.arange(bs), next_n), *[-1] * (running - rows)]
        ),
        sparse_kv_indptr=ints([0, *accumulate(np.minimum(ends, topk).tolist())]),
        sparse_kv_indices=ints([-9]).expand(running * topk).clone(),
        slot_mapping=ints([-1] * running),
        run_sparse=True,
    )
    metadata.index_rows = builder._decode_index_rows(metadata, bs, next_n, rows)
    return metadata


def run_indexer(forward, monkeypatch, builder, metadata, query, pages):
    """`_sparse_attn_indexer_body` on a decode step's `metadata`, as a layer of a model
    calls it; the launch that would quantize the layer's query hands out `query`, the
    `(values, scales, weights)` of the running rows. The selection is in `metadata`."""
    q, q_scale, weights = query
    kv_cache, kv_scale = pages

    def written(q_in, q_out, weights_in, weights_out, *args, q_scale_out, **named):
        q_out.copy_(q), q_scale_out.copy_(q_scale), weights_out.copy_(weights)

    indexer = SimpleNamespace(
        _indexer_fp4=True,
        _index_cache_layout=builder.model_runner.config.index_cache_layout,
        exchange_stream=None,
        k_cache=SimpleNamespace(kv_cache_scale=kv_scale),
        rope_dim=0,
        use_nope_cache_fusion=False,
    )
    config = SimpleNamespace(
        kv_cache_block_size=builder.model_runner.block_size,
        dcp_config=SimpleNamespace(interleave_size=1),
        compilation_config=SimpleNamespace(static_forward_context={"layer": indexer}),
    )
    context = SimpleNamespace(is_prefill=False, is_dummy_run=False)
    step = SimpleNamespace(context=context, attn_metadata=metadata, tr_graph=None)
    for name, value in {
        "get_current_atom_config": lambda: config,
        "get_forward_context": lambda: step,
        "get_dcp_world_size": lambda: 1,
        "pcp_is_enabled": lambda: False,
        "indexer_qk_rope_quant_and_cache": written,
    }.items():
        monkeypatch.setattr(forward, name, value)
    none = torch.empty(0, dtype=torch.int32, device=q.device)
    rows = q.shape[0]
    forward._sparse_attn_indexer_body(
        hidden_states=q,
        k_cache_prefix="layer.k_cache",
        kv_cache=kv_cache,
        q_input=torch.empty(rows, HEADS, DIM, dtype=torch.bfloat16, device=q.device),
        k=none,
        weights=weights,
        quant_block_size=DIM,
        scale_fmt=None,
        topk_tokens=builder.index_topk,
        head_dim=DIM,
        max_model_len=builder._index_decode_width(),
        total_seq_lens=0,
        sparse_kv_indices_buffer=none,
        dcp_sparse_kv_indptr_buffer=none,
        dcp_owned_counts_buffer=none,
        k_norm_weight=none,
        k_norm_bias=none,
        k_norm_eps=1e-6,
        positions=none,
        cos_cache=none,
        sin_cache=none,
        weights_scale=WEIGHT_SCALE,
        is_neox_style=False,
        use_qk_rope_cache_fusion=False,
        stable_topk=False,
        kv_cache_scale=kv_scale,
    )


def aiter_config(calls, device, **bounds):
    """`mqa_logits_mxfp4_config`, noted in `calls`: the bounds it was given."""
    calls.append(("config", bounds["max_rows"]))
    entry = bounds["page_size"] * bounds["pages_per_block"]
    return SimpleNamespace(
        block_table_width=-(-bounds["max_seq_len"] // entry), **bounds
    )


def aiter_logits(
    layout,
    calls,
    q,
    q_scale,
    kv_cache,
    kv_scale,
    weights,
    block_tables,
    query_start_loc,
    row_ends,
    *,
    cfg,
    schedule,
    weight_scale,
    out,
    out_offsets,
):
    """`mqa_logits_mxfp4` in numpy, noted in `calls`. It reads the planes through the
    byte addresses of `layout` (`indexer.layout`)."""
    assert schedule is None and out_offsets is None
    calls.append(("aiter", len(q)))
    levels = np.array([*LEVELS, *(-v for v in LEVELS)])
    plane, plane_scale = kv_cache.numpy().reshape(-1), kv_scale.numpy().reshape(-1)
    chunks, columns = np.arange(4), np.arange(64)

    def vectors(packed, scale):
        codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(len(packed), 128)
        return levels[codes] * np.repeat(np.exp2(scale - 127.0), 32, axis=1)

    entry = cfg.page_size * cfg.pages_per_block
    for request, (lo, hi) in enumerate(pairwise(query_start_loc.tolist())):
        for row in range(lo, hi):
            j = np.arange(int(row_ends[row]))
            at = block_tables[request].numpy()[j // entry] * np.int64(entry) + j % entry
            packed = plane[layout.fp4_cache_byte(at[:, None], columns)]
            scale = plane_scale[layout.fp4_scale_byte(at[:, None], chunks)]
            query = vectors(
                q[row].numpy(), q_scale[row].numpy()[chunks % 2, :, chunks // 2].T
            )
            dots = np.maximum(vectors(packed, scale) @ query.T, 0)
            logits = dots @ weights[row].double().numpy() * weight_scale
            out[row, : len(j)] = torch.from_numpy(logits)
    return out


def aiter_topk(scores, group, row_ends, out, count, *strides, k, **shape):
    """`top_k_per_row_decode` of a band whose rows have an end each."""
    assert group == 1 and len(scores) == len(row_ends) == len(out) == count
    out.fill_(-1)
    for logits, end, ids in zip(scores, row_ends.tolist(), out):
        best = logits[:end].topk(min(k, end)).indices
        ids[: len(best)] = best.int()
