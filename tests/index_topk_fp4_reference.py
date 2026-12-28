# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`index_stream.prefill_topk_fp4.topk_prefill_fp4` in torch, on any device: its ids
from exact logits, after checking all that the engine owes the kernels. FP4 rows and
key pages to call it with, laid out as the gfx950 index writer lays them out. And the
prefill metadata builder as far as it plans such rows."""

from itertools import accumulate
from types import SimpleNamespace

import numpy as np
import torch

HEADS, DIM, GROUP = 32, 128, 64  # a group: the keys the "mfma" layout permutes together
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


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
