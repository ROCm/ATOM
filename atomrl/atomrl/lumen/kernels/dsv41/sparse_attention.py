# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""DeepSeek-V4.1's shared-KV sparse attention, forward and backward, through AITER's
`sparse_mla_dsv4_train`.

AITER takes one pool of kv rows and no batch, so the batch's rows are laid end to end and each
sequence's slots shifted onto its own. The backward runs `QUERY_CHUNK` queries at a time: it holds
an fp32 kv row for every (query, slot), 21 GB for 16K queries of 640 slots at once.
"""

import torch

QUERY_CHUNK = 1024


def sparse_attention(q, kv, attn_sink, topk_idxs, softmax_scale):
    """`ops.sparse_attention` through AITER: q [b, s, h, d], kv [b, n, d], attn_sink [h],
    topk_idxs [b, s, slots] with -1 for an empty slot; [b, s, h, d] in q's dtype."""
    from aiter.ops.triton.attention.sparse_mla_dsv4_train import sparse_mla_dsv4_train

    b, s, h, d = q.shape
    if kv.dim() != 3 or kv.shape[0] != b or kv.shape[2] != d:
        raise ValueError(f"kv {tuple(kv.shape)} does not match q {tuple(q.shape)}")
    if topk_idxs.shape[:2] != (b, s):
        raise ValueError(
            f"topk_idxs {tuple(topk_idxs.shape)} does not match q {tuple(q.shape)}"
        )
    if attn_sink.shape != (h,):
        raise ValueError(
            f"attn_sink {tuple(attn_sink.shape)} is not one logit per head ({h})"
        )
    n = kv.shape[1]
    first = torch.arange(b, device=q.device).view(b, 1, 1) * n
    slots = torch.where(topk_idxs >= 0, topk_idxs + first, -1).to(torch.int32)
    out = sparse_mla_dsv4_train(
        q.reshape(b * s, h, d).contiguous(),
        kv.reshape(b * n, d).contiguous(),
        attn_sink.float(),
        slots.view(b * s, -1).contiguous(),
        softmax_scale,
        query_chunk=QUERY_CHUNK,
    )
    return out.view(b, s, h, d)
