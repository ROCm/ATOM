# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DFlash2 draft's candidate top-k over the TP-sharded vocabulary, without all-gathering the logits.

``head_and_sample`` used to gather the full [rows, vocab] logits (``allgather_lastdim``)
and run ``torch.topk`` over them.  The top-k of the union is the top-k of the per-shard top-k's, so every rank selects its
own k winners (aiter ``topk_select``), the (value, id) pairs (2k floats a row) are all-gathered, and the k winners of the
tp*k candidates are taken.  Values are the very same GEMM outputs, the candidate set is the same; the order of the k
candidates is not sorted (``draft_walk`` breaks exact score ties by larger unary logit, then smaller id, which is
what the sorted order gave).
"""

import torch

TOP_K = 16


def plain_tp_head(head) -> bool:
    """True where ``ParallelLMHead.forward`` would be ``gather_logits(local_logits(x))`` on a TP > 1 decode draft pass."""
    if head.tp_size <= 1:
        return False
    from atom.distributed.ulysses_sp import sp_is_enabled
    from atom.plugin import is_plugin_mode
    from atom.utils.forward_context import get_forward_context

    if is_plugin_mode() or sp_is_enabled():
        return False
    ctx = get_forward_context().context
    if ctx.is_prefill and not ctx.is_draft:
        return False
    return not head._can_use_dp_sharded_head(ctx)


def _topk(x: torch.Tensor, k: int):
    from aiter import topk_select

    # `deterministic`: the selected set is a function of the row alone, so every
    # TP rank's candidate pairs -- and the walk that reads them -- agree across
    # ranks. The order is not promised and the walk does not read it. `tie`
    # would also pin the tied column, but gives up aiter's small-k selector.
    return topk_select(x, k, deterministic=True, return_value=True)


def sharded_topk(head, x: torch.Tensor, k: int = TOP_K):
    """x [N, hidden] -> (values [N, k] fp32 raw logits, ids [N, k] int64 vocab ids), the k largest of the full-vocab logits."""
    from aiter.dist.parallel_state import get_tp_group

    from atom.utils import envs

    n = x.shape[0]
    tp = head.tp_size
    local = head.local_logits(x)
    if local.dtype != torch.float32:
        local = local.float()
    vals, idx = _topk(local, k)  # [N, k] fp32, [N, k] int32 (shard-relative)
    gid = idx + int(head.vocab_start_idx)
    packed = torch.cat(
        (vals, gid.float()), dim=1
    )  # [N, 2k]: ids ride as floats (exact below 2**24, like the argmax pack)
    gathered = (
        get_tp_group()
        .all_gather(packed, dim=-1, use_custom=envs.ATOM_USE_CUSTOM_ALL_GATHER)
        .view(n, tp, 2 * k)
    )
    all_vals = gathered[:, :, :k].contiguous().view(n, tp * k)
    all_ids = gathered[:, :, k:].contiguous().view(n, tp * k)
    best, pos = _topk(all_vals, k)
    ids = all_ids.gather(1, pos.long()).long()  # float ids -> int64
    return best, ids
