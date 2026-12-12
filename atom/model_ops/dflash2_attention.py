# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Metadata adapter for AIter's public unified-attention extension."""

from __future__ import annotations

import importlib

import torch

_AITER_MODULE = "aiter.ops.unified_attention"
_AITER_API = "unified_attention"
_AITER_COMPATIBILITY_ERROR = (
    "ATOM DFlash2 requires AIter PR #9114 unified attention at "
    "1c309f74613b2f3ec7dc1ec228c160f9b2a3ed29, stacked on PR #9110 "
    "convolution at e56f21936580d9163a1144486626a58da4e80026."
)


def _load_aiter_op():
    try:
        module = importlib.import_module(_AITER_MODULE)
    except ModuleNotFoundError as exc:
        missing = exc.name
        if missing is None or not (
            missing == _AITER_MODULE or _AITER_MODULE.startswith(f"{missing}.")
        ):
            raise
        return None
    return vars(module).get(_AITER_API)


_AITER_OP = _load_aiter_op()


def dflash2_paged_block_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    kv_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_query_len: int,
    max_kv_len: int,
    k_descale: torch.Tensor,
    v_descale: torch.Tensor,
    entry_tokens: int,
    sliding_window: int,
    *,
    softmax_scale: float | None = None,
    causal_block: bool = False,
) -> torch.Tensor:
    """Adapt ATOM's uniform DFlash2 block metadata to unified attention.

    ``causal_block`` reads the block causally (a row sees the rows before it),
    as the Kimi-K3.1 MLA draft was trained; otherwise every row sees the whole
    block. Either way each row's left context is its own sliding window.
    """
    if _AITER_OP is None:
        raise RuntimeError(_AITER_COMPATIBILITY_ERROR)
    batch = kv_lens.shape[0]
    if query_start_loc.shape[0] != batch + 1 or query.shape[0] != batch * max_query_len:
        raise ValueError(
            "DFlash2 requires a uniform active query width represented by "
            "query_start_loc and max_query_len"
        )
    if k_cache.shape[1] != entry_tokens or v_cache.shape[1] != entry_tokens:
        raise ValueError(
            f"DFlash2 expected {entry_tokens} cache rows per entry, got "
            f"K={k_cache.shape[1]} and V={v_cache.shape[1]}"
        )

    if sliding_window > 0:
        # A window read sees at most window + rows - 1 keys. AIter routes and
        # splits the KV range on max_seqlen_k when the call is recorded, and
        # the draft graph is recorded with a context of just the block, so
        # that bound, not the live context, is what a replay must be sized for.
        max_kv_len = max(max_kv_len, sliding_window + max_query_len - 1)
    output = query.new_empty((*query.shape[:-1], v_cache.shape[-1]))
    return _AITER_OP(
        q=query,
        k=k_cache,
        v=v_cache,
        out=output,
        cu_seqlens_q=query_start_loc,
        max_seqlen_q=max_query_len,
        seqused_k=kv_lens,
        max_seqlen_k=max_kv_len,
        softmax_scale=(
            query.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
        ),
        causal=True,
        window_size=(sliding_window - 1, 0) if sliding_window > 0 else (-1, -1),
        block_table=block_tables,
        softcap=0.0,
        q_descale=None,
        k_descale=k_descale,
        v_descale=v_descale,
        equal_seqlen_q=True,
        bidirectional_query_block=not causal_block,
    )
