# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MLA decode pieces the K3 mono folds run instead of
``MLAAttention.forward_impl``, built from the layer's own weights, scales and
metadata and the aiter ops ``forward_impl`` calls:

* ``write_q_out``: the decode q prep -- q_proj and the absorb
  (``_q_proj_and_k_up_proj``), then aiter's rope + ``q_out`` + FP8 KV-cache
  row (``fused_qk_rope_concat_and_cache_mla``);
* ``latent_decode``: aiter's MLA decode (``mla_decode_fwd``) from a ``q_out``
  to the latent output ``[rows, heads, kv_lora_rank]``, i.e. ``_forward_decode``
  without its v-up -- the MLA post fold runs v-up in K2.

Both reproduce ``forward_impl``'s branch for the one configuration the folds
bind (``weights._mla_impl_checks``): DCP 1, no QREP, no decode q writer, dense
(non-sparse, non-seg, unshuffled, non-triton) MLA. A change to that branch of
``forward_impl`` / ``_forward_decode`` must change these with it.
"""

import torch
from aiter import fused_qk_rope_concat_and_cache_mla
from aiter.mla import mla_decode_fwd

from atom.utils import envs

# ``_forward_decode``'s split count for the page-size-1 decode at DCP 1
NUM_KV_SPLITS = 16
# the persistent decode's work plan in the step's metadata (None otherwise)
WORK_PLAN = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)


def write_q_out(impl, q, q_scale, k_nope, k_rope, positions, kv_cache, meta):
    """``impl``'s decode ``q_out`` (head-padded when the layer pads its q heads,
    the pad heads zero) from the q_a-normed ``q`` and its scale, with this
    step's KV-cache rows written from ``k_nope`` / ``k_rope``."""
    q_nope, q_rope = impl._q_proj_and_k_up_proj(q, x_scale=q_scale)
    width = impl.kv_lora_rank + impl.qk_rope_head_dim
    if impl._fused_q_head_pad:
        q_out = torch.zeros(
            (q_nope.shape[0], impl.padded_num_heads, width),
            dtype=meta.dtype_q,
            device=q_nope.device,
        )
        q_out_write = q_out[:, : impl.num_heads]
    else:
        q_out = torch.empty(
            (q_nope.shape[0], impl.num_heads, width),
            dtype=meta.dtype_q,
            device=q_nope.device,
        )
        q_out_write = q_out
    if kv_cache.numel() > 0:
        fused_qk_rope_concat_and_cache_mla(
            q_nope,
            q_rope,
            k_nope,
            k_rope,
            kv_cache.view(kv_cache.shape[0], -1, width),
            q_out_write,
            meta.slot_mapping,
            impl._k_scale,
            impl._q_scale,
            positions,
            impl.rotary_emb.cos_cache,
            impl.rotary_emb.sin_cache,
            is_neox=impl.rotary_emb.is_neox_style,
            is_nope_first=True,
            compute_all_q_rope=False,
        )
    return q_out


def latent_decode(impl, q_out, kv_cache, meta):
    """``impl``'s MLA decode of ``q_out`` against ``kv_cache``: the latent
    output ``[rows, impl.num_heads, kv_lora_rank]`` in ``impl.dtype`` (a strided
    view of the kernel's output when the layer pads its q heads)."""
    assert kv_cache.numel() > 0
    q = q_out
    if impl._fused_q_head_pad:
        num_heads_q = impl.num_heads
    else:
        num_heads_q = q.shape[1]
        q = impl._pad_decode_query_heads(q)
    o = torch.empty(
        q.shape[0], q.shape[1], impl.kv_lora_rank, dtype=impl.dtype, device=q.device
    )
    persistent = impl.decode_is_persistent()
    work = {n: getattr(meta, n) if persistent else None for n in WORK_PLAN}
    page_size = envs.ATOM_MLA_PAGE_SIZE if envs.ATOM_MLA_PAGE_SIZE is not None else 1
    mla_decode_fwd(
        q,
        kv_cache.unsqueeze(2).view(-1, page_size, 1, q.shape[-1]),
        o,
        meta.cu_seqlens_q,
        meta.kv_indptr,
        meta.kv_indices,
        meta.kv_last_page_lens,
        meta.max_seqlen_q,
        page_size=page_size,
        num_kv_splits=NUM_KV_SPLITS,
        sm_scale=impl.scale,
        **work,
        q_scale=impl._q_scale,
        kv_scale=impl._k_scale,
        return_lse=False,
        g_kv_indptr=None,
        cp_world_size=1,
        cp_rank=0,
        causal=meta.causal,
    )
    return impl._restore_decode_query_heads(o, num_heads_q)
