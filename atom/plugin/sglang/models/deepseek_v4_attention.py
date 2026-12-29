# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4 attention adaptations for SGLang plugin mode."""

from __future__ import annotations

import contextvars
import copy
import types

import torch
from torch import nn

from atom.model_ops.indexer import score_topk
from atom.plugin.deepseek_v4_index_rows import v4_concat_rows, v4_paged_rows
from atom.utils.forward_context import AttnState

_draft_extend_fused_swa_ctx = contextvars.ContextVar(
    "atom_sglang_dsv4_draft_extend_fused_swa_ctx",
    default=None,
)
_v4_nm_last_page_lens_cache: dict[tuple[str, int | None, int], torch.Tensor] = {}


def _install_v4_nm_aiter_compat_patch() -> None:
    """Adapt native DSV4's legacy op5 call to the current AITER ABI.

    Native ATOM still calls ``mla_decode_fwd_v4_nm`` without
    ``kv_last_page_lens`` and consumes its in-place ``output`` tensor. Keep that
    frontend contract unchanged and install the compatibility shim only in
    SGLang plugin mode.
    """

    import inspect

    import aiter.mla

    original = aiter.mla.mla_decode_fwd_v4_nm
    if getattr(original, "_atom_sglang_v4_nm_compat", False):
        return

    try:
        parameters = inspect.signature(original).parameters
    except (TypeError, ValueError):
        return
    # AITER briefly inserted ``kv_last_page_lens`` before ``max_seqlen_q`` as
    # a required positional argument. Latest main keeps the legacy 9-argument
    # frontend and exposes it only as an optional keyword-only argument, so
    # presence alone is not enough to identify the transitional ABI.
    positional_names = [
        name
        for name, parameter in parameters.items()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    try:
        kv_last_page_lens_index = positional_names.index("kv_last_page_lens")
    except ValueError:
        return
    if positional_names[kv_last_page_lens_index : kv_last_page_lens_index + 2] != [
        "kv_last_page_lens",
        "max_seqlen_q",
    ]:
        return

    def mla_decode_fwd_v4_nm(*args, **kwargs):
        # Legacy native ATOM passes max_seqlen_q as positional argument 9.
        # Current AITER inserts kv_last_page_lens before it.
        is_legacy_call = (
            len(args) == 9
            and not torch.is_tensor(args[8])
            and "max_seqlen_q" not in kwargs
        )
        if not is_legacy_call:
            return original(*args, **kwargs)

        (
            q,
            qrope,
            kv_buffer,
            kvrope,
            output,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            max_seqlen_q,
        ) = args
        num_seqs = int(qo_indptr.shape[0]) - 1
        cache_key = (q.device.type, q.device.index, num_seqs)
        kv_last_page_lens = _v4_nm_last_page_lens_cache.get(cache_key)
        if kv_last_page_lens is None:
            kv_last_page_lens = torch.ones(
                num_seqs,
                dtype=torch.int32,
                device=q.device,
            )
            _v4_nm_last_page_lens_cache[cache_key] = kv_last_page_lens

        logits, attn_lse = original(
            q,
            qrope,
            kv_buffer,
            kvrope,
            output,
            qo_indptr,
            kv_indptr,
            kv_page_indices,
            kv_last_page_lens,
            max_seqlen_q,
            **kwargs,
        )
        if int(kwargs.get("out_16_nosplit", 0) or 0) == 0 and int(logits.shape[1]) == 1:
            output.copy_(logits[:, 0])
        return logits, attn_lse

    mla_decode_fwd_v4_nm._atom_sglang_v4_nm_compat = True
    aiter.mla.mla_decode_fwd_v4_nm = mla_decode_fwd_v4_nm


def _draft_extend_fused_swa_kwargs(attn, attn_md) -> dict | None:
    """Fused SWA kwargs for the current kernel, or None to keep ``swa_write``.

    ``qk_norm_rope_maybe_quant`` scatters only through precomputed
    ``swa_dest_rows``. Draft-extend metadata that does not publish them must
    fall through to ``swa_write``. The previous kwargs (``swa_cache_size``,
    ``swa_cu_seqlens_q``, ``swa_write_per_batch``) are not parameters anymore;
    passing them raises TypeError and drops the draft-extend CUDA graph.
    """
    dest_map = getattr(attn_md, "swa_dest_rows", None)
    if not isinstance(dest_map, dict):
        return None
    ratio = int(getattr(attn, "compress_ratio", 0) or 0)
    dest = dest_map.get(ratio)
    if dest is None:
        return None
    kv_fp8 = bool(getattr(attn, "kv_fp8", False))
    extra = {
        "fp8_2buff": kv_fp8,
        "swa_dest_rows": dest,
        "batch_id_per_q_token": getattr(attn_md, "batch_id_per_q_token", None),
    }
    if kv_fp8:
        extra["swa_nope_scale_buff"] = getattr(attn, "swa_kv", None)
        extra["swa_rope_buff"] = getattr(attn, "swa_kv_rope", None)
    else:
        extra["swa_kv"] = getattr(attn, "swa_kv", None)
    return extra


def _install_draft_extend_fused_swa_patch() -> None:
    """Patch ATOM DSV4 symbols only while SGLang graph integration needs them."""

    import atom.models.deepseek_v4 as dsv4
    from atom.plugin.sglang.deepseek_v4_bridge import ATOM_DEEPSEEK_V4_BLOCK_SIZE

    _install_v4_nm_aiter_compat_patch()
    # Keep compressor scatter/gather geometry aligned with the proxy pool's
    # 128-token compressed-KV page layout.
    dsv4._V4_BLOCK_SIZE = ATOM_DEEPSEEK_V4_BLOCK_SIZE
    if getattr(dsv4, "_atom_sglang_draft_extend_fused_swa_patched", False):
        return

    original_qk_norm_rope_maybe_quant = dsv4.qk_norm_rope_maybe_quant
    original_swa_write = dsv4.swa_write

    def qk_norm_rope_maybe_quant(*args, **kwargs):
        ctx = _draft_extend_fused_swa_ctx.get()
        if ctx is not None:
            # One qk call pairs with the following swa_write in this layer.
            ctx["fused_this_layer"] = False
            already_fused = (
                kwargs.get("swa_kv") is not None
                or kwargs.get("swa_nope_scale_buff") is not None
            )
            if not already_fused:
                extra = _draft_extend_fused_swa_kwargs(ctx["attn"], ctx["attn_md"])
                if extra is not None:
                    kwargs.update(extra)
                    ctx["fused_this_layer"] = True
        return original_qk_norm_rope_maybe_quant(*args, **kwargs)

    def swa_write(*args, **kwargs):
        ctx = _draft_extend_fused_swa_ctx.get()
        if ctx is not None and ctx.get("fused_this_layer"):
            ctx["fused_this_layer"] = False
            return None
        return original_swa_write(*args, **kwargs)

    def indexer_score_topk(self, q_quant, weights, q_scale, topk):
        # The bridge publishes the step's tensors rather than its rows. Decode
        # and target verify score paged, each row off its own table row --
        # graph-safe, a verify being extend-shaped elsewhere; a prefill scores
        # against its requests' committed keys gathered end to end. FP8 only:
        # no bridge binds an FP4 index cache.
        md = dsv4.get_forward_context().attn_metadata
        if md.state is AttnState.DECODE or getattr(
            md, "use_decode_indexer_for_verify_graph", False
        ):
            rows = v4_paged_rows(md, q_quant.size(0), self._max_model_len_idx)
        else:
            rows = v4_concat_rows(md.indexer_meta, md.block_tables)
        return score_topk(q_quant, weights, self.index_cache, rows, topk=topk)

    dsv4.qk_norm_rope_maybe_quant = qk_norm_rope_maybe_quant
    dsv4.swa_write = swa_write
    dsv4.Indexer.indexer_score_topk = indexer_score_topk
    dsv4._atom_sglang_draft_extend_fused_swa_patched = True


def patch_deepseek_v4_attention_for_sglang(attn: nn.Module) -> None:
    """Patch ATOM V4 attention for SGLang's padded prefill execution.

    SGLang can present padded prefill tensors (e.g. bucket width 256) while the
    ATOM V4 metadata built by the proxy bridge describes only real tokens.  Run
    native ATOM attention on the real token prefix, then pad the output back so
    the surrounding dense graph still sees the original tensor shape.
    """
    if hasattr(attn, "_sglang_v4_forward_impl"):
        return

    _install_draft_extend_fused_swa_patch()
    original_forward_impl = attn.forward_impl
    attn._sglang_v4_forward_impl = original_forward_impl

    def _forward_impl(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        from atom.utils.forward_context import AttnState, get_forward_context

        fc = get_forward_context()
        if fc.context.is_dummy_run:
            return self._sglang_v4_forward_impl(x, positions)

        attn_md = fc.attn_metadata
        is_draft_extend_graph = bool(
            getattr(attn_md, "is_dsv4_draft_extend_graph", False)
        )

        def call_original(
            x_arg: torch.Tensor, positions_arg: torch.Tensor
        ) -> torch.Tensor:
            if not is_draft_extend_graph:
                return self._sglang_v4_forward_impl(x_arg, positions_arg)
            token = _draft_extend_fused_swa_ctx.set(
                {
                    "attn": self,
                    "attn_md": fc.attn_metadata,
                    "fused_this_layer": False,
                }
            )
            try:
                return self._sglang_v4_forward_impl(x_arg, positions_arg)
            finally:
                _draft_extend_fused_swa_ctx.reset(token)

        if attn_md is not None and attn_md.state is not AttnState.DECODE:
            batch_id_per_q_token = getattr(attn_md, "batch_id_per_q_token", None)
            is_verify_graph = bool(
                getattr(attn_md, "use_decode_indexer_for_verify_graph", False)
            )
            indptr = getattr(attn_md, "kv_indptr_extend", None)
            if torch.is_tensor(indptr) and indptr.dim() > 0:
                # Avoid GPU->CPU reads such as cu_seqlens_q[-1].item() under
                # CUDA graph capture. Prefill/target-verify metadata carries
                # true per-token extend indptrs; its shape is the safest source
                # of real token count when SGLang presents padded graph tensors.
                num_real = int(indptr.shape[0]) - 1
            elif is_verify_graph:
                state_slots = getattr(attn_md, "state_slot_mapping", None)
                num_reqs = (
                    int(state_slots.shape[0])
                    if torch.is_tensor(state_slots)
                    else int(getattr(fc.context, "scheduled_bs", 1))
                )
                num_real = int(getattr(attn_md, "max_seqlen_q", 1)) * num_reqs
            else:
                num_real = (
                    int(batch_id_per_q_token.shape[0])
                    if torch.is_tensor(batch_id_per_q_token)
                    else x.shape[0]
                )
            if 0 <= num_real < x.shape[0]:
                sliced_md = copy.copy(attn_md)

                def slice_attr(name: str, n: int) -> None:
                    value = getattr(sliced_md, name, None)
                    if torch.is_tensor(value):
                        setattr(sliced_md, name, value[:n])
                    elif value is not None:
                        try:
                            setattr(sliced_md, name, value[:n])
                        # Not every field is sliceable; leaving it whole is the
                        # fallback, so anything raised here means "not this one".
                        except Exception:  # noqa: BLE001, S110
                            pass

                for name in (
                    "batch_id_per_q_token",
                    "swa_batch_ids",
                    "skip_prefix_len_csa",
                ):
                    slice_attr(name, num_real)
                for name in (
                    "kv_indptr_extend",
                    "kv_indptr_prefix_swa",
                    "kv_indptr_prefix_csa",
                    "kv_indptr_prefix_hca",
                ):
                    slice_attr(name, num_real + 1)
                indexer_meta = getattr(sliced_md, "indexer_meta", None)
                if isinstance(indexer_meta, dict):
                    indexer_meta = dict(indexer_meta)
                    for key in ("cu_starts_gpu", "visible_gpu"):
                        value = indexer_meta.get(key)
                        if torch.is_tensor(value):
                            indexer_meta[key] = value[:num_real]
                    sliced_md.indexer_meta = indexer_meta
                original_md = fc.attn_metadata
                fc.attn_metadata = sliced_md
                try:
                    out = call_original(x[:num_real], positions[:num_real])
                finally:
                    fc.attn_metadata = original_md
                return torch.nn.functional.pad(out, (0, 0, 0, x.shape[0] - num_real))
        return call_original(x, positions)

    attn.forward_impl = types.MethodType(_forward_impl, attn)
