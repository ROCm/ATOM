# SPDX-License-Identifier: MIT
"""MI308X sparse attention for long BF16 SGLang prefill chunks."""

import logging
from functools import wraps

import torch

from atom.plugin.sglang.runtime.context import get_current_forward_batch

logger = logging.getLogger("atom")


def install_mi308x_prefill():
    if torch.version.hip is None or not torch.cuda.is_available():
        return
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if (
        props.multi_processor_count != 80
        or props.gcnArchName.split(":", 1)[0] != "gfx942"
    ):
        return

    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from atom.models.deepseek_v41 import attention

    from .deepseek_v41_prefill_kernel import _sparse_attn_prefill_two_source_kernel

    original = attention.sparse_attn_v4_paged_2src
    if getattr(original, "_atom_sglang_mi308x_prefill", False):
        return
    seen = set()

    @wraps(original)
    def prefill(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        softmax_scale,
        out=None,
        **kwargs,
    ):
        def fallback():
            return original(
                q,
                unified_kv,
                kv_indices_prefix,
                kv_indptr_prefix,
                kv,
                kv_indices_extend,
                kv_indptr_extend,
                attn_sink,
                softmax_scale,
                out=out,
                **kwargs,
            )

        # The model also reaches this entry in verify and graph capture.
        if (
            kwargs
            or q.device.type != "cuda"
            or q.ndim != 3
            or q.shape[0] not in (4096, 8192)
        ):
            return fallback()
        batch = get_current_forward_batch()
        if (
            batch is None
            or batch.forward_mode != ForwardMode.EXTEND
            or torch.cuda.is_current_stream_capturing()
        ):
            return fallback()
        rows = q.shape[0]
        if (
            q.device.type != "cuda"
            or q.device.index != device
            or q.dtype != torch.bfloat16
            or q.shape[1:] != (16, 512)
            or not q.is_contiguous()
            or out is None
            or out.shape != q.shape
            or out.dtype != q.dtype
            or out.device != q.device
            or not out.is_contiguous()
            or out.data_ptr() != q.data_ptr()
            or attn_sink is None
            or attn_sink.shape != (16,)
            or attn_sink.dtype != torch.float32
            or attn_sink.device != q.device
            or not attn_sink.is_contiguous()
        ):
            return fallback()
        if any(
            t is None
            or t.ndim != 2
            or t.shape[1] != 512
            or t.stride(1) != 1
            or t.dtype != q.dtype
            or t.device != q.device
            for t in (unified_kv, kv)
        ):
            return fallback()
        if any(
            t is None
            or t.ndim != 1
            or t.dtype != torch.int32
            or not t.is_contiguous()
            or t.device != q.device
            for t in (
                kv_indices_prefix,
                kv_indptr_prefix,
                kv_indices_extend,
                kv_indptr_extend,
            )
        ):
            return fallback()
        if (
            kv_indices_prefix.numel() <= 16 * rows
            or kv_indptr_prefix.numel() != rows + 1
            or kv_indptr_extend.numel() != rows + 1
        ):
            return fallback()
        _sparse_attn_prefill_two_source_kernel[(rows,)](
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            out,
            len(unified_kv),
            len(kv),
            unified_kv.stride(0),
            kv.stride(0),
            softmax_scale * 1.4426950408889634,
            True,
            num_warps=2,
            num_stages=1,
            waves_per_eu=2,
        )
        if rows not in seen:
            seen.add(rows)
            logger.info("MI308X SGLang BF16 sparse prefill rows=%d", rows)
        return out

    prefill._atom_sglang_mi308x_prefill = True
    attention.sparse_attn_v4_paged_2src = prefill
