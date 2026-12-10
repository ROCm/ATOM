# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Per-token FP8 KV scales for the Native Qwen4Exp SGLang plugin."""

from contextlib import nullcontext
from functools import wraps

import torch

from atom.model_ops.qwen4_exp.ops.qsa import FP8_DTYPE


def _is_atom_qwen4_exp(kvc):
    return type(kvc.model).__module__ in (
        "atom.plugin.sglang.models.qwen4_exp",
        "atom.plugin.sglang.models.qwen4_exp_nextn_wrapper",
    )


def _require_mi308x_fp8_kv():
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    if get_gfx_runtime() != "gfx942" or get_cu_num() != 80:
        raise ValueError("ATOM Qwen4Exp FP8 KV requires MI308X (gfx942, 80 CUs)")


def _extra_cell_bytes(
    *,
    target_dtype,
    draft_dtype,
    kv_heads,
    kv_width,
    target_layers,
    draft_layers,
    index_width,
    compress_ratio,
):
    index_row_bytes = index_width * torch.bfloat16.itemsize
    index_bytes = (
        index_row_bytes + (index_row_bytes + compress_ratio - 1) // compress_ratio
    )
    scale_bytes = 2 * kv_heads * torch.float32.itemsize
    target_extra = index_bytes + (scale_bytes if target_dtype == FP8_DTYPE else 0)
    draft_extra = index_bytes + (scale_bytes if draft_dtype == FP8_DTYPE else 0)
    # The upstream EAGLE estimate uses the target's KV dtype for the draft.
    draft_extra += kv_heads * kv_width * (draft_dtype.itemsize - target_dtype.itemsize)
    return target_layers * target_extra + draft_layers * draft_extra


def install_qwen4_exp_fp8_kv_pool_patch():
    try:
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    except ImportError:
        return

    original_pool_class = getattr(
        KVCacheConfigurator, "_hybrid_full_attention_pool_class", None
    )
    if original_pool_class is None or getattr(
        original_pool_class, "_atom_qsa_fp8", False
    ):
        return

    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
    from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.model_executor import pool_configurator
    from sglang.srt.runtime_context import get_memory, get_parallel, get_spec

    class Qwen4ExpFP8KVPool(MHATokenToKVPool):
        def _create_buffers_normal(self):
            if self.kv_cache_layout != "nhd":
                raise ValueError("ATOM Qwen4Exp FP8 KV requires the NHD KV layout")
            super()._create_buffers_normal()
            with (
                self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
                (
                    torch.cuda.use_mem_pool(self.custom_mem_pool)
                    if self.enable_custom_mem_pool
                    else nullcontext()
                ),
            ):
                # MHATokenToKVPool includes these buffers in its slot-copy
                # pointer table and in its KV memory accounting.
                self.k_scale_buffer = [
                    torch.ones(k.shape[:2], dtype=torch.float32, device=k.device)
                    for k in self.k_buffer
                ]
                self.v_scale_buffer = [
                    torch.ones(v.shape[:2], dtype=torch.float32, device=v.device)
                    for v in self.v_buffer
                ]

        def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
            kv = super().get_cpu_copy(indices, mamba_indices, req_pool_index)
            scales = [
                (k[indices].cpu(), v[indices].cpu())
                for k, v in zip(self.k_scale_buffer, self.v_scale_buffer)
            ]
            return kv, scales

        def load_cpu_copy(
            self, cache_cpu, indices, mamba_indices=None, req_pool_index=None
        ):
            kv, scales = cache_cpu
            super().load_cpu_copy(kv, indices, mamba_indices, req_pool_index)
            for k, v, (saved_k, saved_v) in zip(
                self.k_scale_buffer, self.v_scale_buffer, scales, strict=True
            ):
                k[indices] = saved_k.to(k.device)
                v[indices] = saved_v.to(v.device)

    @wraps(original_pool_class)
    def full_attention_pool_class(self, **kwargs):
        pool_class = original_pool_class(self, **kwargs)
        if not _is_atom_qwen4_exp(self) or self.kv_cache_dtype != FP8_DTYPE:
            return pool_class
        _require_mi308x_fp8_kv()
        if pool_class is not MHATokenToKVPool or self.post_capture_kv_active:
            raise ValueError(
                "ATOM Qwen4Exp FP8 KV requires the regular SGLang MHA pool"
            )
        return Qwen4ExpFP8KVPool

    original_factory = pool_configurator.create_memory_pool_configurator

    @wraps(original_factory)
    def create_memory_pool_configurator(kvc):
        sizer = original_factory(kvc)
        if not _is_atom_qwen4_exp(kvc) or kvc.is_draft_worker:
            return sizer
        target_dtype = kvc.kv_cache_dtype
        draft_layers = (
            int(kvc.spec_aux_config.eagle_draft_num_layers or 0)
            if kvc.spec_algorithm.is_eagle()
            else 0
        )
        draft_dtype = target_dtype
        draft_override = getattr(get_spec(), "speculative_draft_kv_cache_dtype", None)
        if draft_layers and draft_override is not None:
            _, draft_dtype = configure_kv_cache_dtype(
                server_args_kv_cache_dtype=kvc.kv_cache_dtype_str,
                model=None,
                model_dtype=kvc.model_dtype,
                is_draft_worker=True,
                is_dflash=False,
                speculative_draft_attention_backend="",
                speculative_draft_kv_cache_dtype=draft_override,
            )
        if target_dtype != FP8_DTYPE and (not draft_layers or draft_dtype != FP8_DTYPE):
            return sizer
        _require_mi308x_fp8_kv()
        if get_memory().enable_unified_memory or get_memory().enable_hierarchical_cache:
            raise ValueError("ATOM Qwen4Exp FP8 KV requires device-resident paged KV")

        profile = parse_qsa_profile(kvc.model_config.hf_config)
        target_layers = sum(
            kvc.layer_info.start_layer <= layer < kvc.layer_info.end_layer
            for layer in kvc.mambaish_config.full_attention_layer_ids
        )
        parallel = get_parallel()
        sizer._cell_size += _extra_cell_bytes(
            target_dtype=target_dtype,
            draft_dtype=draft_dtype,
            kv_heads=kvc.model_config.get_num_kv_heads(
                parallel.attn_tp_size, parallel.attn_dcp_size
            ),
            kv_width=kvc.model_config.head_dim + kvc.model_config.v_head_dim,
            target_layers=target_layers,
            draft_layers=draft_layers,
            index_width=profile.head_dim,
            compress_ratio=profile.compress_ratio,
        )
        # The allocators add one page of padding to every token-indexed plane.
        sizer._fixed_overhead_bytes += sizer._cell_size * kvc.page_size
        return sizer

    full_attention_pool_class._atom_qsa_fp8 = True
    KVCacheConfigurator._hybrid_full_attention_pool_class = full_attention_pool_class
    pool_configurator.create_memory_pool_configurator = create_memory_pool_configurator
